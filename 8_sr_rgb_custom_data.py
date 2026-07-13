"""
Stage 8: RGB super-resolution on your own imagery.

Runs the same model.test_step_lr_only() call used by
2_test_rgb_for_opensr_metric.py, tiled to handle full-size scenes (opensr-test
only ever sees small pre-cropped patches). Output is a float32 GeoTIFF at raw
model precision (not the 8-bit log_img_sr), meant to feed into
9_fuse_nir_gs_custom_data.py as --sr_rgb.

Usage:
    python 8_sr_rgb_custom_data.py \
        --rgb path/to/rgb.tif \
        --output path/to/sr_rgb.tif \
        --checkpoint logs/blindsrsnf_aniso_worldstrat_degraded_harmfac_10000_large/version_7/checkpoints/last.ckpt \
        --gpu 0 --save_png

Band order in the RGB file (--band_order):
    rgb (default): bands are [R, G, B]
    bgr           : bands are [B, G, R]
"""

import argparse
import math
import os
import subprocess

import numpy as np
import rasterio
import torch
from pytorch_lightning import seed_everything
from rasterio.transform import Affine

from litsr.transforms import tensor2uint8
from litsr.utils import read_yaml
from models import load_model

seed_everything(123)


def write_stats_aux_xml(path: str):
    """Cache band statistics into <path>.aux.xml via `gdalinfo -stats`."""
    try:
        subprocess.run(["gdalinfo", "-stats", path], capture_output=True, check=False)
    except FileNotFoundError:
        print(f"  Warning: gdalinfo not found on PATH, skipped .aux.xml for {path}")


def save_png_with_geo(png_np: np.ndarray, path: str, crs, transform):
    """
    Write an 8-bit RGB PNG with CRS/GeoTransform set at creation time via
    rasterio. gdal_edit.py can't retrofit georeferencing onto an existing
    PNG (its driver rejects update access), so it has to be set up front.
    """
    data = np.transpose(png_np, (2, 0, 1))  # (H,W,C) -> (C,H,W)
    with rasterio.open(
        path, "w", driver="PNG",
        height=data.shape[1], width=data.shape[2], count=data.shape[0],
        dtype="uint8", crs=crs, transform=transform,
    ) as dst:
        dst.write(data)


def sr_image_tiled(model, lr_rgb: torch.Tensor, device, scale: int,
                    tile: int = 160, overlap: int = 16) -> torch.Tensor:
    """
    Tiled version of model.test_step_lr_only for full-size scenes. No
    padding to a clean size is needed: the UNet crops feature maps to
    match at each skip connection, so any tile size works.
    """
    _, c, H, W = lr_rgb.shape
    step = tile - 2 * overlap
    tiles_h = math.ceil(H / step)
    tiles_w = math.ceil(W / step)

    sr = torch.zeros(1, c, H * scale, W * scale)
    count = torch.zeros(1, c, H * scale, W * scale)

    for i in range(tiles_h * tiles_w):
        ti, tj = divmod(i, tiles_w)
        y0 = max(ti * step - overlap, 0)
        x0 = max(tj * step - overlap, 0)
        y1 = min(y0 + tile, H)
        x1 = min(x0 + tile, W)

        patch = lr_rgb[:, :, y0:y1, x0:x1]
        with torch.no_grad():
            rslt = model.test_step_lr_only((patch.to(device), ("tile",)))

        # sr_raw = raw denormalized float SR tensor (not uint8-quantized)
        patch_sr = torch.from_numpy(rslt["sr_raw"]).unsqueeze(0)

        oy0, oy1 = y0 * scale, y1 * scale
        ox0, ox1 = x0 * scale, x1 * scale
        h_sr, w_sr = (y1 - y0) * scale, (x1 - x0) * scale
        sr[:, :, oy0:oy1, ox0:ox1] += patch_sr[:, :, :h_sr, :w_sr].cpu()
        count[:, :, oy0:oy1, ox0:ox1] += 1

    return sr / count.clamp(min=1)


def run(args):
    device = torch.device("cuda", int(args.gpu)) if args.gpu else torch.device("cpu")

    exp_path = os.path.dirname(os.path.dirname(args.checkpoint))
    config = read_yaml(os.path.join(exp_path, "hparams.yaml"))
    model = load_model(config, args.checkpoint, strict=False)
    model.to(device)
    model.eval()
    scale = config.data_module.args.scale
    rgb_range = config.data_module.args.get("rgb_range", 1.0)
    print(f"SR scale: {scale}x  |  rgb_range: {rgb_range}")

    with rasterio.open(args.rgb) as src:
        rgb_data = src.read().astype(np.float32)  # (>=3, H, W)
        profile = src.profile.copy()
        transform = src.transform

    if rgb_data.shape[0] < 3:
        raise ValueError(f"RGB file must have >=3 bands, got {rgb_data.shape[0]}")

    if args.band_order == "rgb":
        r, g, b = rgb_data[0], rgb_data[1], rgb_data[2]
    elif args.band_order == "bgr":
        b, g, r = rgb_data[0], rgb_data[1], rgb_data[2]
    else:
        raise ValueError("--band_order must be 'rgb' or 'bgr'")

    stacked = np.stack([r, g, b], axis=0)

    # Auto-detect the input's value range (unlike opensr-test's fixed
    # reflectance*10000 convention, your data's range isn't known ahead of time)
    vmax = stacked.max()
    scale_factor = rgb_range / vmax if vmax > rgb_range else 1.0
    print(f"Input value range: [{stacked.min():.1f}, {vmax:.1f}]  ->  normalising x{scale_factor:.6f}")

    lr_rgb = torch.from_numpy(stacked * scale_factor).unsqueeze(0)  # (1, 3, H, W)

    print("Running SR (model.test_step_lr_only, tiled) ...")
    sr_rgb = sr_image_tiled(model, lr_rgb, device, scale=scale,
                             tile=args.tile, overlap=args.overlap)
    sr_rgb = sr_rgb.clamp(0, rgb_range)

    sr_rgb_out = (sr_rgb.squeeze(0).numpy() / scale_factor).astype(np.float32)
    H_out, W_out = sr_rgb_out.shape[1], sr_rgb_out.shape[2]

    if transform is not None:
        new_transform = Affine(
            transform.a / scale, transform.b, transform.c,
            transform.d, transform.e / scale, transform.f,
        )
    else:
        new_transform = None

    profile.update(count=3, width=W_out, height=H_out,
                    dtype="float32", transform=new_transform,
                    compress="deflate", nodata=None)

    # sr_ + original filename, matching TP naming convention
    if args.output:
        output_path = args.output
    else:
        out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.rgb))
        output_path = os.path.join(out_dir, "sr_" + os.path.basename(args.rgb))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        for i, name in enumerate(["Red_SR", "Green_SR", "Blue_SR"], start=1):
            dst.write(sr_rgb_out[i - 1], i)
            dst.update_tags(i, name=name)
    write_stats_aux_xml(output_path)

    print(f"Done. Raw float32 SR-RGB saved to: {output_path}")
    print(f"  Output size: {W_out} x {H_out} px  ({scale}x of {W_out // scale} x {H_out // scale})")
    print("  This file is meant to be fed into 9_fuse_nir_gs_custom_data.py as --sr_rgb")

    if args.save_png:
        png_np = tensor2uint8([sr_rgb.squeeze(0)], rgb_range)[0]
        png_path = os.path.splitext(output_path)[0] + ".png"
        save_png_with_geo(png_np, png_path, profile["crs"], new_transform)
        write_stats_aux_xml(png_path)
        print(f"  Preview PNG saved to: {png_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Stage 8: RGB-only DiffFuSR super-resolution on your own data"
    )
    parser.add_argument("--rgb", required=True, help="Input RGB GeoTIFF (>=3 bands)")
    parser.add_argument("-o", "--output", default=None,
                         help="Output float32 SR-RGB GeoTIFF path. If omitted, defaults to "
                              "'sr_' + the input RGB filename (TP naming convention), written "
                              "into --out_dir (or the input's own directory).")
    parser.add_argument("--out_dir", default=None,
                         help="Directory for the auto-named output when --output is omitted "
                              "(default: same directory as --rgb)")
    parser.add_argument("-c", "--checkpoint",
                         default="logs/blindsrsnf_aniso_worldstrat_degraded_harmfac_10000_large/version_7/checkpoints/last.ckpt",
                         help="SR model checkpoint path")
    parser.add_argument("-g", "--gpu", default="0", help="GPU index, or empty string for CPU")
    parser.add_argument("--band_order", default="rgb", choices=["rgb", "bgr"],
                         help="Band order in the RGB TIFF")
    parser.add_argument("--tile", type=int, default=160,
                         help="Tile size in LR pixels for tiled inference (default 160)")
    parser.add_argument("--overlap", type=int, default=16,
                         help="Tile overlap in LR pixels (default 16)")
    parser.add_argument("--save_png", action="store_true",
                         help="Also save an 8-bit RGB PNG preview alongside the float32 TIF")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
