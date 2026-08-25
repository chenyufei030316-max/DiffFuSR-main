"""
Stage 8: RGB super-resolution on your own imagery.

Runs the same model.test_step_lr_only() call used by
2_test_rgb_for_opensr_metric.py, tiled to handle full-size scenes (opensr-test
only ever sees small pre-cropped patches). Output is a float32 GeoTIFF at raw
model precision (not the 8-bit log_img_sr), meant to feed into
9_fuse_nir_gs_custom_data.py as --sr_rgb.

Two modes, sharing the same per-scene logic and a single model load:

Single-scene:
    python 8_sr_rgb_custom_data.py \
        --rgb path/to/rgb.tif \
        --output path/to/sr_rgb.tif \
        --checkpoint logs/blindsrsnf_aniso_worldstrat_degraded_harmfac_10000_large/version_7/checkpoints/last.ckpt \
        --gpu 0 --save_png

Batch (many cells x years, TP dataset layout: <tp_dir>/<cell_id>/s2_<year>_id<cell_id>_*.tif):
    python 8_sr_rgb_custom_data.py \
        --cell_list redraw_226_cells.txt \
        --tp_dir /path/to/TP \
        --out_dir super_training_data \
        --years 2019 2020 2021 2022 2023 2024 \
        --gpu 0 --save_png

Band order in the RGB file (--band_order):
    rgb (default): bands are [R, G, B]
    bgr           : bands are [B, G, R]
"""

import argparse
import glob
import json
import math
import os
import time

import numpy as np
import rasterio
import torch
from PIL import Image
from pytorch_lightning import seed_everything
from rasterio.transform import Affine

from litsr.transforms import tensor2uint8
from litsr.utils import read_yaml
from models import load_model

seed_everything(123)


def cell_id_and_suffix(filename: str):
    """
    Parse 's2_2019_id<cell_id>_<suffix>.tif' -> (cell_id, suffix), matching
    the TP dataset's own naming convention.
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    suffix = stem.rsplit("_", 1)[-1]
    cell_id = stem.split("_id", 1)[1].rsplit("_", 1)[0]
    return cell_id, suffix


def write_geo_meta_json(cell_dir: str, cell_id: str, suffix: str, crs, transform, width: int, height: int):
    """
    Write geo_meta_id<cell_id>_<suffix>.json once per cell -- same
    convention/content as ../super-data/<cell_id>/geo_meta_id
    <cell_id>_<suffix>.json. Replaces per-file .aux.xml sidecars: geo info
    (CRS/transform/size) is identical across years for the same cell, so
    one small JSON per cell is enough, instead of a GDAL PAM sidecar next
    to every single TIF/PNG.
    """
    path = os.path.join(cell_dir, f"geo_meta_id{cell_id}_{suffix}.json")
    if os.path.exists(path):
        return path
    meta = {
        "cell_id": cell_id,
        "width": width,
        "height": height,
        "geotransform": [transform.c, transform.a, transform.b, transform.f, transform.d, transform.e],
        "epsg": crs.to_epsg() if crs is not None else None,
    }
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    return path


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


def load_sr_model(checkpoint: str, gpu: str):
    """Load the model + read its scale/rgb_range once, for reuse across many scenes."""
    device = torch.device("cuda", int(gpu)) if gpu else torch.device("cpu")
    exp_path = os.path.dirname(os.path.dirname(checkpoint))
    config = read_yaml(os.path.join(exp_path, "hparams.yaml"))
    model = load_model(config, checkpoint, strict=False)
    model.to(device)
    model.eval()
    scale = config.data_module.args.scale
    rgb_range = config.data_module.args.get("rgb_range", 1.0)
    return model, device, scale, rgb_range


def process_one_rgb(model, device, scale, rgb_range, rgb_path, output_path,
                     band_order="rgb", tile=160, overlap=16, save_png=False):
    """Run stage 8 on a single RGB file, writing output_path (+ .png if save_png)."""
    with rasterio.open(rgb_path) as src:
        rgb_data = src.read().astype(np.float32)  # (>=3, H, W)
        profile = src.profile.copy()
        transform = src.transform

    if rgb_data.shape[0] < 3:
        raise ValueError(f"RGB file must have >=3 bands, got {rgb_data.shape[0]}")

    if band_order == "rgb":
        r, g, b = rgb_data[0], rgb_data[1], rgb_data[2]
    elif band_order == "bgr":
        b, g, r = rgb_data[0], rgb_data[1], rgb_data[2]
    else:
        raise ValueError("band_order must be 'rgb' or 'bgr'")

    stacked = np.stack([r, g, b], axis=0)

    # Auto-detect the input's value range (unlike opensr-test's fixed
    # reflectance*10000 convention, your data's range isn't known ahead of time)
    vmax = stacked.max()
    scale_factor = rgb_range / vmax if vmax > rgb_range else 1.0

    lr_rgb = torch.from_numpy(stacked * scale_factor).unsqueeze(0)  # (1, 3, H, W)

    sr_rgb = sr_image_tiled(model, lr_rgb, device, scale=scale, tile=tile, overlap=overlap)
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

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        for i, name in enumerate(["Red_SR", "Green_SR", "Blue_SR"], start=1):
            dst.write(sr_rgb_out[i - 1], i)
            dst.update_tags(i, name=name)

    if save_png:
        png_np = tensor2uint8([sr_rgb.squeeze(0)], rgb_range)[0]
        png_path = os.path.splitext(output_path)[0] + ".png"
        Image.fromarray(png_np).save(png_path)

    return output_path, profile["crs"], new_transform, W_out, H_out


def run_single(args):
    model, device, scale, rgb_range = load_sr_model(args.checkpoint, args.gpu)
    print(f"SR scale: {scale}x  |  rgb_range: {rgb_range}")

    if args.output:
        output_path = args.output
    else:
        out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.rgb))
        output_path = os.path.join(out_dir, "sr_" + os.path.basename(args.rgb))

    print("Running SR (model.test_step_lr_only, tiled) ...")
    process_one_rgb(model, device, scale, rgb_range, args.rgb, output_path,
                     args.band_order, args.tile, args.overlap, args.save_png)

    print(f"Done. Raw float32 SR-RGB saved to: {output_path}")
    print("  Geo info stays embedded in the GeoTIFF header; no per-file sidecar is written "
          "in single-scene mode (geo_meta_*.json is a batch-mode, per-cell convention).")
    print("  This file is meant to be fed into 9_fuse_nir_gs_custom_data.py as --sr_rgb")


def run_batch(args):
    model, device, scale, rgb_range = load_sr_model(args.checkpoint, args.gpu)
    print(f"SR scale: {scale}x  |  rgb_range: {rgb_range}")

    with open(args.cell_list) as f:
        cell_ids = [line.strip() for line in f if line.strip()]
    total = len(cell_ids) * len(args.years)
    print(f"{len(cell_ids)} cells x {len(args.years)} years = {total} scenes")

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "run_stage8.log")
    err_path = os.path.join(args.out_dir, "errors_stage8.log")

    done = skip = fail = 0
    t0 = time.time()

    with open(log_path, "a") as log, open(err_path, "a") as err:
        for ci, cell_id in enumerate(cell_ids):
            cell_out_dir = os.path.join(args.out_dir, cell_id)
            for year in args.years:
                matches = glob.glob(os.path.join(args.tp_dir, cell_id, f"s2_{year}_id{cell_id}_*.tif"))
                if not matches:
                    err.write(f"[MISSING] {cell_id} {year}\n")
                    fail += 1
                    continue
                rgb_path = matches[0]
                # s2_<year>_id... -> s2_super_<year>_id..., matching the
                # naming convention already used in ../super-data/
                super_name = os.path.basename(rgb_path).replace("s2_", "s2_super_", 1)
                output_path = os.path.join(cell_out_dir, super_name)
                png_path = os.path.splitext(output_path)[0] + ".png"
                if os.path.exists(output_path) and (not args.save_png or os.path.exists(png_path)):
                    skip += 1
                    continue
                try:
                    _, crs, transform, w, h = process_one_rgb(
                        model, device, scale, rgb_range, rgb_path, output_path,
                        args.band_order, args.tile, args.overlap, args.save_png)
                    parsed_cell_id, suffix = cell_id_and_suffix(rgb_path)
                    write_geo_meta_json(cell_out_dir, parsed_cell_id, suffix, crs, transform, w, h)
                    done += 1
                    log.write(f"[OK] {cell_id} {year}\n")
                except Exception as e:
                    fail += 1
                    msg = f"[FAIL] {cell_id} {year}: {e}\n"
                    err.write(msg)
                    log.write(msg)

            if (ci + 1) % 10 == 0 or (ci + 1) == len(cell_ids):
                elapsed = time.time() - t0
                processed = done + skip + fail
                rate = processed / elapsed if elapsed > 0 else 0
                eta_min = (total - processed) / rate / 60 if rate > 0 else float("inf")
                msg = (f"[{ci + 1}/{len(cell_ids)} cells] done={done} skip={skip} fail={fail} "
                       f"| {elapsed / 60:.1f}min elapsed | ETA {eta_min:.1f}min")
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()

    print(f"\nFinished: done={done} skip={skip} fail={fail} total={total}")


def main():
    parser = argparse.ArgumentParser(
        description="Stage 8: RGB-only DiffFuSR super-resolution on your own data"
    )
    parser.add_argument("--rgb", default=None, help="Single-scene mode: input RGB GeoTIFF (>=3 bands)")
    parser.add_argument("-o", "--output", default=None,
                         help="Single-scene mode: output float32 SR-RGB GeoTIFF path. If omitted, "
                              "defaults to 'sr_' + the input RGB filename, written into --out_dir "
                              "(or the input's own directory).")
    parser.add_argument("--cell_list", default=None,
                         help="Batch mode: text file of H3 cell ids, one per line")
    parser.add_argument("--tp_dir", default=None,
                         help="Batch mode: TP dataset root (contains <cell_id>/s2_<year>_id<cell_id>_*.tif)")
    parser.add_argument("--years", nargs="+", default=None,
                         help="Batch mode: years to process, e.g. 2019 2020 2021 2022 2023 2024")
    parser.add_argument("--out_dir", default=None,
                         help="Single-scene mode: directory for the auto-named output when --output "
                              "is omitted (default: same directory as --rgb). "
                              "Batch mode: required, root output dir (one subfolder per cell id).")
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
                         help="Also save an 8-bit RGB PNG preview alongside each float32 TIF")
    args = parser.parse_args()

    if args.cell_list:
        if not args.tp_dir or not args.years or not args.out_dir:
            parser.error("--cell_list requires --tp_dir, --years and --out_dir")
        run_batch(args)
    else:
        if not args.rgb:
            parser.error("either --rgb (single-scene) or --cell_list (batch) is required")
        run_single(args)


if __name__ == "__main__":
    main()
