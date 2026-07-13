"""
Stage 9: fuse LR NIR into the stage-8 SR-RGB output via Gram-Schmidt.

Fuses the full [Blue, Green, Red, NIR] LR stack against SR-RGB in one
gram_schmidt_fusion call -- matching the original 10m-band-group call in
apply_gs_fusion_by_resolution (6_test_multispectral_SR_fuse.py) -- then keeps
only the fused NIR band; R/G/B use their own (better) stage-8 values.
Feeding NIR alone into gram_schmidt_fusion is a degenerate case: for a
single-band input, synthetic_pan == ms_img exactly, which forces the GS
coefficient to 1.0 and collapses the output to a copy of pan_img, discarding
the real NIR data.

masked_gram_schmidt_fusion() adds nodata masking (absent from the original,
since opensr-test tiles have no nodata) so invalid pixels don't bias the
fusion statistics.

Usage:
    python 9_fuse_nir_gs_custom_data.py \
        --rgb_lr path/to/rgb.tif --nir path/to/nir.tif \
        --sr_rgb path/to/sr_rgb.tif
"""

import argparse
import os
import subprocess

import numpy as np
import rasterio
import torch
import torch.nn.functional as F


def write_stats_aux_xml(path: str):
    """Cache band statistics into <path>.aux.xml via `gdalinfo -stats`."""
    try:
        subprocess.run(["gdalinfo", "-stats", path], capture_output=True, check=False)
    except FileNotFoundError:
        print(f"  Warning: gdalinfo not found on PATH, skipped .aux.xml for {path}")


# ---------------------------------------------------------------------------
# Copied verbatim from 6_test_multispectral_SR_fuse.py::gram_schmidt_fusion.
# Kept for reference (not called by run() -- see masked_gram_schmidt_fusion).
# ---------------------------------------------------------------------------
def gram_schmidt_fusion(ms_img, pan_img):
    """
    Apply Gram-Schmidt pan-sharpening
    Args:
        ms_img: Multispectral image tensor (B, C, H, W)
        pan_img: RGB or Pan image tensor (B, 3/1, H, W)
    Returns:
        Pansharpened image tensor (B, C, H, W)
    """
    # Convert RGB pan to grayscale if needed
    #ms_img = normalize_lr_image(ms_img)
    #pan_img = normalize_hr_image(pan_img)

    if pan_img.shape[1] == 3:
        #pan_img = 0.2989 * pan_img[:,0:1] + 0.5870 * pan_img[:,1:2] + 0.1140 * pan_img[:,2:3]
        pan_img = (pan_img[:,0:1] +  pan_img[:,1:2] +  pan_img[:,2:3])/3

    # Ensure spatial dimensions match
    # if pan_img.shape[-2:] != ms_img.shape[-2:]:
    #     pan_img = nn.functional.interpolate(pan_img, size=ms_img.shape[-2:],
    #                                      mode='bilinear', align_corners=False)

    # Calculate mean of each band
    ms_mean = ms_img.mean(dim=(2, 3), keepdim=True)

    # Center the data
    ms_centered = ms_img - ms_mean

    # Create synthetic pan by averaging MS bands
    synthetic_pan = ms_img.mean(dim=1, keepdim=True)

    # Prepare tensors for covariance calculation
    ms_centered_flat = ms_centered.flatten(start_dim=2)  # (B, C, H*W)
    synthetic_pan_flat = synthetic_pan.flatten(start_dim=2)  # (B, 1, H*W)

    # Calculate covariance and variance
    covariance = torch.bmm(ms_centered_flat, synthetic_pan_flat.transpose(1, 2))  # (B, C, 1)
    covariance = covariance / ms_centered_flat.shape[2]  # Normalize by number of pixels

    variance = synthetic_pan_flat.var(dim=2, keepdim=True, unbiased=False) + 1e-6

    # Calculate GS coefficients
    coefficients = (covariance / variance).unsqueeze(-1)  # (B, C, 1, 1)

    # match the shape of , ms_centered and synthetic_pan to pan_img
    # Apply bilinear interpolation to ms_centered
    ms_centered = F.interpolate(ms_centered, size=pan_img.shape[-2:], mode='bilinear', align_corners=False)
    # Apply bilinear interpolation to synthetic_pan
    synthetic_pan = F.interpolate(synthetic_pan, size=pan_img.shape[-2:], mode='bilinear', align_corners=False)
    # Apply bilinear interpolation to coefficients
    coefficients = F.interpolate(coefficients, size=pan_img.shape[-2:], mode='bilinear', align_corners=False)

    # Apply GS transformation
    pansharpened = ms_centered + coefficients * (pan_img - synthetic_pan)
    pansharpened = pansharpened + ms_mean

    return pansharpened
# ---------------------------------------------------------------------------
# End of verbatim copy
# ---------------------------------------------------------------------------


def masked_gram_schmidt_fusion(ms_img, pan_img, valid_mask):
    """
    Same steps as gram_schmidt_fusion above, with every mean/covariance/
    variance restricted to valid_mask == 1 pixels.

    Args:
        ms_img: (B, C, H, W), C >= 2 (do not call with C == 1 -- see
            module docstring on the degenerate single-band case)
        pan_img: (B, 3 or 1, H_hr, W_hr)
        valid_mask: (B, 1, H, W), 1.0 at valid pixels, 0.0 at nodata
    """
    if pan_img.shape[1] == 3:
        pan_img = (pan_img[:, 0:1] + pan_img[:, 1:2] + pan_img[:, 2:3]) / 3

    B = ms_img.shape[0]
    n_valid = valid_mask.sum(dim=(2, 3), keepdim=True).clamp(min=1)  # (B,1,1,1)

    ms_mean = (ms_img * valid_mask).sum(dim=(2, 3), keepdim=True) / n_valid  # (B,C,1,1)
    ms_centered = (ms_img - ms_mean) * valid_mask

    synthetic_pan = ms_img.mean(dim=1, keepdim=True)  # (B,1,H,W), raw per-pixel band-mean
    synthetic_pan_valid = synthetic_pan * valid_mask
    sp_mean = synthetic_pan_valid.sum(dim=(2, 3), keepdim=True) / n_valid  # (B,1,1,1)

    ms_centered_flat = ms_centered.flatten(start_dim=2)  # (B,C,HW)
    sp_flat = synthetic_pan_valid.flatten(start_dim=2)  # (B,1,HW)

    covariance = torch.bmm(ms_centered_flat, sp_flat.transpose(1, 2)) / n_valid.view(B, 1, 1)  # (B,C,1)

    sp_centered_flat = (synthetic_pan - sp_mean).flatten(start_dim=2) * valid_mask.flatten(start_dim=2)
    variance = (sp_centered_flat ** 2).sum(dim=2, keepdim=True) / n_valid.view(B, 1, 1) + 1e-6  # (B,1,1)

    coefficients = (covariance / variance).unsqueeze(-1)  # (B,C,1,1)

    ms_centered_up = F.interpolate(ms_centered, size=pan_img.shape[-2:], mode="bilinear", align_corners=False)
    synthetic_pan_up = F.interpolate(synthetic_pan, size=pan_img.shape[-2:], mode="bilinear", align_corners=False)
    coefficients_up = F.interpolate(coefficients, size=pan_img.shape[-2:], mode="bilinear", align_corners=False)

    pansharpened = ms_centered_up + coefficients_up * (pan_img - synthetic_pan_up)
    pansharpened = pansharpened + ms_mean

    return pansharpened


def run(args):
    with rasterio.open(args.rgb_lr) as src:
        rgb_lr = src.read().astype(np.float32)  # (>=3, H_lr, W_lr)
        nodata_rgb = src.nodata

    with rasterio.open(args.nir) as src:
        nir = src.read(1).astype(np.float32)  # (H_lr, W_lr)
        nodata_nir = src.nodata

    with rasterio.open(args.sr_rgb) as src:
        sr_rgb = src.read().astype(np.float32)  # (3, H_hr, W_hr), from stage 8
        profile = src.profile.copy()

    if args.band_order == "rgb":
        r, g, b = rgb_lr[0], rgb_lr[1], rgb_lr[2]
    elif args.band_order == "bgr":
        b, g, r = rgb_lr[0], rgb_lr[1], rgb_lr[2]
    else:
        raise ValueError("--band_order must be 'rgb' or 'bgr'")

    # Same band order as the original 10m group: [Blue, Green, Red, NIR]
    ms_img_np = np.stack([b, g, r, nir], axis=0)  # (4, H_lr, W_lr)
    ms_img = torch.from_numpy(ms_img_np).unsqueeze(0)  # (1, 4, H_lr, W_lr)

    nodata_rgb_val = 0.0 if nodata_rgb is None else float(nodata_rgb)
    nodata_nir_val = 0.0 if nodata_nir is None else float(nodata_nir)
    valid_np = (
        (r != nodata_rgb_val) & (g != nodata_rgb_val) & (b != nodata_rgb_val)
        & (nir != nodata_nir_val)
    ).astype(np.float32)
    valid_mask = torch.from_numpy(valid_np).unsqueeze(0).unsqueeze(0)  # (1, 1, H_lr, W_lr)
    print(f"Valid pixels for GS statistics: {valid_np.mean() * 100:.1f}%")

    pan_img = torch.from_numpy(sr_rgb).unsqueeze(0)  # (1, 3, H_hr, W_hr)

    with torch.no_grad():
        fused = masked_gram_schmidt_fusion(ms_img, pan_img, valid_mask)  # (1, 4, H_hr, W_hr)

    fused_nir_np = fused[0, 3].numpy().astype(np.float32)  # keep only the fused NIR band
    out_data = np.concatenate([sr_rgb, fused_nir_np[np.newaxis]], axis=0)  # R,G,B (stage 8) + NIR (fused)

    profile.update(count=4, dtype="float32", compress="deflate", nodata=None)

    # sr_ + NIR source filename (not RGB's), so this never collides with
    # stage 8's "sr_" + RGB-filename intermediate in the same folder
    if args.output:
        output_path = args.output
    else:
        out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.nir))
        output_path = os.path.join(out_dir, "sr_" + os.path.basename(args.nir))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        for i, name in enumerate(["Red_SR", "Green_SR", "Blue_SR", "NIR_SR"], start=1):
            dst.write(out_data[i - 1], i)
            dst.update_tags(i, name=name)
    write_stats_aux_xml(output_path)

    print(f"Done. Fused 4-band (R,G,B,NIR) output saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Stage 9: Gram-Schmidt NIR fusion (4-band group) onto the stage-8 SR-RGB output"
    )
    parser.add_argument("--rgb_lr", required=True,
                         help="Original LR RGB GeoTIFF (same file passed to 8_sr_rgb_custom_data.py --rgb)")
    parser.add_argument("--nir", required=True, help="Original LR NIR GeoTIFF (1 band)")
    parser.add_argument("--sr_rgb", required=True,
                         help="Float32 SR-RGB GeoTIFF produced by 8_sr_rgb_custom_data.py")
    parser.add_argument("-o", "--output", default=None,
                         help="Output 4-band fused GeoTIFF path. If omitted, defaults to "
                              "'sr_' + the input NIR filename (TP naming convention), written "
                              "into --out_dir (or the NIR file's own directory).")
    parser.add_argument("--out_dir", default=None,
                         help="Directory for the auto-named output when --output is omitted "
                              "(default: same directory as --nir)")
    parser.add_argument("--band_order", default="rgb", choices=["rgb", "bgr"],
                         help="Band order in --rgb_lr (must match what was used for --rgb in stage 8)")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
