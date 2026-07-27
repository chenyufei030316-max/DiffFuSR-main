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

Two modes, sharing the same per-scene logic:

Single-scene:
    python 9_fuse_nir_gs_custom_data.py \
        --rgb_lr path/to/rgb.tif --nir path/to/nir.tif \
        --sr_rgb path/to/sr_rgb.tif

Batch (must run 8_sr_rgb_custom_data.py --cell_list ... first, into the same
--out_dir, so each cell/year already has its sr_<rgb filename>.tif):
    python 9_fuse_nir_gs_custom_data.py \
        --cell_list redraw_226_cells.txt \
        --tp_dir /path/to/TP \
        --out_dir super_training_data \
        --years 2019 2020 2021 2022 2023 2024 \
        --save_png
"""

import argparse
import glob
import os
import time

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from PIL import Image


def save_nirgb_png(out_data: np.ndarray, path: str):
    """
    8-bit NIR-G-B composite preview of the fused result (NIR in the Red
    channel slot, matching the TP dataset's own s2nir_*.png convention).
    out_data: (4, H, W) float array in [Red, Green, Blue, NIR] order.
    """
    nir, green, blue = out_data[3], out_data[1], out_data[2]
    composite = np.clip(np.round(np.stack([nir, green, blue], axis=-1)), 0, 255).astype(np.uint8)
    Image.fromarray(composite).save(path)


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


def process_one_fusion(rgb_lr_path, nir_path, sr_rgb_path, output_path,
                        band_order="rgb", save_png=False, png_path=None):
    """
    Run stage 9 for a single scene, writing output_path (+ NIR-G-B .png if
    save_png). png_path defaults to '<output stem>_nirgb.png' when not given.
    """
    with rasterio.open(rgb_lr_path) as src:
        rgb_lr = src.read().astype(np.float32)  # (>=3, H_lr, W_lr)
        nodata_rgb = src.nodata

    with rasterio.open(nir_path) as src:
        nir = src.read(1).astype(np.float32)  # (H_lr, W_lr)
        nodata_nir = src.nodata

    with rasterio.open(sr_rgb_path) as src:
        sr_rgb = src.read().astype(np.float32)  # (3, H_hr, W_hr), from stage 8
        profile = src.profile.copy()

    if band_order == "rgb":
        r, g, b = rgb_lr[0], rgb_lr[1], rgb_lr[2]
    elif band_order == "bgr":
        b, g, r = rgb_lr[0], rgb_lr[1], rgb_lr[2]
    else:
        raise ValueError("band_order must be 'rgb' or 'bgr'")

    # Same band order as the original 10m group: [Blue, Green, Red, NIR]
    ms_img = torch.from_numpy(np.stack([b, g, r, nir], axis=0)).unsqueeze(0)  # (1, 4, H_lr, W_lr)

    nodata_rgb_val = 0.0 if nodata_rgb is None else float(nodata_rgb)
    nodata_nir_val = 0.0 if nodata_nir is None else float(nodata_nir)
    valid_np = (
        (r != nodata_rgb_val) & (g != nodata_rgb_val) & (b != nodata_rgb_val)
        & (nir != nodata_nir_val)
    ).astype(np.float32)
    valid_mask = torch.from_numpy(valid_np).unsqueeze(0).unsqueeze(0)  # (1, 1, H_lr, W_lr)

    pan_img = torch.from_numpy(sr_rgb).unsqueeze(0)  # (1, 3, H_hr, W_hr)

    with torch.no_grad():
        fused = masked_gram_schmidt_fusion(ms_img, pan_img, valid_mask)  # (1, 4, H_hr, W_hr)

    fused_nir_np = fused[0, 3].numpy().astype(np.float32)  # keep only the fused NIR band
    out_data = np.concatenate([sr_rgb, fused_nir_np[np.newaxis]], axis=0)  # R,G,B (stage 8) + NIR (fused)

    profile.update(count=4, dtype="float32", compress="deflate", nodata=None)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        for i, name in enumerate(["Red_SR", "Green_SR", "Blue_SR", "NIR_SR"], start=1):
            dst.write(out_data[i - 1], i)
            dst.update_tags(i, name=name)

    if save_png:
        save_nirgb_png(out_data, png_path or (os.path.splitext(output_path)[0] + "_nirgb.png"))

    return output_path, valid_np.mean()


def run_single(args):
    if args.output:
        output_path = args.output
    else:
        out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.nir))
        output_path = os.path.join(out_dir, "sr_" + os.path.basename(args.nir))

    _, valid_frac = process_one_fusion(args.rgb_lr, args.nir, args.sr_rgb, output_path,
                                        args.band_order, args.save_png)
    print(f"Valid pixels for GS statistics: {valid_frac * 100:.1f}%")
    print(f"Done. Fused 4-band (R,G,B,NIR) output saved to: {output_path}")


def run_batch(args):
    with open(args.cell_list) as f:
        cell_ids = [line.strip() for line in f if line.strip()]
    total = len(cell_ids) * len(args.years)
    print(f"{len(cell_ids)} cells x {len(args.years)} years = {total} scenes")

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "run_stage9.log")
    err_path = os.path.join(args.out_dir, "errors_stage9.log")

    done = skip = fail = 0
    t0 = time.time()

    with open(log_path, "a") as log, open(err_path, "a") as err:
        for ci, cell_id in enumerate(cell_ids):
            cell_dir = os.path.join(args.out_dir, cell_id)
            for year in args.years:
                rgb_matches = glob.glob(os.path.join(args.tp_dir, cell_id, f"s2_{year}_id{cell_id}_*.tif"))
                nir_matches = glob.glob(os.path.join(args.tp_dir, cell_id, f"s2nir_{year}_id{cell_id}_*.tif"))
                if not rgb_matches or not nir_matches:
                    err.write(f"[MISSING SOURCE] {cell_id} {year}\n")
                    fail += 1
                    continue
                rgb_lr_path, nir_path = rgb_matches[0], nir_matches[0]

                # Matches the naming stage 8 (batch mode) writes: s2_... -> s2_super_...
                sr_rgb_path = os.path.join(
                    cell_dir, os.path.basename(rgb_lr_path).replace("s2_", "s2_super_", 1))
                if not os.path.exists(sr_rgb_path):
                    err.write(f"[MISSING STAGE8 OUTPUT] {cell_id} {year}: {sr_rgb_path}\n")
                    fail += 1
                    continue

                # s2nir_<year>_id... -> s2nir_super_<year>_id..., matching
                # ../super-data/'s naming convention
                nir_super_name = os.path.basename(nir_path).replace("s2nir_", "s2nir_super_", 1)
                output_path = os.path.join(cell_dir, nir_super_name)
                png_path = os.path.join(cell_dir, os.path.splitext(nir_super_name)[0] + ".png")
                if os.path.exists(output_path):
                    skip += 1
                    continue
                try:
                    process_one_fusion(rgb_lr_path, nir_path, sr_rgb_path, output_path,
                                        args.band_order, args.save_png, png_path)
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
        description="Stage 9: Gram-Schmidt NIR fusion (4-band group) onto the stage-8 SR-RGB output"
    )
    parser.add_argument("--rgb_lr", default=None,
                         help="Single-scene mode: original LR RGB GeoTIFF (same file passed to "
                              "8_sr_rgb_custom_data.py --rgb)")
    parser.add_argument("--nir", default=None, help="Single-scene mode: original LR NIR GeoTIFF (1 band)")
    parser.add_argument("--sr_rgb", default=None,
                         help="Single-scene mode: float32 SR-RGB GeoTIFF produced by 8_sr_rgb_custom_data.py")
    parser.add_argument("-o", "--output", default=None,
                         help="Single-scene mode: output 4-band fused GeoTIFF path. If omitted, "
                              "defaults to 'sr_' + the input NIR filename, written into --out_dir "
                              "(or the NIR file's own directory).")
    parser.add_argument("--cell_list", default=None,
                         help="Batch mode: text file of H3 cell ids, one per line")
    parser.add_argument("--tp_dir", default=None,
                         help="Batch mode: TP dataset root (contains <cell_id>/s2_<year>_.../s2nir_<year>_...)")
    parser.add_argument("--years", nargs="+", default=None,
                         help="Batch mode: years to process, e.g. 2019 2020 2021 2022 2023 2024")
    parser.add_argument("--out_dir", default=None,
                         help="Single-scene mode: directory for the auto-named output when --output "
                              "is omitted (default: same directory as --nir). "
                              "Batch mode: required, must match the --out_dir used for stage 8 "
                              "(one subfolder per cell id, containing its sr_<rgb file>.tif already).")
    parser.add_argument("--band_order", default="rgb", choices=["rgb", "bgr"],
                         help="Band order in --rgb_lr (must match what was used for --rgb in stage 8)")
    parser.add_argument("--save_png", action="store_true",
                         help="Also save an 8-bit NIR-G-B composite preview PNG alongside each fused TIF")
    args = parser.parse_args()

    if args.cell_list:
        if not args.tp_dir or not args.years or not args.out_dir:
            parser.error("--cell_list requires --tp_dir, --years and --out_dir")
        run_batch(args)
    else:
        if not (args.rgb_lr and args.nir and args.sr_rgb):
            parser.error("either --rgb_lr/--nir/--sr_rgb (single-scene) or --cell_list (batch) is required")
        run_single(args)


if __name__ == "__main__":
    main()
