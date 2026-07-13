"""
Stage 10: fuse LR NIR into the stage-8 SR-RGB output using the trained
neural-network fusion model (FusionNetwork), as an alternative to
Gram-Schmidt (9_fuse_nir_gs_custom_data.py).

FusionNetwork.forward() requires the full 12-band Sentinel-2 input (it
extracts x1..x12 for three resolution branches), which we don't have. But
its 10m branch, self.rrdb_block_10_fusion, is already a standalone
MTFNetFusion(rgb_in_nc=3, ms_in_nc=4, ...) submodule -- and those 4 bands
are exactly [Red, Green, Blue, NIR], what you have. This script loads the
full pretrained FusionNetwork checkpoint and calls that submodule
directly (stage 8's SR-RGB as the `rgb`/pan input, your original LR
[Red, Green, Blue, NIR] as `ms`) -- the same call FusionNetwork.forward()
makes internally for its 10m branch. No weights are modified or retrained.

Band order matters and differs from stage 9's GS script: this network
expects [Red, Green, Blue] for the pan input and [Red, Green, Blue, NIR]
for ms (see FusionNetwork.forward(), x1..x4), not [Blue, Green, Red, NIR].

Usage:
    python 10_fuse_nir_nn_custom_data.py \
        --rgb_lr path/to/rgb.tif --nir path/to/nir.tif \
        --sr_rgb path/to/sr_rgb.tif
"""

import argparse
import os
import subprocess

import numpy as np
import rasterio
import torch

from models.fusion_model import FusionNetwork

# Copied from 6_test_multispectral_SR_fuse.py::BAND_STATS (S2-10m entries only)
BAND_STATS_10M = {
    "Red": {"mean": 0.1318, "std": 0.1677},
    "Green": {"mean": 0.1162, "std": 0.1614},
    "Blue": {"mean": 0.0906, "std": 0.1672},
    "NIR": {"mean": 0.2588, "std": 0.1515},
}


def write_stats_aux_xml(path: str):
    """Cache band statistics into <path>.aux.xml via `gdalinfo -stats`."""
    try:
        subprocess.run(["gdalinfo", "-stats", path], capture_output=True, check=False)
    except FileNotFoundError:
        print(f"  Warning: gdalinfo not found on PATH, skipped .aux.xml for {path}")


def _stats_tensor(keys, device):
    means = torch.tensor([BAND_STATS_10M[k]["mean"] for k in keys]).view(1, len(keys), 1, 1)
    stds = torch.tensor([BAND_STATS_10M[k]["std"] for k in keys]).view(1, len(keys), 1, 1)
    return means.to(device), stds.to(device)


def normalize_rgb(x):
    means, stds = _stats_tensor(("Red", "Green", "Blue"), x.device)
    return (x - means) / stds


def normalize_ms(x):
    means, stds = _stats_tensor(("Red", "Green", "Blue", "NIR"), x.device)
    return (x - means) / stds


def denormalize_ms(x):
    means, stds = _stats_tensor(("Red", "Green", "Blue", "NIR"), x.device)
    return x * stds + means


def run(args):
    device = torch.device("cuda", int(args.gpu)) if args.gpu else torch.device("cpu")

    with rasterio.open(args.rgb_lr) as src:
        rgb_lr = src.read().astype(np.float32)  # (>=3, H_lr, W_lr)

    with rasterio.open(args.nir) as src:
        nir = src.read(1).astype(np.float32)  # (H_lr, W_lr)

    with rasterio.open(args.sr_rgb) as src:
        sr_rgb = src.read().astype(np.float32)  # (3, H_hr, W_hr), [Red,Green,Blue] from stage 8
        profile = src.profile.copy()

    if args.band_order == "rgb":
        r, g, b = rgb_lr[0], rgb_lr[1], rgb_lr[2]
    elif args.band_order == "bgr":
        b, g, r = rgb_lr[0], rgb_lr[1], rgb_lr[2]
    else:
        raise ValueError("--band_order must be 'rgb' or 'bgr'")

    ms_lr = torch.from_numpy(np.stack([r, g, b, nir], axis=0)).unsqueeze(0).to(device)  # (1,4,H_lr,W_lr)
    pan = torch.from_numpy(sr_rgb).unsqueeze(0).to(device)  # (1,3,H_hr,W_hr)

    # BAND_STATS_10M was fit on true [0,1]-scale reflectance; your data is an
    # arbitrary-range product (e.g. 0-255 stretched imagery, like stage 8's
    # input). Rescale both ms and pan by one shared factor -- so all 4 bands
    # stay in proportion to each other -- before normalizing, otherwise the
    # network sees wildly out-of-distribution values and its output diverges.
    vmax = max(ms_lr.max().item(), pan.max().item())
    scale_factor = 1.0 / vmax if vmax > 1.0 else 1.0
    print(f"Input value range: max={vmax:.1f}  ->  rescaling x{scale_factor:.6f} before BAND_STATS normalization")
    ms_lr_scaled = ms_lr * scale_factor
    pan_scaled = pan * scale_factor

    print(f"Loading FusionNetwork checkpoint: {args.checkpoint}")
    model = FusionNetwork(mode="eval")
    state_dict = torch.load(args.checkpoint, map_location=device)["state_dict"]
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    with torch.no_grad():
        output_10 = model.rrdb_block_10_fusion(normalize_rgb(pan_scaled), normalize_ms(ms_lr_scaled))  # (1,4,H_hr,W_hr)
        output_10 = denormalize_ms(output_10) / scale_factor  # back to sr_rgb's own raw units

    fused_nir_np = output_10[0, 3].cpu().numpy().astype(np.float32)  # keep only the NN-fused NIR band
    out_data = np.concatenate([sr_rgb, fused_nir_np[np.newaxis]], axis=0)  # R,G,B (stage 8) + NIR (NN fused)

    profile.update(count=4, dtype="float32", compress="deflate", nodata=None)

    # sr_nn_ + NIR source filename -- distinct from stage 9's "sr_" (GS) output
    if args.output:
        output_path = args.output
    else:
        out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.nir))
        output_path = os.path.join(out_dir, "sr_nn_" + os.path.basename(args.nir))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        for i, name in enumerate(["Red_SR", "Green_SR", "Blue_SR", "NIR_SR_NN"], start=1):
            dst.write(out_data[i - 1], i)
            dst.update_tags(i, name=name)
    write_stats_aux_xml(output_path)

    print(f"Done. NN-fused 4-band (R,G,B,NIR) output saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Stage 10: Neural-network NIR fusion (FusionNetwork 10m branch) onto the stage-8 SR-RGB output"
    )
    parser.add_argument("--rgb_lr", required=True,
                         help="Original LR RGB GeoTIFF (same file passed to 8_sr_rgb_custom_data.py --rgb)")
    parser.add_argument("--nir", required=True, help="Original LR NIR GeoTIFF (1 band)")
    parser.add_argument("--sr_rgb", required=True,
                         help="Float32 SR-RGB GeoTIFF produced by 8_sr_rgb_custom_data.py")
    parser.add_argument("-o", "--output", default=None,
                         help="Output 4-band fused GeoTIFF path. If omitted, defaults to "
                              "'sr_nn_' + the input NIR filename, written into --out_dir "
                              "(or the NIR file's own directory).")
    parser.add_argument("--out_dir", default=None,
                         help="Directory for the auto-named output when --output is omitted "
                              "(default: same directory as --nir)")
    parser.add_argument("-c", "--checkpoint",
                         default="logs/GSD/lightning_logs/version_64/checkpoints/latest-GSD-epoch=45-metric_val=0.667-loss_train=0.0368.ckpt",
                         help="FusionNetwork checkpoint path")
    parser.add_argument("-g", "--gpu", default="0", help="GPU index, or empty string for CPU")
    parser.add_argument("--band_order", default="rgb", choices=["rgb", "bgr"],
                         help="Band order in --rgb_lr (must match what was used for --rgb in stage 8)")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
