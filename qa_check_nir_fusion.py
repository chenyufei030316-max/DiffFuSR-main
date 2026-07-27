"""
QA pass over all sr_s2nir_*.tif outputs from the batch run: flags NaN/Inf,
degenerate GS output (fused NIR collapsing to a copy of the RGB pan --
the bug found earlier, where mean(NIR) == mean(R,G,B)), and NIR stats far
outside a sane range, without needing to eyeball 1356 files individually.
"""
import glob
import os
import sys

import numpy as np
import rasterio

root = sys.argv[1] if len(sys.argv) > 1 else "super_training_data"
files = sorted(glob.glob(os.path.join(root, "*", "sr_s2nir_*.tif")))
print(f"Checking {len(files)} fused files...")

nan_inf = []
degenerate = []
extreme = []
nir_means, nir_stds = [], []

for fp in files:
    with rasterio.open(fp) as src:
        data = src.read().astype(np.float64)  # (4, H, W): R,G,B,NIR

    if not np.isfinite(data).all():
        nan_inf.append(fp)
        continue

    r, g, b, nir = data[0], data[1], data[2], data[3]
    rgb_mean = (r.mean() + g.mean() + b.mean()) / 3
    nir_mean = nir.mean()
    nir_std = nir.std()
    nir_means.append(nir_mean)
    nir_stds.append(nir_std)

    # Degenerate-fusion signature: fused NIR ~= mean(R,G,B) (the old bug)
    if abs(nir_mean - rgb_mean) < 0.5 and nir_std < 5:
        degenerate.append((fp, nir_mean, rgb_mean, nir_std))

    # Sanity range for this 8-bit-stretched-style data (bands were ~0-255)
    if nir_mean < -50 or nir_mean > 400 or nir_std > 150:
        extreme.append((fp, nir_mean, nir_std, nir.min(), nir.max()))

print(f"\n=== Summary ===")
print(f"Total files checked: {len(files)}")
print(f"NaN/Inf found: {len(nan_inf)}")
print(f"Degenerate (collapsed to RGB pan copy): {len(degenerate)}")
print(f"Extreme stats (mean/std out of sane range): {len(extreme)}")

if nir_means:
    nir_means = np.array(nir_means)
    nir_stds = np.array(nir_stds)
    print(f"\nNIR mean across all files: min={nir_means.min():.1f} max={nir_means.max():.1f} "
          f"avg={nir_means.mean():.1f} median={np.median(nir_means):.1f}")
    print(f"NIR std  across all files: min={nir_stds.min():.1f} max={nir_stds.max():.1f} "
          f"avg={nir_stds.mean():.1f} median={np.median(nir_stds):.1f}")

if nan_inf:
    print("\n--- Files with NaN/Inf ---")
    for f in nan_inf[:20]:
        print(f"  {f}")

if degenerate:
    print("\n--- Degenerate files (NIR mean ~= RGB pan mean, std too low) ---")
    for f, nm, rm, ns in degenerate[:20]:
        print(f"  {f}: nir_mean={nm:.1f} rgb_mean={rm:.1f} nir_std={ns:.1f}")

if extreme:
    print("\n--- Extreme stat files ---")
    for f, nm, ns, mn, mx in extreme[:20]:
        print(f"  {f}: mean={nm:.1f} std={ns:.1f} min={mn:.1f} max={mx:.1f}")
