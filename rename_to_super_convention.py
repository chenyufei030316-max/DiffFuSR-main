"""
One-off: rename already-completed batch outputs to match
/hdd10Tb/chenyf/super-data/'s naming convention:
    sr_s2_...tif/.png          -> s2_super_...tif/.png
    sr_s2nir_..._nirgb.png     -> s2nir_super_....png
    sr_s2nir_....tif           -> s2nir_super_....tif
"""
import glob
import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "super_training_data"

renamed = 0
for cell_dir in sorted(glob.glob(os.path.join(root, "*"))):
    if not os.path.isdir(cell_dir):
        continue
    for old_path in glob.glob(os.path.join(cell_dir, "sr_s2nir_*_nirgb.png")):
        new_name = os.path.basename(old_path).replace("sr_s2nir_", "s2nir_super_", 1).replace("_nirgb.png", ".png")
        os.rename(old_path, os.path.join(cell_dir, new_name))
        renamed += 1

    for old_path in glob.glob(os.path.join(cell_dir, "sr_s2nir_*.tif")):
        new_name = os.path.basename(old_path).replace("sr_s2nir_", "s2nir_super_", 1)
        os.rename(old_path, os.path.join(cell_dir, new_name))
        renamed += 1

    for old_path in glob.glob(os.path.join(cell_dir, "sr_s2_*")):
        new_name = os.path.basename(old_path).replace("sr_s2_", "s2_super_", 1)
        os.rename(old_path, os.path.join(cell_dir, new_name))
        renamed += 1

print(f"Renamed {renamed} files")
