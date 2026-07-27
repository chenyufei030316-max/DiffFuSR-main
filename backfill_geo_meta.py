"""
One-off: remove .aux.xml sidecars from an already-completed batch run, and
backfill geo_meta_id<cell_id>_<suffix>.json per cell by reading the geo
info already embedded in one of that cell's existing SR tifs.
"""
import glob
import json
import os
import sys

import rasterio

root = sys.argv[1] if len(sys.argv) > 1 else "super_training_data"

removed = 0
written = 0
skipped_no_tif = []

for cell_dir in sorted(glob.glob(os.path.join(root, "*"))):
    if not os.path.isdir(cell_dir):
        continue
    cell_id = os.path.basename(cell_dir)

    for aux in glob.glob(os.path.join(cell_dir, "*.aux.xml")):
        os.remove(aux)
        removed += 1

    tifs = sorted(glob.glob(os.path.join(cell_dir, "sr_s2_*.tif")))
    if not tifs:
        skipped_no_tif.append(cell_id)
        continue

    stem = os.path.splitext(os.path.basename(tifs[0]))[0]
    suffix = stem.rsplit("_", 1)[-1]
    json_path = os.path.join(cell_dir, f"geo_meta_id{cell_id}_{suffix}.json")
    if os.path.exists(json_path):
        continue

    with rasterio.open(tifs[0]) as src:
        crs, transform = src.crs, src.transform
        width, height = src.width, src.height

    meta = {
        "cell_id": cell_id,
        "width": width,
        "height": height,
        "geotransform": [transform.c, transform.a, transform.b, transform.f, transform.d, transform.e],
        "epsg": crs.to_epsg() if crs is not None else None,
    }
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)
    written += 1

print(f"Removed {removed} .aux.xml files")
print(f"Wrote {written} geo_meta_*.json files")
if skipped_no_tif:
    print(f"Cells with no sr_s2_*.tif found (skipped): {skipped_no_tif}")
