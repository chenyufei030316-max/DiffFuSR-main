#!/usr/bin/env python
# Filename: 8a_sr_rgb_nir_custom.py
"""
Merge 8_sr_rgb_custom_data.py and 9_fuse_nir_gs_custom_data.py into this script, 
allowing input four bands (RGB + NIR), and output four bands directly (RGB + NIR). 
"""


import os,sys
import argparse
import glob

# copy 8_sr_rgb_custom_data.py to m8_sr_rgb_custom_data.py to allow the import (module name cannot start with a number)
# copy 9_fuse_nir_gs_custom_data.py.py to m9_fuse_nir_gs_custom_data.py.py to allow the import (module name cannot start with a number)
from m8_sr_rgb_custom_data import load_sr_model,sr_image_tiled
from m9_fuse_nir_gs_custom_data import masked_gram_schmidt_fusion

import rasterio
from rasterio.transform import Affine
import numpy as np
import torch

# add log file
import logging
log_file= 's2_rgb_nir_super_resolution.log'
log_level = logging.INFO  # records messages with level INFO
# logs to appear both in the terminal and in a file
logging.basicConfig(level=log_level,
                    format="%(asctime)s - %(levelname)s - %(message)s",
                    handlers=[
                            logging.FileHandler(log_file),
                            logging.StreamHandler()
                            ],
                            force=True
                            )


def check_s2_RGB_NIR_bands(img_file):
    '''
    By default, the Sentinel-2 tif file donwload from GEE has four bands, 1 to 4 bands are: B4 (Red), B3 (Green), B2 (Blue), B8 (NIR)
    Check if the input file match the description above
    '''
    with rasterio.open(img_file) as src:
        num_bands = src.count
        # get band Description for each band
        band_descriptions = [src.descriptions[i] for i in range(num_bands)]
        band_des_str = ','.join(band_descriptions)
        if band_des_str != 'B4,B3,B2,B8':
            logging.error(f"Input image must have 4 bands (RGB + NIR) with descriptions 'B4,B3,B2,B8', but found {num_bands} bands with descriptions '{band_des_str}' in {img_file}")
            return False

    return True

def check_input_file(img_file):
    '''
    Check if the input file is valid
    '''
    if not os.path.isfile(img_file):
        logging.error(f"Input file does not exist: {img_file}")
        return False

    # check if the file has four bands
    return check_s2_RGB_NIR_bands(img_file)


def super_resolution_s2_RGB(model, device, scale, rgb_range, r, g, b,tile=160, overlap=16):
    '''
    Spatial enhancement for RGB bands of Sentinel-2 imagery.
    Similar to the function: process_one_rgb in m8_sr_rgb_custom_data.py, but modified to return the output array instead of saving to a file.
    '''
    stacked = np.stack([r, g, b], axis=0)
    # Auto-detect the input's value range (unlike opensr-test's fixed
    # reflectance*10000 convention, your data's range isn't known ahead of time)
    vmax = stacked.max()
    scale_factor = rgb_range / vmax if vmax > rgb_range else 1.0

    lr_rgb = torch.from_numpy(stacked * scale_factor).unsqueeze(0)  # (1, 3, H, W)

    sr_rgb = sr_image_tiled(model, lr_rgb, device, scale=scale, tile=tile, overlap=overlap)
    sr_rgb = sr_rgb.clamp(0, rgb_range)

    sr_rgb_out = (sr_rgb.squeeze(0).numpy() / scale_factor).astype(np.float32)
    return sr_rgb_out
 

def enhance_nir_band_via_gram_schmidt_fusion(r, g, b, nir, nodata, sr_rgb):
    '''
    Spatial enhancement for NIR band of Sentinel-2 imagery.
    Similar to the function: process_one_fusion in m9_fuse_nir_gs_custom_data.py, but modified to return the output array instead of saving to a file.
    '''

    # Same band order as the original 10m group: [Blue, Green, Red, NIR]
    ms_img = torch.from_numpy(np.stack([b, g, r, nir], axis=0)).unsqueeze(0)  # (1, 4, H_lr, W_lr)

    nodata_val = 0.0 if nodata is None else float(nodata)
    valid_np = (
        (r != nodata_val) & (g != nodata_val) & (b != nodata_val)
        & (nir != nodata_val)
    ).astype(np.float32)
    valid_mask = torch.from_numpy(valid_np).unsqueeze(0).unsqueeze(0)  # (1, 1, H_lr, W_lr)

    pan_img = torch.from_numpy(sr_rgb).unsqueeze(0)  # (1, 3, H_hr, W_hr)

    with torch.no_grad():
        fused = masked_gram_schmidt_fusion(ms_img, pan_img, valid_mask)  # (1, 4, H_hr, W_hr)

    fused_nir_np = fused[0, 3].numpy().astype(np.float32)  # keep only the fused NIR band
    out_data = np.concatenate([sr_rgb, fused_nir_np[np.newaxis]], axis=0)  # R,G,B (stage 8) + NIR (fused)

    return out_data



def super_resolution_s2_RGB_NIR(img_list:list, out_dir:str, DiffFuSR_checkpoint:str, gpu:str, tile=160, tile_overlap=16):
    '''
    Spatial enhancement for RGB (DiffFuSR) and NIR (fusion) bands of Sentinel-2 imagery
    '''
    # load models for RGB super-resolution
    model, device, scale, rgb_range = load_sr_model(DiffFuSR_checkpoint, gpu)

    if out_dir is None:
        out_dir = os.getcwd()
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)    
    
    # process each image
    for idx, img_path in enumerate(img_list):
        if idx % 10 == 0:
            logging.info(f"Processing {idx+1}/{len(img_list)}: {img_path}")

        output_path = os.path.join(out_dir, f"{os.path.basename(img_path).split('.')[0]}_sr.tif")
        if os.path.isfile(output_path):
            logging.warning(f"Output file already exists, skipping: {output_path}, please delete it first if you want to re-run the processing.")
            continue

        if check_input_file(img_path) is False:
            logging.error(f"Skipping invalid input file: {img_path}")
            continue

        # 1 to 4 bands are: B4 (Red), B3 (Green), B2 (Blue), B8 (NIR)
        with rasterio.open(img_path) as src:
            img_data = src.read().astype(np.float32)  # (>=3, H, W)
            data_type = src.dtypes[0]
            profile = src.profile.copy()
            transform = src.transform
            nodata_img = src.nodata
            r, g, b = img_data[0], img_data[1], img_data[2]
            nir = img_data[3]  # NIR band
        
            # super-resolution for RGB bands
            sr_rgb_out = super_resolution_s2_RGB(model, device, scale, rgb_range, r, g, b, tile=tile, overlap=tile_overlap)

            # fusion for NIR band
            out_data = enhance_nir_band_via_gram_schmidt_fusion(r, g, b, nir, nodata_img, sr_rgb_out)

            # change to original uint16 (risky, but we assume the input is uint16 and the output is scaled back to the same range)
            out_data = out_data.astype(data_type)
            if transform is not None:
                new_transform = Affine(
                    transform.a / scale, transform.b, transform.c,
                    transform.d, transform.e / scale, transform.f,
                )
            else:
                new_transform = None

            profile.update(count=out_data.shape[0], width=out_data.shape[2], height=out_data.shape[1],
                             transform=new_transform)

            # save the output to a new GeoTIFF file
            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(out_data)
                # add tag descriptions for each band
                for i, name in enumerate(["B4_Red_SR", "B3_Green_SR", "B2_Blue_SR", "B8_NIR_SR"], start=1):
                            dst.update_tags(i, name=name)


def main(args):

    input_arg = args.input
    img_extensions = (
        ".tif",
        ".tiff",
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp"
    )
    if os.path.isfile(input_arg) and input_arg.endswith(".txt"):
        # file list in txt
        with open(input_arg, "r") as f_obj:
            img_file_list = [
                line.strip()
                for line in f_obj.readlines()
                if line.strip()
            ]

    elif os.path.isfile(input_arg):
        # one file
        img_file_list = [input_arg]

    elif os.path.isdir(input_arg):
        # files are in a directory
        img_file_list = []

        for ext in img_extensions:
            img_file_list.extend(
                glob.glob(os.path.join(input_arg, f"*{ext}"))
            )
            img_file_list.extend(
                glob.glob(os.path.join(input_arg, f"*{ext.upper()}"))
            )

        img_file_list = sorted(img_file_list)

    else:
        raise IOError(
            f"Unknown input: {input_arg}. "
            f"Please input the path to a txt file, an image file, or a folder."
        )

    if len(img_file_list) == 0:
        raise IOError(f"No valid image files found from input: {input_arg}")

    logging.info(f"Total {len(img_file_list)} image file(s)")
    if not os.path.isfile(args.checkpoint):
        raise IOError(f"Checkpoint file not found: {args.checkpoint}")

    super_resolution_s2_RGB_NIR(img_file_list, args.out_dir, args.checkpoint, args.gpu, tile=args.tile, tile_overlap=args.overlap)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
            description="Spatial enhancement for RGB (DiffFuSR) and NIR (fusion) bands of Sentinel-2 imagery"
        )
    
    parser.add_argument("input", default=None, help="Input RGB + NIR GeoTIFF (>=3 bands) OR a folder/txt containing image files")


    parser.add_argument("-o", "--output", default=None,
                            help="If omitted, defaults to the input + '_sr' ")

    parser.add_argument("--out_dir", default=None,
                            help="directory for saving the output, if omitted (default: save to current directory). ")
    
    parser.add_argument("-c", "--checkpoint",
                            default="logs/blindsrsnf_aniso_worldstrat_degraded_harmfac_10000_large/version_7/checkpoints/last.ckpt",
                            help="SR model checkpoint path")
    parser.add_argument("-g", "--gpu", default="0", help="GPU index, or empty string for CPU")
    
    parser.add_argument("--tile", type=int, default=160,
                            help="Tile size in LR pixels for tiled inference (default 160)")
    parser.add_argument("--overlap", type=int, default=16,
                            help="Tile overlap in LR pixels (default 16)")

    args = parser.parse_args()
    
    main(args)