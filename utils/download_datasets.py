"""
utils/download_datasets.py
Helpers to download and prepare satellite datasets for Smart City Segmentation.

Supported:
  1. DeepGlobe Land Cover   – Kaggle (requires Kaggle API key)
  2. Massachusetts Roads     – Public mirror download
  3. SpaceNet                – AWS S3 (requires AWS CLI)

Usage:
    python utils/download_datasets.py --dataset deepglobe  --out dataset/deepglobe
    python utils/download_datasets.py --dataset massachusetts --out dataset/massachusetts
    python utils/download_datasets.py --dataset spacenet   --out dataset/spacenet
"""

import os
import sys
import argparse
import subprocess
import zipfile
import tarfile
from pathlib import Path


# ─────────────────────────────────────────────────────────────────
# DEEPGLOBE LAND COVER
# https://www.kaggle.com/datasets/balraj98/deepglobe-land-cover-classification-dataset
# ─────────────────────────────────────────────────────────────────

def download_deepglobe(out_dir: str):
    """Download DeepGlobe via Kaggle API."""
    print("\n── DeepGlobe Land Cover ─────────────────────────────────")
    print("Requires Kaggle API credentials (~/.kaggle/kaggle.json)")
    print("Get them at: https://www.kaggle.com/account → API → Create Token\n")

    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d",
             "balraj98/deepglobe-land-cover-classification-dataset",
             "-p", out_dir, "--unzip"],
            check=True
        )
        print(f"[OK] DeepGlobe downloaded to {out_dir}")
        _print_deepglobe_structure(out_dir)
    except FileNotFoundError:
        print("[!] kaggle CLI not found. Install: pip install kaggle")
        print("    Then set up ~/.kaggle/kaggle.json")
    except subprocess.CalledProcessError as e:
        print(f"[!] Download failed: {e}")


def _print_deepglobe_structure(out_dir):
    print(f"""
After download, your folder should look like:
  {out_dir}/
    <id>_sat.jpg    ← satellite image
    <id>_mask.png   ← RGB segmentation mask

Training command:
  python train.py --dataset_root {out_dir} --dataset_type deepglobe
""")


# ─────────────────────────────────────────────────────────────────
# MASSACHUSETTS ROADS DATASET
# http://cs.cmu.edu/~vmr/datasets/massachusetts_roads/
# Mirror: https://www.cs.toronto.edu/~vmnih/data/
# ─────────────────────────────────────────────────────────────────

def download_massachusetts(out_dir: str):
    """Download Massachusetts Roads Dataset."""
    print("\n── Massachusetts Roads Dataset ──────────────────────────")

    base_url = "https://www.cs.toronto.edu/~vmnih/data/mass_roads"
    splits   = ["train", "valid", "test"]

    Path(out_dir).mkdir(parents=True, exist_ok=True)

    for split in splits:
        split_dir = Path(out_dir) / split
        for subfolder in ["sat", "map"]:
            d = split_dir / subfolder
            d.mkdir(parents=True, exist_ok=True)

        # Attempt to download using wget
        sat_url = f"{base_url}/{split}/sat.zip"
        map_url = f"{base_url}/{split}/map.zip"

        for url, folder in [(sat_url, "sat"), (map_url, "map")]:
            zip_path = split_dir / f"{folder}.zip"
            print(f"  Downloading {url} ...")
            try:
                subprocess.run(
                    ["wget", "-q", "--show-progress", "-O", str(zip_path), url],
                    check=True
                )
                with zipfile.ZipFile(zip_path, "r") as z:
                    z.extractall(split_dir / folder)
                zip_path.unlink()
                print(f"  [OK] {split}/{folder}")
            except Exception as e:
                print(f"  [!] Failed to download {url}: {e}")

    _print_massachusetts_structure(out_dir)


def _print_massachusetts_structure(out_dir):
    print(f"""
Expected structure after download:
  {out_dir}/
    train/
      sat/    ← .tiff satellite images
      map/    ← .tif  binary road masks
    valid/
      sat/
      map/

Training command:
  python train.py \\
    --dataset_root {out_dir} \\
    --dataset_type massachusetts \\
    --mask_format binary_roads
""")


# ─────────────────────────────────────────────────────────────────
# SPACENET (AWS S3)
# https://spacenet.ai/datasets/
# ─────────────────────────────────────────────────────────────────

def download_spacenet(out_dir: str, city="Vegas"):
    """Print SpaceNet download instructions (requires AWS CLI)."""
    print("\n── SpaceNet Building Footprints ─────────────────────────")
    print("SpaceNet is hosted on AWS S3. You need:")
    print("  1. AWS CLI installed: pip install awscli")
    print("  2. Register at https://spacenet.ai/ (free)")
    print()
    print("Download commands:")
    city_lower = city.lower()
    print(f"  # SpaceNet 2 (Buildings) – {city}")
    print(f"  aws s3 cp s3://spacenet-dataset/spacenet/SN2_buildings/tarballs/SN2_buildings_train_AOI_2_{city}.tar.gz {out_dir}/ --no-sign-request")
    print()
    print("After extracting, use:")
    print(f"  python train.py \\")
    print(f"    --dataset_root {out_dir} \\")
    print(f"    --dataset_type spacenet \\")
    print(f"    --mask_format binary_buildings")
    print()

    print("Available cities: Vegas, Paris, Shanghai, Khartoum")


# ─────────────────────────────────────────────────────────────────
# MINI DEMO DATASET
# Creates a tiny synthetic dataset so you can run train.py immediately
# without downloading anything.
# ─────────────────────────────────────────────────────────────────

def create_mini_demo_dataset(out_dir: str, n_train=50, n_val=10):
    """
    Generate a synthetic mini-dataset (index masks) for quick testing.
    Lets you run train.py immediately without downloading real data.
    """
    import numpy as np
    from PIL import Image

    print(f"\n── Creating Mini Demo Dataset ({n_train} train, {n_val} val) ──")

    rng = np.random.default_rng(0)

    for split, n in [("train", n_train), ("val", n_val)]:
        rgb_dir = Path(out_dir) / split / "rgb"
        seg_dir = Path(out_dir) / split / "seg"
        rgb_dir.mkdir(parents=True, exist_ok=True)
        seg_dir.mkdir(parents=True, exist_ok=True)

        for i in range(n):
            # Synthetic satellite-like image
            img = rng.integers(50, 220, (256, 256, 3), dtype=np.uint8)
            # Add colour-coded regions
            img[:80,  :,  :] = [40, 120, 40]    # vegetation (top)
            img[80:120, :, :] = [100, 100, 100]  # road strip
            img[120:, :80, :] = [180, 160, 130]  # barren
            img[120:, 80:, :] = [200, 200, 210]  # buildings

            # Corresponding 6-class index mask
            mask = np.zeros((256, 256), dtype=np.uint8)
            mask[:80,  :]    = 3   # vegetation
            mask[80:120, :]  = 2   # road
            mask[120:, :80]  = 5   # barren
            mask[120:, 80:]  = 1   # buildings
            # Water blob
            yy, xx = np.ogrid[:256, :256]
            circle = (xx - 200) ** 2 + (yy - 200) ** 2 <= 25 ** 2
            mask[circle] = 4

            # Save
            name = f"{i:04d}"
            Image.fromarray(img).save(rgb_dir / f"{name}.png")
            Image.fromarray(mask).save(seg_dir / f"{name}.png")

        print(f"  [OK] {split}: {n} images → {rgb_dir}")

    print(f"""
Mini dataset ready at {out_dir}/

Quick start:
  python train.py --dataset_root {out_dir} --epochs 5 --batch_size 2
""")


# ─────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Dataset Download Helper")
    p.add_argument("--dataset", required=True,
                   choices=["deepglobe", "massachusetts", "spacenet", "mini"],
                   help="Which dataset to download/prepare")
    p.add_argument("--out", default="dataset",
                   help="Output directory")
    p.add_argument("--spacenet_city", default="Vegas",
                   help="SpaceNet city (Vegas | Paris | Shanghai | Khartoum)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if   args.dataset == "deepglobe":    download_deepglobe(args.out)
    elif args.dataset == "massachusetts": download_massachusetts(args.out)
    elif args.dataset == "spacenet":     download_spacenet(args.out, args.spacenet_city)
    elif args.dataset == "mini":         create_mini_demo_dataset(args.out)
