"""
visualize.py - Smart City Segmentation: Batch Visualization Generator
Converts saved raw index-mask PNGs into colour overlays and comparison panels.
Can also be used standalone to visualise any folder of predictions.

Usage:
    python visualize.py                          # default paths
    python visualize.py --pred_dir runs/predictions --img_dir dataset/testImages
"""

import os
import argparse
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm

from dataset import index_to_color, CLASS_NAMES, CLASS_COLORS, NUM_CLASSES


def parse_args():
    p = argparse.ArgumentParser(description="Smart City – Batch Visualizer")
    p.add_argument("--pred_dir", default="runs/predictions",
                   help="Folder containing raw index-mask PNGs")
    p.add_argument("--img_dir",  default="dataset/testImages",
                   help="Folder with original satellite images (for side-by-side)")
    p.add_argument("--out_dir",  default="runs/predictions/visualizations")
    p.add_argument("--alpha",    type=float, default=0.45,
                   help="Opacity of colour mask in overlay (0–1)")
    p.add_argument("--no_overlay", action="store_true",
                   help="Save only colour mask, skip overlay composite")
    return p.parse_args()


def colourize_and_overlay(mask_path: str, img_dir: str,
                           out_dir: str, alpha: float, overlay: bool):
    """Process a single prediction mask."""
    name        = os.path.basename(mask_path)
    mask_index  = np.array(Image.open(mask_path).convert("L")).astype(np.int64)
    colour_mask = index_to_color(mask_index)

    # Try to find matching original image
    stem        = os.path.splitext(name)[0]
    orig_np     = None
    for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
        cand = os.path.join(img_dir, stem + ext)
        if os.path.exists(cand):
            orig_np = np.array(Image.open(cand).convert("RGB").resize(
                (mask_index.shape[1], mask_index.shape[0])
            ))
            break

    # Save colour mask
    Image.fromarray(colour_mask).save(os.path.join(out_dir, f"{stem}_colour.png"))

    # Save overlay if original exists
    if overlay and orig_np is not None:
        import cv2
        blended = cv2.addWeighted(
            orig_np.astype(np.float32),       1 - alpha,
            colour_mask.astype(np.float32),   alpha,
            0,
        ).astype(np.uint8)

        # Side-by-side panel
        panel = np.concatenate([orig_np, colour_mask, blended], axis=1)
        Image.fromarray(panel).save(os.path.join(out_dir, f"{stem}_panel.png"))


def main():
    args = parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    mask_files = sorted([
        os.path.join(args.pred_dir, f)
        for f in os.listdir(args.pred_dir)
        if f.lower().endswith(".png") and "colour" not in f and "panel" not in f
    ])

    if not mask_files:
        print(f"[Visualize] No mask PNGs found in {args.pred_dir}")
        return

    print(f"[Visualize] Processing {len(mask_files)} masks → {args.out_dir}")
    for path in tqdm(mask_files):
        try:
            colourize_and_overlay(
                path, args.img_dir, args.out_dir,
                args.alpha, not args.no_overlay,
            )
        except Exception as e:
            print(f"  [!] Failed on {path}: {e}")

    print(f"[Visualize] Done. Outputs in {args.out_dir}")


if __name__ == "__main__":
    main()
