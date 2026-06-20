"""
test.py - Smart City Segmentation: Test & Evaluation Script
• Computes per-class IoU / Dice on the validation set
• Runs inference on test images (no masks)
• Saves predicted mask PNGs and colour overlays
"""

import os
import argparse
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader

from dataset import (
    SmartCityDataset, InferenceDataset,
    get_val_transforms, get_inference_transforms,
    NUM_CLASSES, index_to_color,
)
from model import build_model
from metrics import SegmentationMetrics


def parse_args():
    p = argparse.ArgumentParser(description="Smart City Segmentation – Test")
    p.add_argument("--checkpoint",   default="runs/checkpoints/best_model.pth")
    p.add_argument("--dataset_root", default="dataset")
    p.add_argument("--mask_format",  default="index",
                   choices=["index", "deepglobe", "binary_buildings", "binary_roads"])
    p.add_argument("--test_dir",     default="dataset/testImages",
                   help="Folder with unseen test images")
    p.add_argument("--out_dir",      default="runs/predictions")
    p.add_argument("--encoder",      default="resnet50")
    p.add_argument("--batch_size",   type=int, default=4)
    p.add_argument("--num_workers",  type=int, default=4)
    p.add_argument("--save_vis",     action="store_true",
                   help="Save colour overlay visualisations")
    return p.parse_args()


@torch.no_grad()
def run_inference(model, loader, out_dir, device, save_vis=False):
    """Inference on unlabelled images; saves raw index masks + overlays."""
    model.eval()
    vis_dir = Path(out_dir) / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    for images, names in tqdm(loader, desc="Inference"):
        images = images.to(device)
        logits = model(images)
        preds  = logits.argmax(dim=1).cpu().numpy()  # B×H×W

        for pred, name in zip(preds, names):
            # Save raw index mask
            mask_img = Image.fromarray(pred.astype(np.uint8))
            mask_img.save(Path(out_dir) / name)

            if save_vis:
                colour = index_to_color(pred)
                vis    = Image.fromarray(colour)
                vis.save(vis_dir / name)

    print(f"[Test] Saved {len(loader.dataset)} predictions → {out_dir}")


@torch.no_grad()
def evaluate_val(model, loader, device):
    """Evaluate on validation set; print and return metrics."""
    model.eval()
    tracker = SegmentationMetrics(num_classes=NUM_CLASSES)

    for images, masks in tqdm(loader, desc="Validation"):
        images = images.to(device)
        masks  = masks.to(device)
        logits = model(images)
        tracker.update(logits, masks)

    return tracker.print_report()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Test] Device: {device}")

    # ── Load model ──────────────────────────────────────────────
    model = build_model(num_classes=NUM_CLASSES, encoder=args.encoder,
                        pretrained=False).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    trained_epoch = ckpt.get("epoch", "?")
    best_miou     = ckpt.get("best_miou", "?")
    print(f"[Test] Loaded checkpoint (epoch={trained_epoch}, best_mIoU={best_miou})")

    # ── Validation set evaluation ────────────────────────────────
    try:
        val_ds = SmartCityDataset(args.dataset_root, split="val",
                                  transform=get_val_transforms(),
                                  mask_format=args.mask_format)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                                shuffle=False, num_workers=args.num_workers)
        print("\n── Validation Metrics ──")
        evaluate_val(model, val_loader, device)
    except Exception as e:
        print(f"[Warning] Could not evaluate val set: {e}")

    # ── Inference on test images ─────────────────────────────────
    if os.path.isdir(args.test_dir):
        test_ds = InferenceDataset(args.test_dir,
                                   transform=get_inference_transforms())
        test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                                 shuffle=False, num_workers=args.num_workers)
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        run_inference(model, test_loader, args.out_dir, device, save_vis=args.save_vis)
    else:
        print(f"[Info] Test dir not found ({args.test_dir}), skipping inference.")


if __name__ == "__main__":
    main()
