"""
demo.py - Smart City Segmentation: Hackathon Demo Script
Generates synthetic satellite-like test images and runs the full pipeline
WITHOUT needing a trained model (uses random weights for visual demo).
Perfect for showcasing the system architecture at a hackathon.

Usage:
    python demo.py                        # full demo, saves to demo_output/
    python demo.py --checkpoint runs/checkpoints/best_model.pth  # use real weights
"""

import os
import argparse
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import time

import torch
import torch.nn.functional as F

from dataset import NUM_CLASSES, CLASS_NAMES, CLASS_COLORS, index_to_color
from model import build_model


# ─────────────────────────────────────────────────────────────────
# SYNTHETIC SATELLITE IMAGE GENERATOR
# Creates plausible-looking multi-class satellite patches for demo.
# ─────────────────────────────────────────────────────────────────

def make_synthetic_satellite(seed=42, size=512):
    """
    Generate a synthetic satellite-like RGB image and its ground truth mask.
    Classes: Background, Buildings, Roads, Vegetation, Water, Barren Land
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    msk = np.zeros((size, size), dtype=np.uint8)

    # ── Background (barren / sandy ground) ──
    img[:] = [180, 160, 120]
    msk[:] = 5  # barren

    # ── Vegetation patches ──
    for _ in range(6):
        cx, cy = rng.integers(60, size - 60, 2)
        r = rng.integers(40, 100)
        yy, xx = np.ogrid[:size, :size]
        circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
        # Add texture
        noise = rng.integers(-20, 20, (size, size))
        img[circle, 0] = np.clip(40  + noise[circle], 20, 80)
        img[circle, 1] = np.clip(120 + noise[circle], 80, 180)
        img[circle, 2] = np.clip(40  + noise[circle], 20, 80)
        msk[circle] = 3  # vegetation

    # ── Water body ──
    for _ in range(2):
        cx, cy = rng.integers(80, size - 80, 2)
        rx, ry = rng.integers(30, 90), rng.integers(20, 60)
        yy, xx = np.ogrid[:size, :size]
        ellipse = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1
        img[ellipse] = [20, 80, 180]
        msk[ellipse] = 4  # water

    # ── Building blocks ──
    for _ in range(25):
        x1, y1 = rng.integers(10, size - 50, 2)
        bw, bh = rng.integers(15, 45), rng.integers(15, 40)
        x2, y2 = min(x1 + bw, size - 1), min(y1 + bh, size - 1)
        shade = int(rng.integers(150, 220))
        img[y1:y2, x1:x2] = [shade, shade - 20, shade - 30]
        msk[y1:y2, x1:x2] = 1  # buildings

    # ── Roads (horizontal + vertical) ──
    for _ in range(4):
        # Horizontal
        ry = rng.integers(30, size - 30)
        rw = rng.integers(6, 14)
        img[ry:ry + rw, :] = [100, 100, 100]
        msk[ry:ry + rw, :] = 2  # road
        # Vertical
        rx = rng.integers(30, size - 30)
        img[:, rx:rx + rw] = [100, 100, 100]
        msk[:, rx:rx + rw] = 2

    return img, msk


# ─────────────────────────────────────────────────────────────────
# DEMO RUNNER
# ─────────────────────────────────────────────────────────────────

def run_demo(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("  🏙  Smart City Satellite Segmentation – DEMO")
    print("=" * 60)
    print(f"  Device  : {device}")
    print(f"  Output  : {out_dir}")
    print()

    # ── Build model ─────────────────────────────────────────────
    model = build_model(num_classes=NUM_CLASSES, encoder="resnet50",
                        pretrained=False).to(device)

    if args.checkpoint and os.path.isfile(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"  ✔ Loaded weights from {args.checkpoint}")
    else:
        print("  ℹ  No checkpoint – using random weights (architecture demo only)")

    model.eval()

    results = []

    for i in range(args.num_images):
        print(f"\n── Image {i+1}/{args.num_images} ──────────────────────────────")
        seed = args.seed + i

        # ── Synthetic image ─────────────────────────────────────
        img_np, gt_np = make_synthetic_satellite(seed=seed, size=512)
        img_pil = Image.fromarray(img_np)
        img_pil.save(out_dir / f"demo_{i+1:02d}_input.jpg")

        # ── Preprocess ──────────────────────────────────────────
        import albumentations as A
        from albumentations.pytorch import ToTensorV2

        tfm = A.Compose([
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
        tensor = tfm(image=img_np)["image"].unsqueeze(0).to(device)

        # ── Inference ───────────────────────────────────────────
        t0 = time.time()
        with torch.no_grad():
            logits = model(tensor)
            probs  = torch.softmax(logits, dim=1)
            pred   = logits.argmax(dim=1).squeeze(0).cpu().numpy()
        elapsed = (time.time() - t0) * 1000

        print(f"  Inference time : {elapsed:.1f} ms")

        # ── Class coverage ──────────────────────────────────────
        total = pred.size
        print("  Class coverage:")
        coverage = {}
        for ci, cname in enumerate(CLASS_NAMES):
            pct = np.sum(pred == ci) / total * 100
            coverage[cname] = pct
            bar = "█" * int(pct / 3)
            print(f"    {cname:<18} {pct:5.1f}%  {bar}")

        # ── Visualize ───────────────────────────────────────────
        colour_pred = index_to_color(pred)
        colour_gt   = index_to_color(gt_np)

        import cv2
        overlay = cv2.addWeighted(
            img_np.astype(np.float32), 0.55,
            colour_pred.astype(np.float32), 0.45,
            0,
        ).astype(np.uint8)

        panel = _build_demo_panel(img_np, colour_gt, colour_pred, overlay,
                                  coverage, i + 1, elapsed)
        panel_path = out_dir / f"demo_{i+1:02d}_result.png"
        Image.fromarray(panel).save(panel_path)
        print(f"  ✔ Saved → {panel_path}")
        results.append(str(panel_path))

    # ── Summary card ────────────────────────────────────────────
    _save_summary_card(results, out_dir)
    print(f"\n{'='*60}")
    print(f"  Demo complete! {args.num_images} images processed.")
    print(f"  Outputs saved to: {out_dir}/")
    print(f"{'='*60}\n")


def _build_demo_panel(orig, gt, pred_colour, overlay, coverage, idx, ms):
    """Build a 2-row demo panel with header."""
    H, W = 512, 512
    pad  = 4
    header_h = 50
    legend_h = 50

    # Row 1: original | GT | predicted | overlay
    def titled(img, title):
        bar = np.ones((28, W, 3), dtype=np.uint8) * 25
        pil = Image.fromarray(bar)
        draw = ImageDraw.Draw(pil)
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        except Exception:
            font = ImageFont.load_default()
        draw.text((6, 6), title, fill=(220, 220, 220), font=font)
        return np.concatenate([np.array(pil), img], axis=0)

    row1 = np.concatenate([
        titled(orig,         "Satellite Input"),
        titled(gt,           "Ground Truth"),
        titled(pred_colour,  "AI Prediction"),
        titled(overlay,      "Overlay"),
    ], axis=1)

    # Header bar
    total_w = row1.shape[1]
    header  = np.ones((header_h, total_w, 3), dtype=np.uint8) * 15
    pil_h   = Image.fromarray(header)
    draw_h  = ImageDraw.Draw(pil_h)
    try:
        font_big = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        font_sm  = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font_big = font_sm = ImageFont.load_default()

    draw_h.text((12, 8),  f"🏙  Smart City AI Segmentation  |  Image #{idx}",
                fill=(100, 200, 255), font=font_big)
    draw_h.text((12, 32), f"Inference: {ms:.1f} ms  |  Classes: {NUM_CLASSES}  |  "
                f"Model: DeepLabV3+ (ResNet-50, Dual-Branch)",
                fill=(160, 160, 160), font=font_sm)

    # Legend
    legend  = np.ones((legend_h, total_w, 3), dtype=np.uint8) * 20
    pil_l   = Image.fromarray(legend)
    draw_l  = ImageDraw.Draw(pil_l)
    cell_w  = total_w // NUM_CLASSES
    for i, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        x = i * cell_w
        draw_l.rectangle([x + 8, 12, x + 30, 34], fill=color)
        pct = coverage.get(name, 0)
        try:
            font_l = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        except Exception:
            font_l = ImageFont.load_default()
        draw_l.text((x + 36, 14), f"{name}  {pct:.1f}%",
                    fill=(200, 200, 200), font=font_l)

    panel = np.concatenate([
        np.array(pil_h), row1, np.array(pil_l)
    ], axis=0)
    return panel


def _save_summary_card(result_paths, out_dir):
    """Tile all result panels into one summary image."""
    if not result_paths:
        return
    panels = [np.array(Image.open(p)) for p in result_paths]
    # Stack vertically
    summary = np.concatenate(panels, axis=0)
    path = out_dir / "DEMO_SUMMARY.png"
    Image.fromarray(summary).save(path)
    print(f"\n  ✔ Summary card saved → {path}")


def parse_args():
    p = argparse.ArgumentParser(description="Smart City Segmentation – Demo")
    p.add_argument("--checkpoint",  default="",
                   help="Path to trained checkpoint (optional)")
    p.add_argument("--num_images",  type=int, default=3)
    p.add_argument("--seed",        type=int, default=7)
    p.add_argument("--out_dir",     default="demo_output")
    return p.parse_args()


if __name__ == "__main__":
    run_demo(parse_args())
