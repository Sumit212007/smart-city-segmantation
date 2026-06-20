"""
inference.py - Smart City Satellite Segmentation: Single-Image Inference Pipeline
Accepts a satellite image path, runs the model, and produces:
  1. Raw segmentation mask (class indices)
  2. Colour-coded overlay on the original image
  3. Side-by-side comparison panel (hackathon demo ready)

Usage:
    python inference.py --image path/to/satellite.jpg
    python inference.py --image path/to/image.jpg --checkpoint runs/checkpoints/best_model.pth
"""

import os
import argparse
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

import torch
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

from dataset import NUM_CLASSES, CLASS_NAMES, CLASS_COLORS, index_to_color
from model import build_model


# ─────────────────────────────────────────────────────────────────
# INFERENCE ENGINE
# ─────────────────────────────────────────────────────────────────

class SmartCityInference:
    """
    End-to-end inference engine for satellite image segmentation.

    Example:
        engine = SmartCityInference("runs/checkpoints/best_model.pth")
        result = engine.predict("city.jpg")
        engine.save_visualization(result, "output/")
    """

    def __init__(self, checkpoint_path, encoder="resnet50", device=None):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = build_model(
            num_classes=NUM_CLASSES, encoder=encoder, pretrained=False
        ).to(self.device)

        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

        self.transform = A.Compose([
            A.Resize(512, 512),
            A.Normalize(mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

        print(f"[Inference] Model loaded from {checkpoint_path}")
        print(f"[Inference] Device: {self.device}")

    @torch.no_grad()
    def predict(self, image_path: str) -> dict:
        """
        Run full inference on a single satellite image.

        Returns:
            dict with keys:
                original    : np.ndarray (H×W×3 RGB)
                mask_index  : np.ndarray (H×W)  class indices 0-5
                mask_colour : np.ndarray (H×W×3) RGB colour mask
                overlay     : np.ndarray (H×W×3) blended original + mask
                class_coverage : dict {class_name: percentage}
        """
        # ── Load image ───────────────────────────────────────────
        original_pil = Image.open(image_path).convert("RGB")
        original_np  = np.array(original_pil)
        orig_h, orig_w = original_np.shape[:2]

        # ── Preprocess ──────────────────────────────────────────
        transformed = self.transform(image=original_np)
        tensor      = transformed["image"].unsqueeze(0).to(self.device)

        # ── Model forward pass ───────────────────────────────────
        logits = self.model(tensor)                     # 1×C×512×512
        probs  = torch.softmax(logits, dim=1)
        pred   = logits.argmax(dim=1).squeeze(0)       # 512×512
        pred_np = pred.cpu().numpy().astype(np.uint8)

        # ── Resize prediction back to original resolution ────────
        pred_resized = cv2.resize(
            pred_np, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
        )

        # ── Colour mask ─────────────────────────────────────────
        colour_mask = index_to_color(pred_resized)      # H×W×3

        # ── Overlay: blend original + colour mask ───────────────
        overlay = cv2.addWeighted(
            original_np.astype(np.float32), 0.55,
            colour_mask.astype(np.float32), 0.45,
            0,
        ).astype(np.uint8)

        # ── Class coverage statistics ────────────────────────────
        total_pixels = pred_resized.size
        coverage = {}
        for i, name in enumerate(CLASS_NAMES):
            cnt = np.sum(pred_resized == i)
            coverage[name] = round(cnt / total_pixels * 100, 2)

        return {
            "original":       original_np,
            "mask_index":     pred_resized,
            "mask_colour":    colour_mask,
            "overlay":        overlay,
            "class_coverage": coverage,
            "image_path":     image_path,
        }

    def save_visualization(self, result: dict, out_dir: str,
                           include_legend=True, include_stats=True) -> str:
        """
        Save a hackathon-ready 4-panel visualization:
          [Original] [Segmentation Mask] [Overlay] [Coverage Chart]

        Returns path to saved image.
        """
        Path(out_dir).mkdir(parents=True, exist_ok=True)

        orig   = result["original"]
        mask   = result["mask_colour"]
        overlay = result["overlay"]
        cov    = result["class_coverage"]

        # ── Build 4-panel layout ────────────────────────────────
        H, W = orig.shape[:2]
        pad  = 10
        txt_h = 30

        # Panel 1: Original
        panel1 = _add_label(orig,   "Satellite Image")
        # Panel 2: Mask
        panel2 = _add_label(mask,   "Segmentation Mask")
        # Panel 3: Overlay
        panel3 = _add_label(overlay, "Overlay")
        # Panel 4: Coverage stats bar chart
        panel4 = _make_stats_panel(cov, W, H)

        row = np.concatenate([panel1, panel2, panel3, panel4], axis=1)

        # ── Legend strip ─────────────────────────────────────────
        if include_legend:
            legend = _make_legend(total_width=row.shape[1])
            row    = np.concatenate([row, legend], axis=0)

        # ── Save ─────────────────────────────────────────────────
        stem     = Path(result["image_path"]).stem
        out_path = os.path.join(out_dir, f"{stem}_result.png")
        Image.fromarray(row).save(out_path)
        print(f"[Inference] Visualization saved → {out_path}")
        return out_path

    def save_all(self, result: dict, out_dir: str):
        """Save individual files (mask PNG, colour PNG, overlay PNG, stats JSON)."""
        import json
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        stem = Path(result["image_path"]).stem

        Image.fromarray(result["mask_index"]).save(
            os.path.join(out_dir, f"{stem}_mask_index.png"))
        Image.fromarray(result["mask_colour"]).save(
            os.path.join(out_dir, f"{stem}_mask_colour.png"))
        Image.fromarray(result["overlay"]).save(
            os.path.join(out_dir, f"{stem}_overlay.png"))
        with open(os.path.join(out_dir, f"{stem}_coverage.json"), "w") as f:
            json.dump(result["class_coverage"], f, indent=2)

        print(f"[Inference] Individual outputs saved to {out_dir}/")


# ─────────────────────────────────────────────────────────────────
# VISUALIZATION HELPERS
# ─────────────────────────────────────────────────────────────────

def _add_label(img_np: np.ndarray, label: str) -> np.ndarray:
    """Add white title bar above image panel."""
    h, w = img_np.shape[:2]
    bar  = np.ones((30, w, 3), dtype=np.uint8) * 30  # dark header
    pil  = Image.fromarray(bar)
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
    draw.text((8, 7), label, fill=(255, 255, 255), font=font)
    bar = np.array(pil)
    return np.concatenate([bar, img_np], axis=0)


def _make_stats_panel(coverage: dict, width: int, height: int) -> np.ndarray:
    """Render a bar chart of class coverage percentages."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import io

        fig, ax = plt.subplots(figsize=(width / 96, height / 96), dpi=96)
        fig.patch.set_facecolor("#1e1e1e")
        ax.set_facecolor("#1e1e1e")

        names  = list(coverage.keys())
        values = list(coverage.values())
        colors = [tuple(c / 255 for c in CLASS_COLORS[i])
                  for i in range(len(names))]

        bars = ax.barh(names, values, color=colors, edgecolor="none")
        ax.set_xlabel("Coverage (%)", color="white", fontsize=9)
        ax.set_title("Class Coverage", color="white", fontsize=11, fontweight="bold")
        ax.tick_params(colors="white", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")
        ax.set_xlim(0, max(values) * 1.2 + 0.1)
        for bar, v in zip(bars, values):
            ax.text(v + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{v:.1f}%", va="center", color="white", fontsize=8)

        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        panel = np.array(Image.open(buf).convert("RGB").resize((width, height)))
        return _add_label(panel, "Coverage Stats")

    except Exception:
        # Fallback: plain black panel
        panel = np.zeros((height, width, 3), dtype=np.uint8)
        return _add_label(panel, "Coverage Stats")


def _make_legend(total_width: int) -> np.ndarray:
    """Horizontal legend strip for all classes."""
    h     = 40
    strip = np.ones((h, total_width, 3), dtype=np.uint8) * 20
    pil   = Image.fromarray(strip)
    draw  = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    cell_w = total_width // len(CLASS_NAMES)
    for i, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        x = i * cell_w
        draw.rectangle([x + 6, 10, x + 26, 30], fill=color)
        draw.text((x + 32, 12), name, fill=(220, 220, 220), font=font)

    return np.array(pil)


# ─────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Smart City Segmentation – Inference")
    p.add_argument("--image",      required=True, help="Path to input satellite image")
    p.add_argument("--checkpoint", default="runs/checkpoints/best_model.pth")
    p.add_argument("--encoder",    default="resnet50")
    p.add_argument("--out_dir",    default="runs/predictions")
    p.add_argument("--no_vis",     action="store_true",
                   help="Skip generating the visualization panel")
    return p.parse_args()


def main():
    args   = parse_args()
    engine = SmartCityInference(args.checkpoint, encoder=args.encoder)
    result = engine.predict(args.image)

    print("\n── Class Coverage ──────────────────────────────")
    for cls, pct in result["class_coverage"].items():
        bar = "█" * int(pct / 2)
        print(f"  {cls:<18} {pct:5.1f}%  {bar}")
    print("────────────────────────────────────────────────\n")

    engine.save_all(result, args.out_dir)

    if not args.no_vis:
        engine.save_visualization(result, args.out_dir)


if __name__ == "__main__":
    main()
