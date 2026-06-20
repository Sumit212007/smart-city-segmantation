"""
app.py — Smart City Segmentation Flask Backend
Place this file in the root of your smart-city-segmantation repo.
Run: python app.py
"""

import os
import sys
import uuid
import json
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory, render_template

# ── Add repo root to path so model/dataset imports work ──────────
BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

import torch
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

from model import SmartCitySegNet
from loveda_dataset import CLASS_NAMES, CLASS_COLORS, NUM_CLASSES

# ── Config ────────────────────────────────────────────────────────
CKPT_DIR     = BASE_DIR / "runs" / "checkpoints"
BEST_PATH    = CKPT_DIR / "best_model.pth"
LATEST_PATH  = CKPT_DIR / "latest.pth"
MODEL_PATH   = BEST_PATH if BEST_PATH.exists() else LATEST_PATH
UPLOAD_DIR   = BASE_DIR / "static" / "uploads"
RESULT_DIR   = BASE_DIR / "static" / "results"
IMAGE_SIZE   = (512, 512)
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

# ── Load model once at startup ────────────────────────────────────
print(f"[App] Loading model from {MODEL_PATH} on {DEVICE} ...")
model = None

def load_model():
    global model
    if not MODEL_PATH.exists():
        print(f"[App] WARNING: Model not found at {MODEL_PATH}.")
        print("[App] Upload best_model.pth to runs/checkpoints/ to enable real inference.")
        print("[App] Demo mode: returning synthetic results.")
        return None
    m = SmartCitySegNet(num_classes=NUM_CLASSES, encoder="resnet50", pretrained=False)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    # Handle the checkpoint formats this repo actually produces.
    # train.py saves: {"epoch", "model", "optimizer", "best_miou", "history", "args"}
    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            state = checkpoint["model"]
        elif "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state = checkpoint["state_dict"]
        else:
            state = checkpoint  # assume it's already a raw state_dict
    else:
        state = checkpoint

    missing, unexpected = m.load_state_dict(state, strict=False)
    if missing:
        print(f"[App] WARNING: {len(missing)} missing keys when loading checkpoint "
              f"(e.g. {missing[:3]}...)")
    if unexpected:
        print(f"[App] WARNING: {len(unexpected)} unexpected keys when loading checkpoint "
              f"(e.g. {unexpected[:3]}...)")
    if not missing and not unexpected:
        print("[App] Checkpoint loaded with an exact key match.")

    m.to(DEVICE)
    m.eval()
    epoch = checkpoint.get("epoch") if isinstance(checkpoint, dict) else None
    best_miou = checkpoint.get("best_miou") if isinstance(checkpoint, dict) else None
    extra = f" (epoch={epoch}, best_miou={best_miou:.4f})" if epoch is not None and best_miou is not None else ""
    print(f"[App] Model loaded successfully!{extra}")
    return m

model = load_model()

# ── Inference transform ───────────────────────────────────────────
infer_transform = A.Compose([
    A.Resize(*IMAGE_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

# ── Class colour map ──────────────────────────────────────────────
# CLASS_COLORS from loveda_dataset: list of (R,G,B) tuples
COLOR_MAP = np.zeros((NUM_CLASSES, 3), dtype=np.uint8)
for i, rgb in enumerate(CLASS_COLORS):
    COLOR_MAP[i] = rgb

# ── Inference helper ──────────────────────────────────────────────

def run_inference(img_path: Path):
    """
    Run segmentation on an image.
    Returns (mask_array, coverage_dict).
    """
    image = np.array(Image.open(img_path).convert("RGB"))
    orig_h, orig_w = image.shape[:2]

    if model is None:
        # Demo mode: return synthetic mask
        rng = np.random.default_rng(42)
        mask = rng.integers(0, NUM_CLASSES, size=(orig_h, orig_w), dtype=np.int64)
    else:
        out   = infer_transform(image=image)
        tensor = out["image"].unsqueeze(0).to(DEVICE)   # 1×3×512×512
        with torch.no_grad():
            logits = model(tensor)                       # 1×C×512×512
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()  # 512×512
        # Resize back to original
        mask = np.array(
            Image.fromarray(pred.astype(np.uint8)).resize(
                (orig_w, orig_h), Image.NEAREST
            )
        ).astype(np.int64)

    # Coverage %
    total = mask.size
    coverage = {}
    for i, name in enumerate(CLASS_NAMES):
        count = int((mask == i).sum())
        coverage[name] = round(count / total * 100, 2)

    return mask, coverage


def mask_to_color_image(mask: np.ndarray) -> Image.Image:
    """Convert H×W int mask → H×W×3 RGB PIL image."""
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(NUM_CLASSES):
        color[mask == i] = COLOR_MAP[i]
    return Image.fromarray(color)


def overlay_images(orig: Image.Image, mask_color: Image.Image, alpha=0.45) -> Image.Image:
    """Blend original satellite image with colour mask."""
    orig_rgb   = orig.convert("RGB").resize(mask_color.size)
    mask_rgb   = mask_color.convert("RGB")
    orig_arr   = np.array(orig_rgb).astype(np.float32)
    mask_arr   = np.array(mask_rgb).astype(np.float32)
    blend      = (orig_arr * (1 - alpha) + mask_arr * alpha).astype(np.uint8)
    return Image.fromarray(blend)


# ── Routes ────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        return jsonify({"error": "Unsupported file type"}), 400

    uid        = uuid.uuid4().hex[:8]
    img_name   = f"{uid}_input{ext}"
    mask_name  = f"{uid}_mask.png"
    over_name  = f"{uid}_overlay.png"

    img_path   = UPLOAD_DIR / img_name
    mask_path  = RESULT_DIR / mask_name
    over_path  = RESULT_DIR / over_name

    file.save(img_path)

    try:
        mask_arr, coverage = run_inference(img_path)
        orig_img            = Image.open(img_path).convert("RGB")
        mask_img            = mask_to_color_image(mask_arr)
        overlay_img         = overlay_images(orig_img, mask_img)

        mask_img.save(mask_path)
        overlay_img.save(over_path)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({
        "original" : f"/static/uploads/{img_name}",
        "mask"     : f"/static/results/{mask_name}",
        "overlay"  : f"/static/results/{over_name}",
        "coverage" : coverage,
        "classes"  : CLASS_NAMES,
        "colors"   : [list(map(int, c)) for c in CLASS_COLORS],
        "demo_mode": model is None,
    })


@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory("static", filename)


if __name__ == "__main__":
    print(f"[App] Device : {DEVICE}")
    print(f"[App] Classes: {CLASS_NAMES}")
    print("[App] Starting server at http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)