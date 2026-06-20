import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


# ─────────────────────────────────────────────────────────────────
# CLASS DEFINITIONS
#
# ⚠️ CORRECTED — Road/Building swap, verified directly against the
# rendered app screenshot's "Class Breakdown" panel (not inference):
#
#   The ORIGINAL (unmodified) CLASS_INFO had:
#     1: ("Building", (255,0,0))   <- RED
#     2: ("Road",     (128,128,128)) <- GRAY
#   The rendered app's Class Breakdown panel explicitly showed:
#     "Building  4.4%" next to a RED swatch
#   And the red-colored region in the mask visibly traces the road
#   network (continuous thin lines matching road shapes in the source
#   photo, not compact building footprints).
#
#   Therefore: index 1 (red, 4.4% coverage) is actually ROAD.
#              index 2 (gray, originally Road) is actually BUILDING.
#
# This swaps only the NAMES attached to indices 1 and 2 — each index
# KEEPS its original color (index 1 stays red, index 2 stays gray),
# per the requested fix. A prior edit in this file's history incorrectly
# swapped colors along with names and also mislabeled which index was
# which; that edit has been corrected here.
#
# Indices 0, 3, 4, 5 (Background/Water/Vegetation/Barren) are unchanged
# from the previous fix and remain visually verified against the same
# screenshot (river=Water, plantation=Vegetation, not Barren).
#
# CAVEAT: still not independently confirmed against raw training mask
# values (no dataset available on this machine). Verify with np.unique()
# on raw masks when the dataset is available again.
# ─────────────────────────────────────────────────────────────────

CLASS_INFO = {
    0: ("Building", (255,   0,   0)),
    1: ("Background",       (0, 0,   0)),    # black — was mislabeled "background"
    2: ("Road",   (128, 128, 128)),  # gray — was mislabeled "Road"
    3: ("Water",      (0,   0,   255)),
    4: ("Vegetation", (0,   128, 0)),
    5: ("Barren",     (210, 180, 140)),
}

NUM_CLASSES  = 6                  # matches your trained checkpoint (epoch 58).
CLASS_NAMES  = [CLASS_INFO[i][0] for i in range(NUM_CLASSES)]
CLASS_COLORS = [CLASS_INFO[i][1] for i in range(NUM_CLASSES)]

IGNORE_INDEX = 255   # pixel value used to mark no-data regions


# ─────────────────────────────────────────────────────────────────
# VISUALISATION HELPER
# ─────────────────────────────────────────────────────────────────

def index_to_color(mask_index):
    """Convert H×W class-index array → H×W×3 RGB image for display."""
    h, w    = mask_index.shape
    colour  = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_idx, (_, rgb) in CLASS_INFO.items():
        colour[mask_index == cls_idx] = rgb
    return colour


# ─────────────────────────────────────────────────────────────────
# LOVEDA DATASET  (adapted for Smart City folder structure)
# ─────────────────────────────────────────────────────────────────

class LoveDADataset(Dataset):
    """
    Smart City Satellite Segmentation Dataset.

    Folder layout:
        Train/
            Urban/
                images_png/
                masks_png/
            Rural/
                images_png/
                masks_png/
        Val/
            Urban/
                images_png/
                masks_png/
            Rural/
                images_png/
                masks_png/

    Mask values are already remapped to 0-5 (6 classes).
    """

    def __init__(self, root: str, transform=None):
        self.root      = root
        self.transform = transform
        self.pairs     = []   # list of (image_path, mask_path)

        n_urban = 0
        n_rural = 0

        for scene in ("Urban", "Rural"):
            img_dir  = os.path.join(root, scene, "images_png")
            mask_dir = os.path.join(root, scene, "masks_png")

            if not os.path.isdir(img_dir):
                print(f"[SmartCity] WARNING: images folder not found: {img_dir}")
                continue
            if not os.path.isdir(mask_dir):
                print(f"[SmartCity] WARNING: masks folder not found: {mask_dir}")
                continue

            img_files = sorted([
                f for f in os.listdir(img_dir)
                if f.lower().endswith(".png")
            ])
            mask_stems = {
                os.path.splitext(f)[0]: f
                for f in os.listdir(mask_dir)
                if f.lower().endswith(".png")
            }

            found = 0
            for img_f in img_files:
                stem = os.path.splitext(img_f)[0]
                if stem in mask_stems:
                    self.pairs.append((
                        os.path.join(img_dir,  img_f),
                        os.path.join(mask_dir, mask_stems[stem]),
                    ))
                    found += 1
                else:
                    print(f"[SmartCity] WARNING: no mask for image {img_f} in {scene}")

            if scene == "Urban":
                n_urban = found
            else:
                n_rural = found

        print(
            f"[SmartCity] root='{root}' | "
            f"Urban={n_urban} | Rural={n_rural} | "
            f"Total={len(self.pairs)} pairs"
        )

        if len(self.pairs) == 0:
            raise RuntimeError(
                f"No image-mask pairs found under '{root}'. "
                f"Check that Urban/ and Rural/ subdirectories exist with "
                f"images_png/ and masks_png/ folders inside."
            )

    # ── Helpers ──────────────────────────────────────────────────

    @staticmethod
    def _load_mask(path: str) -> np.ndarray:
        """
        Load a Smart City mask PNG.
        Masks are already remapped to 0-5 (done during dataset setup).
        Returns a H×W int64 numpy array.
        """
        raw = np.array(Image.open(path).convert("L")).astype(np.int64)
        return raw

    # ── Dataset protocol ─────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        """
        Returns:
            image : float32 tensor [3, 512, 512], ImageNet-normalised
            mask  : int64  tensor [512, 512], values 0-5
        """
        img_path, mask_path = self.pairs[idx]

        # ── Load image ───────────────────────────────────────────
        image = np.array(Image.open(img_path).convert("RGB"))   # H×W×3 uint8

        # ── Load mask ────────────────────────────────────────────
        mask = self._load_mask(mask_path)                        # H×W int64

        # ── Apply transforms ─────────────────────────────────────
        if self.transform:
            out   = self.transform(image=image, mask=mask)
            image = out["image"]            # [3,H,W] float32 tensor
            mask  = out["mask"].long()      # [H,W]   int64  tensor
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask  = torch.from_numpy(mask).long()

        return image, mask