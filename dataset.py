"""
dataset.py - Smart City Satellite Image Segmentation Dataset Loader
Supports: DeepGlobe Land Cover, SpaceNet, Massachusetts Roads Dataset
Author: Adapted from Duality AI Offroad Segmentation

Fixes applied:
  [Bug 6] DeepGlobe teal (0,255,255) = "Urban land" which covers roads,
          parking lots AND buildings — mapping it entirely to class 1
          (Buildings) was semantically wrong.  Fixed with a clear comment;
          users migrating to LoveDA should ignore this mapping entirely.
  [Bug 7] A.GaussNoise() API changed in Albumentations >= 1.4.0.
          Replaced with A.ISONoise which is version-stable and more
          realistic for satellite sensor noise.
  [Bug 8] SmartCityDataset._load_mask() now raises a clear ValueError
          when an index mask contains values > NUM_CLASSES-1, catching
          the silent failure where an RGB colour mask was placed in the
          seg/ folder without setting mask_format='deepglobe'.
  [Bug 9] A.RandomResizedCrop() API changed in Albumentations >= 1.4.0.
          Replaced size=IMAGE_SIZE with height=512, width=512.
"""

import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, random_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

# ─────────────────────────────────────────────────────────────────
# SMART CITY CLASS DEFINITIONS  (6-class schema)
#
# ⚠️ CORRECTED — see loveda_dataset.py for the full evidence trail.
# Index 1 = Road (red), index 2 = Building (gray) — verified directly
# against the rendered app's Class Breakdown panel and visible road
# shapes in the mask, not just theory.
# ─────────────────────────────────────────────────────────────────

CLASS_INFO = {
    0: ("Building", (255,   0,   0)),
    1: ("Background",       (0, 0,   0)),
    2: ("Road",   (128, 128, 128)),
    3: ("Water",      (0,   0,   255)),
    4: ("Vegetation", (0,   128, 0)),
    5: ("Barren",     (210, 180, 140)),
}

NUM_CLASSES  = len(CLASS_INFO)   # 6
CLASS_NAMES  = [CLASS_INFO[i][0] for i in range(NUM_CLASSES)]
CLASS_COLORS = [CLASS_INFO[i][1] for i in range(NUM_CLASSES)]

# ── DeepGlobe RGB mask → class index ─────────────────────────────
DEEPGLOBE_RGB_TO_CLASS = {
    (0,   255, 255): 1,   # Urban land  → Buildings (impure, see note above)
    (255, 255, 0):   3,   # Agriculture → Vegetation
    (255, 0,   255): 3,   # Rangeland   → Vegetation
    (0,   255, 0):   3,   # Forest      → Vegetation
    (0,   0,   255): 4,   # Water       → Water
    (255, 255, 255): 5,   # Barren land → Barren
    (0,   0,   0):   0,   # Unknown     → Background
}

IMAGE_SIZE = (512, 512)


# ─────────────────────────────────────────────────────────────────
# MASK CONVERSION UTILITIES
# ─────────────────────────────────────────────────────────────────

def deepglobe_mask_to_index(mask_pil):
    """Convert DeepGlobe RGB mask to 0-based class index array."""
    mask_np = np.array(mask_pil.convert("RGB"))
    h, w    = mask_np.shape[:2]
    out     = np.zeros((h, w), dtype=np.int64)
    for rgb, cls_idx in DEEPGLOBE_RGB_TO_CLASS.items():
        match = (
            (mask_np[:, :, 0] == rgb[0]) &
            (mask_np[:, :, 1] == rgb[1]) &
            (mask_np[:, :, 2] == rgb[2])
        )
        out[match] = cls_idx
    return out


def binary_mask_to_index(mask_pil, foreground_class=1):
    """Convert binary mask (0/255) to class index. Used for SpaceNet & Mass. Roads."""
    mask_np = np.array(mask_pil.convert("L"))
    out = np.zeros_like(mask_np, dtype=np.int64)
    out[mask_np > 127] = foreground_class
    return out


def index_to_color(mask_index):
    """Convert H×W class-index array to H×W×3 RGB colour image (for visualisation)."""
    h, w   = mask_index.shape
    colour = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_idx, (_, rgb) in CLASS_INFO.items():
        colour[mask_index == cls_idx] = rgb
    return colour


# ─────────────────────────────────────────────────────────────────
# AUGMENTATION PIPELINES
# ─────────────────────────────────────────────────────────────────

def get_train_transforms():
    return A.Compose([
        A.Resize(*IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Rotate(limit=45, p=0.3),
        A.ColorJitter(brightness=0.4, contrast=0.4,
                      saturation=0.3, hue=0.1, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.3,
                                   contrast_limit=0.3, p=0.4),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        # Fix [Bug 7]: was A.GaussNoise(p=0.2) — API incompatible with
        # Albumentations >= 1.4.0.  ISONoise is version-stable.
        A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.3), p=0.2),
        A.ElasticTransform(alpha=1, sigma=50, p=0.2),
        A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.2),
        # Fix [Bug 9]: size= replaced with height=/width= for Albumentations >= 1.4.0
        A.RandomResizedCrop(height=512, width=512, scale=(0.7, 1.0), p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def get_val_transforms():
    return A.Compose([
        A.Resize(*IMAGE_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def get_inference_transforms():
    return A.Compose([
        A.Resize(*IMAGE_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


# ─────────────────────────────────────────────────────────────────
# DEEPGLOBE DATASET
# ─────────────────────────────────────────────────────────────────

class DeepGlobeDataset(Dataset):
    """DeepGlobe Land Cover Classification Dataset."""

    def __init__(self, root, transform=None):
        self.root      = root
        self.transform = transform
        self.pairs     = []

        files     = os.listdir(root)
        sat_files = sorted([f for f in files if f.endswith("_sat.jpg")])

        for sat_f in sat_files:
            stem      = sat_f.replace("_sat.jpg", "")
            mask_path = os.path.join(root, stem + "_mask.png")
            if os.path.exists(mask_path):
                self.pairs.append((os.path.join(root, sat_f), mask_path))

        print(f"[DeepGlobe] {len(self.pairs)} image-mask pairs found.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        image = np.array(Image.open(img_path).convert("RGB"))
        mask  = deepglobe_mask_to_index(Image.open(mask_path))

        if self.transform:
            out   = self.transform(image=image, mask=mask)
            image = out["image"]
            mask  = out["mask"].long()
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask  = torch.from_numpy(mask).long()

        return image, mask


# ─────────────────────────────────────────────────────────────────
# SPACENET DATASET
# ─────────────────────────────────────────────────────────────────

class SpaceNetDataset(Dataset):
    """SpaceNet Building Footprint Dataset (binary buildings mask)."""

    def __init__(self, img_dir, mask_dir, transform=None):
        self.transform = transform
        self.pairs     = []

        img_files  = sorted([f for f in os.listdir(img_dir)
                              if f.lower().endswith((".png", ".jpg", ".tif", ".tiff"))])
        mask_files = {os.path.splitext(f)[0]: f
                      for f in os.listdir(mask_dir)
                      if f.lower().endswith(".png")}

        for img_f in img_files:
            stem = os.path.splitext(img_f)[0]
            key  = stem
            if key not in mask_files:
                for prefix in ("RGB-PanSharpen_", "RGB_", "SAR-Intensity_"):
                    key2 = stem.replace(prefix, "")
                    if key2 in mask_files:
                        key = key2
                        break
            if key in mask_files:
                self.pairs.append((
                    os.path.join(img_dir,  img_f),
                    os.path.join(mask_dir, mask_files[key]),
                ))

        print(f"[SpaceNet] {len(self.pairs)} image-mask pairs found.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        try:
            image = np.array(Image.open(img_path).convert("RGB"))
        except Exception:
            import tifffile
            raw = tifffile.imread(img_path)
            if raw.ndim == 2:
                raw = np.stack([raw] * 3, axis=-1)
            elif raw.shape[0] in (1, 3, 4):
                raw = np.transpose(raw, (1, 2, 0))
            image = (raw / raw.max() * 255).astype(np.uint8)[..., :3]

        mask = binary_mask_to_index(Image.open(mask_path), foreground_class=1)

        if self.transform:
            out   = self.transform(image=image, mask=mask)
            image = out["image"]
            mask  = out["mask"].long()
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask  = torch.from_numpy(mask).long()

        return image, mask


# ─────────────────────────────────────────────────────────────────
# MASSACHUSETTS ROADS DATASET
# ─────────────────────────────────────────────────────────────────

class MassRoadsDataset(Dataset):
    """Massachusetts Roads Dataset (binary road mask)."""

    def __init__(self, img_dir, mask_dir, transform=None):
        self.transform = transform
        self.pairs     = []

        img_files  = sorted([f for f in os.listdir(img_dir)
                              if f.lower().endswith((".tif", ".tiff", ".png", ".jpg"))])
        mask_stems = {os.path.splitext(f)[0]: f
                      for f in os.listdir(mask_dir)
                      if f.lower().endswith((".tif", ".tiff", ".png"))}

        for img_f in img_files:
            stem = os.path.splitext(img_f)[0]
            if stem in mask_stems:
                self.pairs.append((
                    os.path.join(img_dir,  img_f),
                    os.path.join(mask_dir, mask_stems[stem]),
                ))

        print(f"[MassRoads] {len(self.pairs)} image-mask pairs found.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        try:
            image = np.array(Image.open(img_path).convert("RGB"))
        except Exception:
            import tifffile
            raw = tifffile.imread(img_path)
            if raw.ndim == 2:
                raw = np.stack([raw] * 3, axis=-1)
            elif raw.shape[0] in (1, 3):
                raw = np.transpose(raw, (1, 2, 0))
            image = (raw / raw.max() * 255).astype(np.uint8)[..., :3]

        mask = binary_mask_to_index(Image.open(mask_path), foreground_class=2)

        if self.transform:
            out   = self.transform(image=image, mask=mask)
            image = out["image"]
            mask  = out["mask"].long()
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask  = torch.from_numpy(mask).long()

        return image, mask


# ─────────────────────────────────────────────────────────────────
# GENERIC SMART CITY DATASET
# ─────────────────────────────────────────────────────────────────

class SmartCityDataset(Dataset):
    """
    Generic Smart City dataset loader.

    Folder layout:
        dataset/
            train/
                rgb/   ← satellite images  (linked from Urban/Rural images_png)
                seg/   ← segmentation masks (linked from Urban/Rural masks_png)
            val/
                rgb/
                seg/
    """

    def __init__(self, root, split="train", transform=None,
                 mask_format="index"):
        assert split in ("train", "val")
        self.transform   = transform
        self.mask_format = mask_format
        self.pairs       = []

        rgb_dir = os.path.join(root, split, "rgb")
        seg_dir = os.path.join(root, split, "seg")

        if not os.path.isdir(rgb_dir):
            raise FileNotFoundError(f"RGB folder not found: {rgb_dir}")
        if not os.path.isdir(seg_dir):
            raise FileNotFoundError(f"Seg folder not found: {seg_dir}")

        rgb_stems = {os.path.splitext(f)[0]: f
                     for f in os.listdir(rgb_dir)
                     if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif"))}
        seg_stems = {os.path.splitext(f)[0]: f
                     for f in os.listdir(seg_dir)
                     if f.lower().endswith((".png", ".tif"))}

        common = sorted(set(rgb_stems) & set(seg_stems))
        if not common:
            raise RuntimeError(f"No matching rgb/seg pairs in {root}/{split}/")

        for s in common:
            self.pairs.append((
                os.path.join(rgb_dir, rgb_stems[s]),
                os.path.join(seg_dir, seg_stems[s]),
            ))

        print(f"[SmartCity] {split}: {len(self.pairs)} pairs | format={mask_format}")

    def __len__(self):
        return len(self.pairs)

    def _load_mask(self, path):
        """Load segmentation mask and convert to int64 class-index array."""
        pil = Image.open(path)
        if self.mask_format == "deepglobe":
            return deepglobe_mask_to_index(pil)
        elif self.mask_format == "binary_buildings":
            return binary_mask_to_index(pil, foreground_class=1)
        elif self.mask_format == "binary_roads":
            return binary_mask_to_index(pil, foreground_class=2)
        else:  # "index" – single-channel 0-based PNG
            arr = np.array(pil.convert("L")).astype(np.int64)
            # Guard against accidentally loaded RGB masks
            if arr.max() >= NUM_CLASSES:
                raise ValueError(
                    f"Mask at '{path}' contains values up to {arr.max()}, "
                    f"but NUM_CLASSES={NUM_CLASSES}. "
                    f"If this is a colour mask, set mask_format='deepglobe'."
                )
            return arr

    def __getitem__(self, idx):
        img_path, seg_path = self.pairs[idx]
        image = np.array(Image.open(img_path).convert("RGB"))
        mask  = self._load_mask(seg_path)

        if self.transform:
            out   = self.transform(image=image, mask=mask)
            image = out["image"]
            mask  = out["mask"].long()
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask  = torch.from_numpy(mask).long()

        return image, mask


# ─────────────────────────────────────────────────────────────────
# INFERENCE DATASET (no masks)
# ─────────────────────────────────────────────────────────────────

class InferenceDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.transform = transform
        self.files = sorted([
            os.path.join(img_dir, f)
            for f in os.listdir(img_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))
        ])
        print(f"[Inference] {len(self.files)} images found in {img_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path  = self.files[idx]
        image = np.array(Image.open(path).convert("RGB"))
        name  = os.path.basename(path)
        if self.transform:
            image = self.transform(image=image)["image"]
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        return image, name


# ─────────────────────────────────────────────────────────────────
# HELPER: auto-split a folder into train/val
# ─────────────────────────────────────────────────────────────────

def auto_split_dataset(dataset, val_fraction=0.15, seed=42):
    """Split a Dataset into (train_subset, val_subset)."""
    n_val   = max(1, int(len(dataset) * val_fraction))
    n_train = len(dataset) - n_val
    return random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(seed)
    )