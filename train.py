"""
train.py - Smart City Satellite Segmentation Training Pipeline
Features:
  • Cosine LR schedule with linear warmup
  • Mixed-precision training (AMP)
  • Early stopping + best model checkpointing
  • Per-class IoU tracking via TensorBoard
  • Supports DeepGlobe / SpaceNet / Massachusetts / SmartCity / LoveDA
  """

import os
import json
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
try:
    from torch.amp import GradScaler, autocast   # PyTorch >= 2.0
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from dataset import (
    SmartCityDataset, DeepGlobeDataset, SpaceNetDataset, MassRoadsDataset,
    get_train_transforms, get_val_transforms,
)
from loveda_dataset import LoveDADataset, NUM_CLASSES
from model import build_model, CombinedLoss
from metrics import SegmentationMetrics


# ─────────────────────────────────────────────────────────────────
# ARGUMENT PARSER
# ─────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Smart City Segmentation – Training")

    # Dataset
    p.add_argument("--dataset_root", default="dataset")
    p.add_argument("--dataset_type", default="smartcity",
                   # Fix [Bug 10]: 'loveda' added to choices
                   choices=["smartcity", "deepglobe", "spacenet",
                            "massachusetts", "loveda"],
                   help="Which dataset format to use")
    p.add_argument("--mask_format", default="index",
                   choices=["index", "deepglobe", "binary_buildings", "binary_roads"])
    p.add_argument("--val_split", type=float, default=0.15)

    # Model
    p.add_argument("--encoder", default="resnet50")
    p.add_argument("--no_pretrain", action="store_true")

    # Training hyper-parameters
    p.add_argument("--epochs",        type=int,   default=60)
    p.add_argument("--batch_size",    type=int,   default=4)
    p.add_argument("--lr",            type=float, default=1e-4)
    p.add_argument("--weight_decay",  type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=int,   default=5)
    p.add_argument("--num_workers",   type=int,   default=4)
    p.add_argument("--amp",           action="store_true", default=True)

    # Loss
    p.add_argument("--ce_weight",    type=float, default=0.4)
    p.add_argument("--dice_weight",  type=float, default=0.4)
    p.add_argument("--focal_weight", type=float, default=0.2)

    # Early stopping
    p.add_argument("--patience", type=int, default=15)

    # Checkpointing
    p.add_argument("--resume",  default="")
    p.add_argument("--run_dir", default="runs")

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────
# LR SCHEDULER: linear warmup + cosine annealing
# ─────────────────────────────────────────────────────────────────

def get_scheduler(optimizer, warmup_epochs, total_epochs):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        import math
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────────
# REPRODUCIBLE TWO-INSTANCE SPLIT
# Fix [Bug 5 / Bug 9]:
#   random_split() returns Subsets that share the SAME underlying
#   dataset object.  Setting train_ds.dataset.transform then
#   val_ds.dataset.transform overwrites the first assignment because
#   both .dataset attributes point to the same object.
#   Solution: instantiate two independent dataset objects (one with
#   train transforms, one with val transforms) and slice them with
#   identical index lists derived from the same random seed.
# ─────────────────────────────────────────────────────────────────

def _reproducible_split(train_full_ds, val_full_ds, val_fraction=0.15, seed=42):
    """
    Split two same-sized datasets (train-augmented and val-augmented)
    into (train_subset, val_subset) using identical random indices.

    Args:
        train_full_ds : dataset instance with get_train_transforms()
        val_full_ds   : dataset instance with get_val_transforms()
                        (must cover the same files in the same order)
        val_fraction  : fraction of samples to hold out for validation
        seed          : random seed for reproducibility
    """
    n       = len(train_full_ds)
    n_val   = max(1, int(n * val_fraction))
    n_train = n - n_val

    indices     = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    train_idx   = indices[:n_train]
    val_idx     = indices[n_train:]

    return Subset(train_full_ds, train_idx), Subset(val_full_ds, val_idx)


# ─────────────────────────────────────────────────────────────────
# DATASET LOADING
# ─────────────────────────────────────────────────────────────────

def load_datasets(args):
    """Return (train_dataset, val_dataset) based on args."""
    root = args.dataset_root

    # ── SmartCity ────────────────────────────────────────────────
    if args.dataset_type == "smartcity":
        try:
            # Pre-split train/val folders exist — easy path
            train_ds = SmartCityDataset(root, split="train",
                                        transform=get_train_transforms(),
                                        mask_format=args.mask_format)
            val_ds   = SmartCityDataset(root, split="val",
                                        transform=get_val_transforms(),
                                        mask_format=args.mask_format)
        except FileNotFoundError:
            # Fix [Bug 9 Block A]: two-instance split
            print("[Warning] val/ folder not found – auto-splitting from train/")
            train_full = SmartCityDataset(root, split="train",
                                          transform=get_train_transforms(),
                                          mask_format=args.mask_format)
            val_full   = SmartCityDataset(root, split="train",
                                          transform=get_val_transforms(),
                                          mask_format=args.mask_format)
            train_ds, val_ds = _reproducible_split(
                train_full, val_full, val_fraction=args.val_split
            )

    # ── DeepGlobe ────────────────────────────────────────────────
    elif args.dataset_type == "deepglobe":
        # Fix [Bug 9 Block B]: two-instance split
        train_full = DeepGlobeDataset(root, transform=get_train_transforms())
        val_full   = DeepGlobeDataset(root, transform=get_val_transforms())
        train_ds, val_ds = _reproducible_split(
            train_full, val_full, val_fraction=args.val_split
        )

    # ── SpaceNet ─────────────────────────────────────────────────
    elif args.dataset_type == "spacenet":
        # Fix [Bug 9 Block C]: two-instance split
        img_dir  = os.path.join(root, "images")
        mask_dir = os.path.join(root, "masks")
        train_full = SpaceNetDataset(img_dir, mask_dir,
                                     transform=get_train_transforms())
        val_full   = SpaceNetDataset(img_dir, mask_dir,
                                     transform=get_val_transforms())
        train_ds, val_ds = _reproducible_split(
            train_full, val_full, val_fraction=args.val_split
        )

    # ── Massachusetts Roads ──────────────────────────────────────
    elif args.dataset_type == "massachusetts":
        train_ds = MassRoadsDataset(
            img_dir  = os.path.join(root, "train", "images"),
            mask_dir = os.path.join(root, "train", "labels"),
            transform = get_train_transforms(),
        )
        val_ds = MassRoadsDataset(
            img_dir  = os.path.join(root, "val", "images"),
            mask_dir = os.path.join(root, "val", "labels"),
            transform = get_val_transforms(),
        )

    # ── LoveDA ──────────────────────────────────────────────────
    # Fix [Bug 10]: new dataset type with pre-split Train/Val folders
    elif args.dataset_type == "loveda":
        train_ds = LoveDADataset(
            root      = os.path.join(root, "Train"),
            transform = get_train_transforms(),
        )
        val_ds = LoveDADataset(
            root      = os.path.join(root, "Val"),
            transform = get_val_transforms(),
        )

    else:
        raise ValueError(f"Unknown dataset_type: {args.dataset_type}")

    return train_ds, val_ds


# ─────────────────────────────────────────────────────────────────
# SINGLE EPOCH: TRAIN / VALIDATE
# ─────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss = 0.0
    n = 0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device,  non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device.type, enabled=scaler.is_enabled()):
            logits  = model(images)
            loss, _ = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        n          += images.size(0)

    return total_loss / n


@torch.no_grad()
def validate(model, loader, criterion, metrics_tracker, device):
    model.eval()
    metrics_tracker.reset()
    total_loss = 0.0
    n = 0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device,  non_blocking=True)

        logits     = model(images)
        loss, _    = criterion(logits, masks)
        metrics_tracker.update(logits, masks)

        total_loss += loss.item() * images.size(0)
        n          += images.size(0)

    return total_loss / n


# ─────────────────────────────────────────────────────────────────
# MAIN TRAINING LOOP
# ─────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Smart City Satellite Segmentation – Training")
    print(f"  Device  : {device}")
    print(f"  Dataset : {args.dataset_type}")
    print(f"  Encoder : {args.encoder}")
    print(f"  Epochs  : {args.epochs}  |  Batch: {args.batch_size}  |  LR: {args.lr}")
    print(f"{'='*60}\n")

    # ── Paths ──────────────────────────────────────────────────
    run_dir  = Path(args.run_dir)
    ckpt_dir = run_dir / "checkpoints"
    log_dir  = run_dir / "tb_logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # ── Data ───────────────────────────────────────────────────
    train_ds, val_ds = load_datasets(args)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
        drop_last=True,   # prevents batch-size-1 (supports Bug 1 fix in model.py)
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # ── Model ──────────────────────────────────────────────────
    model = build_model(
        num_classes = NUM_CLASSES,
        encoder     = args.encoder,
        pretrained  = not args.no_pretrain,
    ).to(device)

    # ── Optimiser ──────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = get_scheduler(optimizer, args.warmup_epochs, args.epochs)

    # Fix [Bug 11]: removed positional device string from GradScaler —
    # crashes on PyTorch >= 2.3.  Only pass enabled= kwarg.
    amp_enabled = args.amp and device.type == "cuda"
    scaler      = GradScaler(enabled=amp_enabled)

    # ── Loss ───────────────────────────────────────────────────
    criterion = CombinedLoss(
        num_classes  = NUM_CLASSES,
        ce_weight    = args.ce_weight,
        dice_weight  = args.dice_weight,
        focal_weight = args.focal_weight,
    ).to(device)   # moves class_weights inside CE to correct device

    # ── Resume ─────────────────────────────────────────────────
    start_epoch  = 0
    best_miou    = 0.0
    history      = []
    patience_cnt = 0

    if args.resume and os.path.isfile(args.resume):
        ckpt        = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_miou   = ckpt.get("best_miou", 0.0)
        history     = ckpt.get("history", [])
        print(f"[Resume] Loaded from epoch {start_epoch-1}, best mIoU={best_miou:.4f}")

    # ── TensorBoard ────────────────────────────────────────────
    writer  = SummaryWriter(log_dir=str(log_dir))
    tracker = SegmentationMetrics(num_classes=NUM_CLASSES)

    # ─────────────────────────────────────────────────────────
    # EPOCH LOOP
    # ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer,
                                     criterion, scaler, device)
        val_loss   = validate(model, val_loader, criterion, tracker, device)
        result     = tracker.compute()
        miou       = result["mIoU"]
        mdice      = result["mDice"]

        scheduler.step()
        lr_now  = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        print(f"Epoch [{epoch+1:3d}/{args.epochs}]  LR={lr_now:.2e}  "
              f"Train={train_loss:.4f}  Val={val_loss:.4f}  "
              f"mIoU={miou:.4f}  mDice={mdice:.4f}  [{elapsed:.0f}s]")

        for cls_name, m in result["per_class"].items():
            writer.add_scalar(f"IoU/{cls_name}", m["iou"], epoch)
        writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalar("Metrics/mIoU",  miou,  epoch)
        writer.add_scalar("Metrics/mDice", mdice, epoch)
        writer.add_scalar("LR", lr_now, epoch)

        entry = {"epoch": epoch, "train_loss": train_loss,
                 "val_loss": val_loss, "miou": miou, "mdice": mdice}
        history.append(entry)

        # ── Latest checkpoint ──────────────────────────────
        torch.save({
            "epoch": epoch, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_miou": best_miou, "history": history,
            "args": vars(args),
        }, ckpt_dir / "latest.pth")

        # ── Best checkpoint ────────────────────────────────
        if miou > best_miou:
            best_miou    = miou
            patience_cnt = 0
            torch.save({
                "epoch": epoch, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_miou": best_miou, "history": history,
                "args": vars(args),
            }, ckpt_dir / "best_model.pth")
            print(f"  ✔ Best model saved  (mIoU={best_miou:.4f})")
            tracker.print_report(epoch=epoch + 1)
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                print(f"\n[Early Stop] No improvement for {args.patience} epochs.")
                break

    # ── Save history ───────────────────────────────────────────
    hist_path = run_dir / "training_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n[Done] History → {hist_path}")
    print(f"[Done] Best mIoU: {best_miou:.4f}")
    writer.close()

    # ── Training curves ────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs_x = [e["epoch"] for e in history]
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(epochs_x, [e["train_loss"] for e in history], label="Train")
        plt.plot(epochs_x, [e["val_loss"]   for e in history], label="Val")
        plt.title("Loss"); plt.xlabel("Epoch"); plt.legend(); plt.grid(True)
        plt.subplot(1, 2, 2)
        plt.plot(epochs_x, [e["miou"] for e in history], label="mIoU", color="green")
        plt.title("mIoU"); plt.xlabel("Epoch"); plt.legend(); plt.grid(True)
        plt.tight_layout()
        curve_path = run_dir / "training_curves.png"
        plt.savefig(curve_path, dpi=150)
        print(f"[Done] Curves → {curve_path}")
    except Exception as e:
        print(f"[Warning] Could not generate curves: {e}")


if __name__ == "__main__":
    main()