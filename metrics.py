"""
metrics.py - Evaluation Metrics for Smart City Satellite Segmentation
Provides per-class IoU, Dice score, Precision, Recall, F1
"""

import torch
import numpy as np
from dataset import CLASS_NAMES, NUM_CLASSES


class SegmentationMetrics:
    """
    Accumulates confusion-matrix stats over an epoch,
    then computes per-class and mean metrics.
    """

    def __init__(self, num_classes=NUM_CLASSES, ignore_index=255):
        self.num_classes   = num_classes
        self.ignore_index  = ignore_index
        self.reset()

    def reset(self):
        self.confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """
        Args:
            preds   : (B, C, H, W) logits  OR  (B, H, W) class indices
            targets : (B, H, W) ground truth class indices
        """
        if preds.dim() == 4:
            preds = preds.argmax(dim=1)  # B×H×W

        preds   = preds.cpu().numpy().flatten().astype(np.int64)
        targets = targets.cpu().numpy().flatten().astype(np.int64)

        # Mask out ignore_index
        valid = targets != self.ignore_index
        preds   = preds[valid]
        targets = targets[valid]

        # Clip to valid range (safety)
        preds   = np.clip(preds,   0, self.num_classes - 1)
        targets = np.clip(targets, 0, self.num_classes - 1)

        # Accumulate confusion matrix
        np.add.at(
            self.confusion,
            (targets, preds),
            1,
        )

    def compute(self):
        """Returns dict with per-class and mean metrics."""
        conf = self.confusion.astype(np.float64)
        tp   = np.diag(conf)
        fp   = conf.sum(axis=0) - tp
        fn   = conf.sum(axis=1) - tp

        iou       = tp / (tp + fp + fn + 1e-8)
        dice      = 2 * tp / (2 * tp + fp + fn + 1e-8)
        precision = tp / (tp + fp + 1e-8)
        recall    = tp / (tp + fn + 1e-8)

        # Mean over classes that actually appear in ground truth
        present = conf.sum(axis=1) > 0
        miou    = iou[present].mean()
        mdice   = dice[present].mean()

        return {
            "mIoU":      miou,
            "mDice":     mdice,
            "per_class": {
                CLASS_NAMES[i]: {
                    "iou":       iou[i],
                    "dice":      dice[i],
                    "precision": precision[i],
                    "recall":    recall[i],
                }
                for i in range(self.num_classes)
            },
        }

    def print_report(self, epoch=None):
        result  = self.compute()
        prefix  = f"Epoch {epoch} | " if epoch is not None else ""
        bar_max = 20

        print("=" * 62)
        if epoch is not None:
            print(f"  {prefix}")
        print(f"  mIoU  : {result['mIoU']:.4f}  ({result['mIoU']*100:.2f}%)")
        print(f"  mDice : {result['mDice']:.4f}  ({result['mDice']*100:.2f}%)")
        print("=" * 62)
        for cls_name, m in result["per_class"].items():
            bar = "█" * int(m["iou"] * bar_max)
            print(f"  {cls_name:<18} IoU={m['iou']:.3f}  {bar}")
        print("=" * 62)
        return result
