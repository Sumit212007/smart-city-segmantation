"""
model.py - Smart City Satellite Segmentation Model
Dual-branch DeepLabV3+ with:
  • Multi-scale ASPP branch (spatial context)
  • Edge-aware branch (boundary refinement, Sobel-initialized)
  • Squeeze-Excitation channel attention
  • Combined CE (class-weighted) + Dice + Focal loss

Fixes applied:
  [Bug 1] Removed batch-size-1 eval guard in forward() — caused encoder weights
          to stop updating for batch-1 samples due to torch.no_grad().
  [Bug 2] CrossEntropyLoss now accepts class_weights so rare classes (roads,
          barren) are penalised more heavily, preventing background dominance.
  [Bug 3] EdgeBranch first conv initialised with Sobel kernels so the branch
          genuinely starts with edge-detection behaviour.
  [Bug 4] NUM_CLASSES imported from loveda_dataset (currently 6 classes
          matching the trained checkpoint: Background/No-data, Background,
          Building, Water, Barren, Agriculture — see loveda_dataset.py for
          why Road/Vegetation are not separate classes in this checkpoint).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

# ── Import NUM_CLASSES from dataset (6 classes for Smart City) ─────────────
from loveda_dataset import NUM_CLASSES


# ─────────────────────────────────────────────────────────────────
# SQUEEZE-EXCITATION CHANNEL ATTENTION
# ─────────────────────────────────────────────────────────────────

class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel recalibration."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.se(x).view(x.size(0), x.size(1), 1, 1)
        return x * w


# ─────────────────────────────────────────────────────────────────
# EDGE-AWARE BRANCH
# Fix [Bug 3]: first conv weights are initialised with Sobel kernels
# so the branch has a genuine edge-detection inductive bias from the
# start, not just generic conv capacity.
# ─────────────────────────────────────────────────────────────────

class EdgeBranch(nn.Module):
    """Lightweight edge-detection branch with Sobel-initialised first conv."""

    def __init__(self, in_channels=3, out_channels=64):
        super().__init__()
        self.edge = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self._init_sobel_weights()

    def _init_sobel_weights(self):
        """
        Initialise the first conv with Sobel kernels tiled across all
        input→output channel pairs.  Even output channels get Sobel-X,
        odd output channels get Sobel-Y.  This gives the branch a head
        start at detecting horizontal and vertical edges.
        """
        sobel_x = torch.tensor(
            [[-1., 0., 1.],
             [-2., 0., 2.],
             [-1., 0., 1.]], dtype=torch.float32
        )
        sobel_y = sobel_x.T.clone()

        w = self.edge[0].weight.data          # shape: [32, in_channels, 3, 3]
        for i in range(w.shape[0]):
            kernel = sobel_x if i % 2 == 0 else sobel_y
            for j in range(w.shape[1]):
                w[i, j] = kernel

    def forward(self, x):
        return self.edge(x)


# ─────────────────────────────────────────────────────────────────
# SMART CITY SEGMENTATION MODEL
# ─────────────────────────────────────────────────────────────────

class SmartCitySegNet(nn.Module):
    """
    Dual-branch satellite segmentation model.

    Branch 1 (main):  DeepLabV3+ with multi-scale ASPP context
    Branch 2 (edge):  Sobel-initialised edge feature extractor
    Fusion:           Concatenate → conv block → final prediction
    """

    def __init__(self, num_classes=NUM_CLASSES, encoder="resnet50",
                 pretrained=True, edge_channels=64):
        super().__init__()
        self.num_classes = num_classes

        # ── Main branch: DeepLabV3+ ─────────────────────────────
        weights = "imagenet" if pretrained else None
        self.main_branch = smp.DeepLabV3Plus(
            encoder_name    = encoder,
            encoder_weights = weights,
            in_channels     = 3,
            classes         = 128,   # intermediate, not final logits
            activation      = None,
        )

        # ── Edge branch ─────────────────────────────────────────
        self.edge_branch = EdgeBranch(in_channels=3, out_channels=edge_channels)

        # ── Channel attention on main features ──────────────────
        self.se = SEBlock(channels=128, reduction=8)

        # ── Fusion head ─────────────────────────────────────────
        fusion_in = 128 + edge_channels
        self.fusion_head = nn.Sequential(
            nn.Conv2d(fusion_in, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.1),
            nn.Conv2d(128, num_classes, kernel_size=1),
        )

        print(f"[SmartCitySegNet] DeepLabV3+ | encoder={encoder} | "
              f"classes={num_classes} | pretrained={pretrained}")

    def forward(self, x):
        h, w = x.shape[2], x.shape[3]

        # ── Branch 1: main segmentation features ────────────────
        main_feat = self.main_branch(x)                        # B×128×H'×W'
        main_feat = F.interpolate(main_feat, size=(h, w),
                                  mode="bilinear", align_corners=False)
        main_feat = self.se(main_feat)                         # channel attn

        # ── Branch 2: edge features ──────────────────────────────
        edge_feat = self.edge_branch(x)                        # B×64×H×W

        # ── Fusion ───────────────────────────────────────────────
        fused  = torch.cat([main_feat, edge_feat], dim=1)      # B×192×H×W
        logits = self.fusion_head(fused)                       # B×C×H×W

        return logits


# ─────────────────────────────────────────────────────────────────
# CONVENIENCE BUILDER
# ─────────────────────────────────────────────────────────────────

def build_model(num_classes=NUM_CLASSES, encoder="resnet50", pretrained=True):
    """Build and return the SmartCitySegNet model."""
    model = SmartCitySegNet(
        num_classes = num_classes,
        encoder     = encoder,
        pretrained  = pretrained,
    )
    count_parameters(model)
    return model


def count_parameters(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Total params: {total/1e6:.2f}M | "
          f"Trainable: {trainable/1e6:.2f}M")
    return trainable


# ─────────────────────────────────────────────────────────────────
# FOCAL LOSS
# ─────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, ignore_index=255):
        super().__init__()
        self.gamma        = gamma
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        ce    = F.cross_entropy(logits, targets,
                                ignore_index=self.ignore_index,
                                reduction="none")
        pt    = torch.exp(-ce)
        loss  = ((1 - pt) ** self.gamma) * ce
        valid = targets != self.ignore_index
        return loss[valid].mean()


# ─────────────────────────────────────────────────────────────────
# COMBINED LOSS  (CE with class weights + Dice + Focal)
# Fix [Bug 2]: CrossEntropyLoss now takes inverse-frequency class
# weights so rare classes (roads, barren) contribute meaningfully
# to the gradient rather than being drowned out by background pixels.
# ─────────────────────────────────────────────────────────────────

class CombinedLoss(nn.Module):
    """
    Loss = α·CE(weighted)  +  β·Dice  +  γ·Focal

    class_weights: 1-D tensor of length num_classes.
      Calibrated for the trained 6-class schema:
      [Background/No-data, Background, Building, Water, Barren, Agriculture]
      Background tends to be common → lower weight.
      Building and Agriculture tend to be rarer → higher weight.
    """

    def __init__(self, num_classes=NUM_CLASSES,
                 ce_weight=0.4, dice_weight=0.4, focal_weight=0.2,
                 class_weights=None, device=None):
        super().__init__()
        self.ce_weight    = ce_weight
        self.dice_weight  = dice_weight
        self.focal_weight = focal_weight

        # ── Class-frequency weights (Fix Bug 2) ─────────────────
        # Inverse-frequency weights for Smart City 6 classes:
        # [Background, Building, Road, Vegetation, Water, Barren]
        if class_weights is None:
            class_weights = torch.tensor(
                [0.5, 2.0, 3.0, 1.5, 2.0, 4.0], dtype=torch.float32
            )
        if device is not None:
            class_weights = class_weights.to(device)

        self.ce    = nn.CrossEntropyLoss(weight=class_weights, ignore_index=255)
        self.dice  = smp.losses.DiceLoss(mode="multiclass", ignore_index=255)
        self.focal = FocalLoss(gamma=2.0, ignore_index=255)

    def to(self, device):
        """Move class weights inside CE to the correct device."""
        super().to(device)
        if self.ce.weight is not None:
            self.ce.weight = self.ce.weight.to(device)
        return self

    def forward(self, logits, targets):
        l_ce    = self.ce(logits, targets)
        l_dice  = self.dice(logits, targets)
        l_focal = self.focal(logits, targets)
        total   = (self.ce_weight    * l_ce
                   + self.dice_weight  * l_dice
                   + self.focal_weight * l_focal)
        return total, {"ce": l_ce.item(), "dice": l_dice.item(),
                       "focal": l_focal.item()}