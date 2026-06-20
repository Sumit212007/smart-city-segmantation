# 🏙️ Smart City Satellite Segmentation AI

> **Hackathon-ready** deep learning system for automated urban mapping from satellite imagery.
> Built on top of [Duality AI Offroad Segmentation](https://github.com/Sumit212007/duality_segmentation) – adapted for Smart City use cases.

---

## 🎯 What It Does

Automatically detects and classifies urban land use from satellite images at pixel level:

| Class | Colour | Description |
|-------|--------|-------------|
| 🟥 Buildings | Red | Rooftops, structures |
| ⬜ Roads | Gray | Streets, highways, paths |
| 🟩 Vegetation | Green | Trees, parks, forests |
| 🟦 Water | Blue | Rivers, lakes, reservoirs |
| 🟫 Barren Land | Tan | Undeveloped land, soil |
| ⬛ Background | Black | Sky, unknown |

---

## 🧠 Model Architecture

```
Input Satellite Image (3×512×512)
          │
    ┌─────┴──────────────────────┐
    │                            │
    ▼                            ▼
DeepLabV3+ (ResNet-50)      Edge Branch
Multi-scale ASPP context    Boundary features
128-channel features        64-channel features
SE Channel Attention
    │                            │
    └────────────┬───────────────┘
                 ▼
          Fusion Head (Conv → BN → ReLU)
                 ▼
        6-class Segmentation Map
```

**Key design choices:**
- **Dual-branch**: Combines semantic context (DeepLabV3+) with sharp edges (boundary branch) – critical for road/building boundaries in satellite imagery
- **Squeeze-Excitation attention**: Recalibrates spectral channels to focus on relevant features
- **Combined loss**: CE (0.4) + Dice (0.4) + Focal (0.2) – handles severe class imbalance
- **Satellite augmentations**: Rotation, elastic transforms, atmospheric haze simulation, multi-resolution crop

---

## 📁 Project Structure

```
smartcity_segmentation/
│
├── ENV_SETUP/
│   ├── setup_env.bat          ← Windows setup (run FIRST)
│   └── setup_env.sh           ← Linux/Mac setup
│
├── dataset/                   ← Place your dataset here
│   ├── train/
│   │   ├── rgb/               ← Satellite images (.png / .jpg)
│   │   └── seg/               ← Segmentation masks (.png)
│   ├── val/
│   │   ├── rgb/
│   │   └── seg/
│   └── testImages/            ← Unseen test images
│
├── utils/
│   └── download_datasets.py   ← Dataset download helpers
│
├── runs/
│   ├── checkpoints/
│   │   ├── best_model.pth     ← Best saved weights
│   │   └── latest.pth         ← Latest checkpoint
│   ├── predictions/           ← Inference outputs
│   │   └── visualizations/    ← Colour overlay images
│   └── tb_logs/               ← TensorBoard logs
│
├── dataset.py                 ← Multi-dataset loader (DeepGlobe / SpaceNet / Mass.)
├── model.py                   ← Dual-branch SmartCitySegNet + losses
├── metrics.py                 ← Per-class IoU, Dice, Precision, Recall
├── train.py                   ← Full training pipeline
├── test.py                    ← Evaluation + batch inference
├── inference.py               ← Single-image inference with visualization
├── visualize.py               ← Batch colour overlay generator
├── demo.py                    ← Hackathon demo (no real data needed)
└── requirements.txt
```

---

## ⚡ Quick Start (No Data Download Required)

```bash
# 1. Setup environment (Windows)
cd ENV_SETUP && setup_env.bat

# OR Linux/Mac:
bash ENV_SETUP/setup_env.sh

# 2. Activate
conda activate smartcity_seg

# 3. Generate mini synthetic dataset
python utils/download_datasets.py --dataset mini --out dataset

# 4. Train (5 epochs to verify pipeline)
python train.py --dataset_root dataset --epochs 5 --batch_size 2

# 5. Run hackathon demo
python demo.py
```

---

## 🛰️ Supported Datasets

### 1. DeepGlobe Land Cover
Best for: multi-class land cover (buildings, vegetation, water, barren)
```bash
python utils/download_datasets.py --dataset deepglobe --out dataset/deepglobe
python train.py --dataset_root dataset/deepglobe --dataset_type deepglobe
```

### 2. Massachusetts Roads Dataset
Best for: road network extraction
```bash
python utils/download_datasets.py --dataset massachusetts --out dataset/massachusetts
python train.py \
  --dataset_root dataset/massachusetts \
  --dataset_type massachusetts \
  --mask_format binary_roads
```

### 3. SpaceNet (Buildings)
Best for: building footprint detection
```bash
python utils/download_datasets.py --dataset spacenet --out dataset/spacenet
# (then follow the AWS download instructions printed)
python train.py \
  --dataset_root dataset/spacenet \
  --dataset_type spacenet \
  --mask_format binary_buildings
```

### 4. Custom Dataset (Generic)
Drop images into `dataset/train/rgb/` and index masks into `dataset/train/seg/`:
```bash
python train.py --dataset_root dataset
```

---

## 🚀 Training

### Basic
```bash
python train.py
```

### All Options
```bash
python train.py \
  --dataset_root  dataset \
  --dataset_type  smartcity \
  --encoder       resnet50 \
  --epochs        60 \
  --batch_size    4 \
  --lr            1e-4 \
  --warmup_epochs 5 \
  --patience      15 \
  --amp                      # Mixed precision (faster on modern GPUs)
```

### Resume interrupted training
```bash
python train.py --resume runs/checkpoints/latest.pth
```

### Monitor with TensorBoard
```bash
tensorboard --logdir runs/tb_logs
# Open http://localhost:6006
```

---

## 🧪 Evaluation & Inference

### Evaluate on validation set
```bash
python test.py
```

### Inference + colour overlays on test images
```bash
python test.py --save_vis
```

### Single image inference (demo-ready)
```bash
python inference.py --image path/to/satellite.jpg
```

### Batch colour visualisation from saved masks
```bash
python visualize.py --pred_dir runs/predictions --img_dir dataset/testImages
```

---

## 📊 Sample Output

```
============================================================
  Epoch 45
  mIoU  : 0.7231  (72.31%)
  mDice : 0.7844  (78.44%)
============================================================
  Background         IoU=0.812  ████████████████
  Buildings          IoU=0.741  ██████████████
  Roads              IoU=0.698  █████████████
  Vegetation         IoU=0.823  ████████████████
  Water              IoU=0.781  ███████████████
  Barren Land        IoU=0.609  ████████████
============================================================
```

---

## 🏆 Hackathon Tips

1. **Run `demo.py` first** – shows the full pipeline without any data/model download
2. **DeepGlobe** gives the richest multi-class results for demos
3. **Stronger backbone**: `--encoder resnet101` improves ~3–5% mIoU (needs ~8 GB VRAM)
4. **Longer training**: 80–100 epochs typically reaches best performance
5. **Show the overlay panel**: `inference.py` outputs a 4-panel visualization ready for slides

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| `CUDA out of memory` | `--batch_size 2` or `--encoder resnet50` |
| `No matching rgb/seg pairs` | Check folder names: must be `rgb/` and `seg/` |
| `ModuleNotFoundError` | `conda activate smartcity_seg` |
| Training slow without GPU | CPU training works, expect ~10× slower |
| Loss stuck at high value | Lower LR: `--lr 5e-5`, check mask format |

---

## 📦 Submission Checklist

- [ ] `runs/checkpoints/best_model.pth` – trained model weights
- [ ] `train.py`, `test.py`, `inference.py`, `dataset.py`, `model.py`
- [ ] `runs/training_curves.png` – loss & mIoU plots
- [ ] `runs/training_history.json` – epoch-level metrics
- [ ] `demo_output/DEMO_SUMMARY.png` – hackathon demo panel
- [ ] This `README.md`
- [ ] Hackathon Report (PDF) covering methodology, results, impact

---

## 🌍 Real-World Impact

| Use Case | How This System Helps |
|----------|----------------------|
| Urban planning | Automated land use mapping vs manual GIS surveys |
| Infrastructure monitoring | Detect new roads/buildings vs last satellite pass |
| Disaster response | Rapid damage assessment – identify destroyed buildings |
| Green space tracking | Monitor vegetation loss / urban heat islands |
| Smart city dashboards | Live population density estimation from structure counts |

---

*Built on [Duality AI Offroad Segmentation](https://github.com/Sumit212007/duality_segmentation) – DeepLabV3+ with ResNet-50 – adapted for Smart City / Satellite imagery.*
