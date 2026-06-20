#!/bin/bash
# ─────────────────────────────────────────────────────────────────
#  Smart City Satellite Segmentation – Linux/Mac Environment Setup
#  Run: bash ENV_SETUP/setup_env.sh
# ─────────────────────────────────────────────────────────────────

set -e

echo ""
echo "===================================================="
echo "  Smart City AI Segmentation – Environment Setup"
echo "===================================================="
echo ""

# Create conda env
conda create -n smartcity_seg python=3.10 -y
conda activate smartcity_seg || source activate smartcity_seg

# PyTorch (auto-detect CUDA vs CPU)
if command -v nvcc &> /dev/null; then
    CUDA_VER=$(nvcc --version | grep release | awk '{print $6}' | cut -c2- | cut -d. -f1,2 | tr -d '.')
    echo "[INFO] Detected CUDA: $CUDA_VER"
    conda install pytorch torchvision torchaudio pytorch-cuda=11.8 \
        -c pytorch -c nvidia -y
else
    echo "[INFO] No CUDA detected – installing CPU-only PyTorch"
    conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
fi

# ML packages
pip install segmentation-models-pytorch==0.3.3 \
    albumentations==1.3.1 \
    opencv-python-headless \
    matplotlib tqdm tensorboard \
    Pillow numpy tifffile rasterio kaggle scikit-learn

echo ""
echo "===================================================="
echo "  Setup complete! Activate with:"
echo "    conda activate smartcity_seg"
echo ""
echo "  Quick test (no data download):"
echo "    python utils/download_datasets.py --dataset mini --out dataset"
echo "    python train.py --dataset_root dataset --epochs 5 --batch_size 2"
echo "===================================================="
