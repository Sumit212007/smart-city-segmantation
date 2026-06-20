@echo off
REM ─────────────────────────────────────────────────────────────────
REM  Smart City Satellite Segmentation – Environment Setup
REM  Run this ONCE from Anaconda Prompt:
REM    cd path\to\smartcity_segmentation\ENV_SETUP
REM    setup_env.bat
REM ─────────────────────────────────────────────────────────────────

echo.
echo ====================================================
echo   Smart City AI Segmentation – Environment Setup
echo ====================================================
echo.

REM Check if conda is available
where conda >nul 2>&1
if errorlevel 1 (
    echo [ERROR] conda not found. Install Anaconda first:
    echo         https://www.anaconda.com/download
    pause
    exit /b 1
)

REM Create environment
echo [1/5] Creating conda environment: smartcity_seg (Python 3.10)
conda create -n smartcity_seg python=3.10 -y

REM Activate
echo [2/5] Activating environment...
call conda activate smartcity_seg

REM PyTorch with CUDA 11.8
REM Change pytorch-cuda=11.8 if your GPU uses a different version
REM Check your version with: nvidia-smi
echo [3/5] Installing PyTorch + CUDA 11.8...
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

REM Core ML packages
echo [4/5] Installing ML packages...
pip install segmentation-models-pytorch==0.3.3
pip install albumentations==1.3.1
pip install opencv-python-headless
pip install matplotlib
pip install tqdm
pip install tensorboard
pip install Pillow
pip install numpy

REM Optional: dataset-specific extras
echo [5/5] Installing optional extras...
pip install tifffile rasterio kaggle
pip install scikit-learn

echo.
echo ====================================================
echo   Setup complete!
echo ====================================================
echo.
echo   Activate the environment with:
echo     conda activate smartcity_seg
echo.
echo   Quick test (no download needed):
echo     python utils\download_datasets.py --dataset mini --out dataset
echo     python train.py --dataset_root dataset --epochs 5 --batch_size 2
echo.
pause
