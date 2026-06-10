# Installation Guide

## System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| Python | 3.9+ | 3.11 |
| RAM | 8 GB | 16 GB+ |
| GPU VRAM | — | 6 GB+ (NVIDIA CUDA) |
| Disk | 5 GB | 20 GB+ (with dataset) |
| OS | Windows 10+, Ubuntu 20.04+, macOS 12+ | — |

## Step 1: Install Python

Download Python 3.11 from [python.org](https://www.python.org/downloads/). On Windows, check **"Add Python to PATH"** during installation.

Verify:

```bash
python --version
pip --version
```

## Step 2: Clone or Copy Project

```bash
cd ai-hardware-defect-detection
```

## Step 3: Create Virtual Environment

```bash
python -m venv venv
```

**Windows (PowerShell):**

```powershell
venv\Scripts\Activate.ps1
```

**Windows (CMD):**

```cmd
venv\Scripts\activate.bat
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

## Step 4: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### GPU Support (NVIDIA CUDA)

For GPU acceleration, install PyTorch with CUDA **before** or **instead of** the default torch from requirements:

```bash
# CUDA 12.1 example
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Verify GPU:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

## Step 5: Verify Installation

```bash
python -c "from ultralytics import YOLO; print('Ultralytics OK')"
python -c "import cv2; print('OpenCV', cv2.__version__)"
python -c "import fastapi; print('FastAPI OK')"
```

## Step 6: Directory Check

Ensure these directories exist (created automatically on first run):

```
results/logs/
results/predictions/
results/uploads/
models/weights/
dataset/images/{train,val,test}/
dataset/labels/{train,val,test}/
```

## Optional: Docker Installation

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows/macOS) or Docker Engine (Linux).

```bash
docker --version
docker-compose --version
```

For GPU in Docker, install [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

## Next Steps

1. Prepare your dataset → [DATASET_PREPARATION.md](DATASET_PREPARATION.md)
2. Train the model → [TRAINING.md](TRAINING.md)
