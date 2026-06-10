# AI Hardware Defect Detection

Production-ready **YOLOv11** industrial defect detection system for manufacturing quality inspection. Detects cracks, scratches, dents, corrosion, missing components, and surface defects with bounding boxes, confidence scores, and per-class counts.

## Features

- **YOLOv11** object detection with transfer learning
- **Image, video, and webcam** inference
- **FastAPI REST API** with interactive dashboard
- **Training pipeline** with augmentation, early stopping, resume support
- **Automatic metrics**: Precision, Recall, mAP@50, mAP@50-95
- **GPU and CPU** execution with auto-detection
- **Docker** deployment support
- **Configurable classes** via `dataset/dataset.yaml` (no hardcoded class names)

## Quick Start

### 1. Install Dependencies

```bash
cd ai-hardware-defect-detection
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Add Your Dataset

Place your YOLO-format dataset in `dataset/`:

```
dataset/
├── dataset.yaml
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Update `dataset/dataset.yaml` with your class names and paths. See [docs/DATASET_PREPARATION.md](docs/DATASET_PREPARATION.md).

### 3. Train

```bash
python scripts/train.py
```

### 4. Run Inference

```bash
# Single image
python scripts/inference.py --source path/to/image.jpg

# Video
python scripts/inference.py --source path/to/video.mp4

# Webcam
python scripts/inference.py --source webcam --display
```

### 5. Start Dashboard & API

```bash
python scripts/run_api.py
```

Open **http://localhost:8000** for the dashboard. API docs at **http://localhost:8000/api/docs**.

## Project Structure

```
ai-hardware-defect-detection/
├── config/                 # YAML configuration files
├── dataset/                # Your YOLO dataset (images + labels)
├── docs/                   # Full documentation
├── frontend/               # Dashboard UI (HTML/CSS/JS)
├── models/weights/         # Trained model checkpoints
├── results/                # Logs, predictions, training runs
├── scripts/                # CLI entry points
├── src/
│   ├── api/                # FastAPI application
│   ├── inference/          # Detection, visualization, saving
│   ├── training/           # Trainer and metrics
│   └── utils/              # Config, logging, device helpers
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `python scripts/train.py` | Train YOLOv11 model |
| `python scripts/train.py --resume` | Resume training |
| `python scripts/validate.py` | Validate on val split |
| `python scripts/test.py` | Test on test split |
| `python scripts/inference.py --source <path>` | Run inference |
| `python scripts/run_api.py` | Start API + dashboard |

## Configuration

| File | Purpose |
|------|---------|
| `dataset/dataset.yaml` | Dataset paths and class names |
| `config/train_config.yaml` | Training hyperparameters |
| `config/inference_config.yaml` | Inference thresholds |
| `config/app_config.yaml` | API server settings |

## Docker

```bash
# Build and run API
docker-compose up --build

# Run training (with GPU profile)
docker-compose --profile train run defect-detection-train
```

## Documentation

- [Installation](docs/INSTALLATION.md)
- [Dataset Preparation](docs/DATASET_PREPARATION.md)
- [Training Guide](docs/TRAINING.md)
- [Testing Guide](docs/TESTING.md)
- [Deployment Guide](docs/DEPLOYMENT.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)

## License

MIT License — use freely for industrial inspection projects.
S