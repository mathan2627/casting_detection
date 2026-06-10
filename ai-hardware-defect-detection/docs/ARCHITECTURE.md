# Project Architecture

## Overview

The AI Hardware Defect Detection system is a modular pipeline built around **Ultralytics YOLOv11**. It separates concerns into training, inference, API, and frontend layers, all driven by YAML configuration.

## System Architecture

```mermaid
flowchart TB
    subgraph Configuration
        DY[dataset.yaml]
        TC[train_config.yaml]
        IC[inference_config.yaml]
        AC[app_config.yaml]
    end

    subgraph Training Pipeline
        TR[DefectDetectionTrainer]
        YT[Ultralytics YOLO.train]
        MR[MetricsReporter]
        TR --> YT
        YT --> MR
    end

    subgraph Inference Pipeline
        DD[DefectDetector]
        VZ[DetectionVisualizer]
        RS[ResultSaver]
        DD --> VZ
        DD --> RS
    end

    subgraph API Layer
        FA[FastAPI App]
        DR[Detection Routes]
        ST[Stats Routes]
        FA --> DR
        FA --> ST
        DR --> DD
    end

    subgraph Frontend
        UI[Dashboard HTML/JS]
        UI --> FA
    end

    DY --> TR
    TC --> TR
    DY --> DD
    IC --> DD
    AC --> FA
    YT --> BW[(best.pt)]
    BW --> DD
```

## Component Descriptions

### Configuration Layer

| File | Loaded By | Purpose |
|------|-----------|---------|
| `dataset/dataset.yaml` | Trainer, Detector, API | Paths, class names, `nc` |
| `config/train_config.yaml` | Trainer | Hyperparameters, augmentation |
| `config/inference_config.yaml` | Detector | Thresholds, save options |
| `config/app_config.yaml` | API, Logger | Server, uploads, logging |

Class names are **never hardcoded** in Python. They are read from `dataset.yaml` via `get_class_names()`.

### Training Module (`src/training/`)

| Component | Responsibility |
|-----------|----------------|
| `DefectDetectionTrainer` | Orchestrates YOLO training from config |
| `MetricsReporter` | Parses `results.csv`, reports P/R/mAP |

**Flow:**
1. Validate dataset.yaml and paths
2. Load pretrained YOLOv11 weights (transfer learning)
3. Call `model.train()` with augmentation params
4. Early stopping via `patience`
5. Copy `best.pt` → `models/weights/`
6. Generate `metrics_summary.json`

### Inference Module (`src/inference/`)

| Component | Responsibility |
|-----------|----------------|
| `DefectDetector` | Image/video/webcam prediction |
| `DetectionVisualizer` | Draw boxes, labels, counts overlay |
| `ResultSaver` | Persist images, JSON, TXT, video |

**Supported inputs:**
- Single image / image directory
- Video file (MP4, AVI, MOV, etc.)
- Webcam stream (OpenCV `VideoCapture`)

### API Module (`src/api/`)

| Route Group | Endpoints |
|-------------|-----------|
| Detection | Image upload, video upload, webcam MJPEG |
| Model | Info, hot-reload |
| Stats | Training metrics, plot images |
| Download | Result file serving |

Uses singleton `DefectDetector` via dependency injection.

### Frontend (`frontend/`)

Single-page dashboard with four tabs:
- **Detection** — image/video upload
- **Results** — session file lookup
- **Model Stats** — training metrics and plots
- **Live Webcam** — MJPEG stream embed

## Data Flow

### Training Data Flow

```mermaid
sequenceDiagram
    participant User
    participant TrainScript
    participant Trainer
    participant YOLO
    participant Disk

    User->>TrainScript: python scripts/train.py
    TrainScript->>Trainer: train()
    Trainer->>YOLO: model.train(data=dataset.yaml)
    YOLO->>Disk: weights/best.pt, results.csv, plots
    Trainer->>Disk: models/weights/best.pt
    Trainer->>Disk: metrics_summary.json
```

### Inference Data Flow

```mermaid
sequenceDiagram
    participant User
    participant API
    participant Detector
    participant YOLO
    participant Saver

    User->>API: POST /detect/image
    API->>Detector: predict_image()
    Detector->>YOLO: model.predict()
    YOLO-->>Detector: boxes, classes, conf
    Detector->>Detector: visualize + count
    Detector->>Saver: save results
    Saver-->>API: file paths
    API-->>User: JSON + image URL
```

## Directory Layout

```
config/          → Static configuration (YAML)
dataset/         → User-provided YOLO dataset
models/weights/  → Production model checkpoint
results/
  training_runs/ → Ultralytics training output
  predictions/   → Inference outputs (auto-saved)
  uploads/       → API uploaded files
  logs/          → Application logs
scripts/         → Thin CLI wrappers
src/             → Core business logic
frontend/        → Static web dashboard
```

## Technology Stack

| Layer | Technology |
|-------|------------|
| Detection Model | Ultralytics YOLOv11 |
| Deep Learning | PyTorch |
| Vision | OpenCV |
| API | FastAPI + Uvicorn |
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Config | YAML |
| Metrics | Pandas, Ultralytics built-in plots |
| Deployment | Docker, docker-compose |

## Design Principles

1. **Config-driven** — Change behavior via YAML, not code
2. **Dataset-agnostic** — Any YOLO dataset works via `dataset.yaml`
3. **Production paths** — Checkpoints, logs, and results have fixed locations
4. **Graceful degradation** — API runs without model; health endpoint reports status
5. **Auto-save** — All inference results persisted by default

## Extension Points

| Need | How to Extend |
|------|---------------|
| New defect class | Update `dataset.yaml` only |
| Custom augmentation | Edit `train_config.yaml` |
| Different model size | Change `architecture` in train config |
| New API endpoint | Add route in `src/api/routes/` |
| Custom visualization | Extend `DetectionVisualizer` |
| Alert on defect | Add callback in API after `predict_image()` |

## Performance Considerations

- **GPU**: 5–20× faster inference vs CPU
- **Batch inference**: Use `predict_images_batch()` for directories
- **Video**: `frame_skip` in inference config reduces processing load
- **API**: Single model instance (singleton) avoids reload overhead
- **Webcam stream**: MJPEG over HTTP; one model pass per frame
