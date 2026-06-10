# Deployment Guide

## Local Deployment

### API + Dashboard

```bash
python scripts/run_api.py
```

Configure server in `config/app_config.yaml`:

```yaml
server:
  host: "0.0.0.0"
  port: 8000
  workers: 1

api:
  max_upload_size_mb: 100
  cors_origins: ["*"]
```

Access:
- Dashboard: `http://localhost:8000`
- API docs: `http://localhost:8000/api/docs`
- Health: `http://localhost:8000/api/v1/health`

### Production Settings

For production, set:

```yaml
server:
  debug: false
  reload: false
  workers: 2          # Increase for multi-core CPUs

logging:
  level: INFO
```

Run with multiple workers (Linux):

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 2
```

## Docker Deployment

### Build and Run

```bash
docker-compose up --build -d
```

### Volume Mounts

Docker Compose mounts these directories for persistence:

| Host Path | Container Path | Purpose |
|-----------|----------------|---------|
| `./dataset` | `/app/dataset` | Dataset |
| `./models/weights` | `/app/models/weights` | Trained weights |
| `./results` | `/app/results` | Predictions & logs |
| `./config` | `/app/config` | Configuration |

### GPU in Docker

Requires NVIDIA Container Toolkit. The `docker-compose.yml` includes GPU reservation.

```bash
docker-compose up --build
```

### Training in Docker

```bash
docker-compose --profile train run defect-detection-train
```

### Custom Docker Run

```bash
docker build -t defect-detection .
docker run -d \
  -p 8000:8000 \
  -v $(pwd)/models/weights:/app/models/weights \
  -v $(pwd)/results:/app/results \
  --gpus all \
  defect-detection
```

## REST API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/health` | Health check |
| POST | `/api/v1/detect/image` | Upload image, get detections |
| POST | `/api/v1/detect/video` | Upload video, get detections |
| GET | `/api/v1/detect/webcam/stream` | MJPEG webcam stream |
| GET | `/api/v1/model/info` | Model metadata |
| POST | `/api/v1/model/reload` | Reload model weights |
| GET | `/api/v1/stats/training` | Training metrics |
| GET | `/api/v1/download/{path}` | Download result files |
| GET | `/api/v1/download/session/{id}/list` | List session files |

## Model Hot-Reload

After retraining, reload without restarting:

```bash
curl -X POST "http://localhost:8000/api/v1/model/reload?weights=models/weights/best.pt"
```

## Reverse Proxy (Nginx)

Example Nginx config:

```nginx
server {
    listen 80;
    server_name defect-detection.example.com;

    client_max_body_size 100M;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_read_timeout 300s;
    }
}
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PYTHONUNBUFFERED` | 1 | Real-time log output in Docker |

## Security Recommendations

1. Restrict `cors_origins` in production
2. Place API behind authentication (API gateway / reverse proxy)
3. Limit `max_upload_size_mb` to prevent abuse
4. Do not expose webcam endpoint on public networks
5. Use HTTPS via reverse proxy

## Scaling

- **Horizontal**: Run multiple API containers behind a load balancer; share `models/weights` via volume/NFS
- **GPU**: One GPU per inference container; use CPU for API-only nodes
- **Batch inference**: Use `scripts/inference.py` for offline batch processing

## Deployment Architecture

```mermaid
flowchart TB
    subgraph Client
        UI[Dashboard Browser]
        CLI[CLI Scripts]
        EXT[External Systems]
    end

    subgraph Server
        API[FastAPI Server]
        DET[DefectDetector]
        MODEL[YOLOv11 weights]
    end

    subgraph Storage
        DS[(Dataset)]
        WT[(models/weights)]
        RS[(results/)]
    end

    UI --> API
    CLI --> DET
    EXT --> API
    API --> DET
    DET --> MODEL
    MODEL --> WT
    DET --> RS
    API --> RS
```
