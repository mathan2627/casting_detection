# Testing Guide

## Validation (Val Split)

Run validation on the validation set using trained weights:

```bash
python scripts/validate.py
```

With custom weights:

```bash
python scripts/validate.py --weights models/weights/best.pt
```

Output includes Precision, Recall, mAP@50, and mAP@50-95.

## Test Split Evaluation

Evaluate on the held-out test set:

```bash
python scripts/test.py
```

Options:

```bash
python scripts/test.py \
  --weights models/weights/best.pt \
  --dataset dataset/dataset.yaml \
  --device 0 \
  --imgsz 640 \
  --output results/test_metrics.json
```

Results are saved to `results/test_metrics.json` and plots to `results/test_runs/test_evaluation/`.

## Inference Testing

### Single Image

```bash
python scripts/inference.py --source dataset/images/test/sample.jpg
```

### Batch (Directory)

```bash
python scripts/inference.py --source dataset/images/test/
```

### Video

```bash
python scripts/inference.py --source path/to/inspection_video.mp4 --display
```

### Webcam (Real-Time)

```bash
python scripts/inference.py --source webcam --display
```

Press `q` to quit the display window.

### Custom Confidence Threshold

```bash
python scripts/inference.py --source image.jpg --conf 0.5
```

## Output Files

Each inference session saves to `results/predictions/<session_id>/`:

| File | Description |
|------|-------------|
| `*_annotated.jpg` | Image with bounding boxes |
| `*_results.json` | Detections, counts, confidence |
| `*.txt` | YOLO-format label output |
| `*_annotated.mp4` | Annotated video (video inference) |
| `*_video_results.json` | Per-frame detection summary |

## API Testing

Start the server:

```bash
python scripts/run_api.py
```

### Health Check

```bash
curl http://localhost:8000/api/v1/health
```

### Image Detection

```bash
curl -X POST http://localhost:8000/api/v1/detect/image \
  -F "file=@test_image.jpg"
```

### Model Info

```bash
curl http://localhost:8000/api/v1/model/info
```

### Training Stats

```bash
curl http://localhost:8000/api/v1/stats/training
```

Interactive API docs: **http://localhost:8000/api/docs**

## Dashboard Testing

1. Open **http://localhost:8000**
2. Upload an image → verify bounding boxes and defect counts
3. Upload a video → verify processing completes and downloads appear
4. Check **Model Stats** tab for training metrics
5. Use **Live Webcam** for real-time detection

## Expected Metrics (Guidelines)

| Use Case | Target mAP@50 |
|----------|---------------|
| Prototype | > 0.60 |
| Production | > 0.80 |
| Critical inspection | > 0.90 |

Metrics depend heavily on dataset quality, class balance, and defect visibility.
