# Troubleshooting Guide

## Installation Issues

### `pip install` fails on torch

**Symptom:** torch installation timeout or wrong CUDA version.

**Fix:** Install PyTorch separately for your CUDA version:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### OpenCV import error (`libGL.so.1`)

**Symptom:** `ImportError: libGL.so.1: cannot open shared object file`

**Fix (Linux):**

```bash
sudo apt-get install libgl1-mesa-glx libglib2.0-0
```

### `ModuleNotFoundError: No module named 'src'`

**Symptom:** Running scripts from wrong directory.

**Fix:** Run from project root:

```bash
cd ai-hardware-defect-detection
python scripts/train.py
```

## Training Issues

### Dataset config not found

**Symptom:** `FileNotFoundError: Dataset config not found`

**Fix:** Create `dataset/dataset.yaml` and ensure paths are correct.

### No images in train folder

**Symptom:** Ultralytics error about empty dataset.

**Fix:** Add images to `dataset/images/train/` and matching labels to `dataset/labels/train/`.

### CUDA out of memory

**Symptom:** `RuntimeError: CUDA out of memory`

**Fix:**
- Reduce `batch_size` in `config/train_config.yaml` (try 8 or 4)
- Use smaller model: `yolo11n.pt` instead of `yolo11m.pt`
- Reduce `image_size` to 512
- Train on CPU: `--device cpu`

### Class ID mismatch

**Symptom:** Wrong classes detected or training warnings about labels.

**Fix:** Ensure label files use class IDs `0` to `nc-1` matching `dataset.yaml` names.

### Training very slow on CPU

**Expected behavior.** GPU is strongly recommended. Reduce epochs and image size for CPU testing.

## Inference Issues

### Model weights not found

**Symptom:** `FileNotFoundError: Model weights not found`

**Fix:** Train first with `python scripts/train.py`, or set weights path:

```bash
python scripts/inference.py --source image.jpg --weights path/to/best.pt
```

Update `config/inference_config.yaml`:

```yaml
model:
  weights: ./models/weights/best.pt
```

### No detections shown

**Possible causes:**
1. Confidence threshold too high — lower in `inference_config.yaml`:
   ```yaml
   inference:
     confidence_threshold: 0.15
   ```
2. Model not trained on similar data
3. Wrong class mapping in dataset.yaml

### Webcam not opening

**Symptom:** `Cannot open webcam index 0`

**Fix:**
- Check camera permissions (Windows Privacy → Camera)
- Try different index: `--webcam-index 1`
- Close other apps using the camera

## API / Dashboard Issues

### Model Not Loaded (dashboard badge)

**Cause:** No trained weights at `models/weights/best.pt`.

**Fix:** Complete training first, then restart API.

### Upload fails with 413

**Cause:** File exceeds `max_upload_size_mb`.

**Fix:** Increase in `config/app_config.yaml` or compress the file.

### CORS errors from external frontend

**Fix:** Add your origin to `api.cors_origins` in `app_config.yaml`.

### Static files not loading

**Fix:** Ensure `frontend/static/` exists and start server from project root.

## Docker Issues

### GPU not available in container

**Fix:**
1. Install NVIDIA drivers and Container Toolkit
2. Verify: `docker run --rm --gpus all nvidia/cuda:12.1.0-base nvidia-smi`
3. Remove GPU section from docker-compose if using CPU only

### Container exits immediately

**Check logs:**

```bash
docker-compose logs defect-detection-api
```

Common cause: missing model weights. Train first and mount `models/weights`.

## Metrics Issues

### Empty training stats in dashboard

**Cause:** Training not yet run or `results/training_runs/` empty.

**Fix:** Run `python scripts/train.py` and refresh Model Stats tab.

### results.csv not found

**Cause:** Training interrupted before first epoch completed.

**Fix:** Re-run training and ensure dataset is valid.

## Log Files

Check logs for detailed errors:

```
results/logs/app.log
```

Increase verbosity:

```yaml
logging:
  level: DEBUG
```

## Getting Help

When reporting issues, include:

1. Command you ran
2. Full error message
3. Python version: `python --version`
4. CUDA status: `python -c "import torch; print(torch.cuda.is_available())"`
5. Relevant log lines from `results/logs/app.log`
