"""
Low-memory training script for systems with < 2 GB free RAM.
Uses YOLO CLI-style direct call with every memory-saving option.
"""

import gc
import os
import sys
import shutil
from pathlib import Path

# ── Tell numpy/OpenCV to use pagefile aggressively ───────────────────────────
os.environ["MALLOC_TRIM_THRESHOLD_"] = "0"
os.environ["PYTHONMALLOC"] = "malloc"
os.environ["OMP_NUM_THREADS"] = "1"         # stop OpenMP from spawning threads
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
gc.collect()
torch.cuda.empty_cache()

from ultralytics import YOLO

# ── Config ────────────────────────────────────────────────────────────────────
DATASET_YAML  = str(PROJECT_ROOT / "dataset_new" / "data.yaml")
MODEL_WEIGHTS = "yolo11n.pt"
EPOCHS        = 80
BATCH         = 4       # smallest safe batch
IMGSZ         = 416     # reduced from 640 — cuts RAM by 57% with minimal accuracy loss
DEVICE        = "0"
PROJECT_DIR   = str(PROJECT_ROOT / "results" / "training_runs")
RUN_NAME      = "defect_detection_v2"
DEST_WEIGHTS  = PROJECT_ROOT / "models" / "weights" / "best.pt"

print(f"[train_lowmem] GPU: {torch.cuda.get_device_name(0)}")
print(f"[train_lowmem] Free VRAM: {torch.cuda.mem_get_info()[0]/1e9:.2f} GB")
print(f"[train_lowmem] Dataset: {DATASET_YAML}")
print(f"[train_lowmem] Image size: {IMGSZ}  Batch: {BATCH}  Epochs: {EPOCHS}")

gc.collect()
torch.cuda.empty_cache()

model = YOLO(MODEL_WEIGHTS)

results = model.train(
    data        = DATASET_YAML,
    epochs      = EPOCHS,
    batch       = BATCH,
    imgsz       = IMGSZ,
    device      = DEVICE,
    workers     = 0,           # no subprocess — saves ~300 MB
    cache       = False,       # never cache images in RAM
    patience    = 20,
    lr0         = 0.01,
    lrf         = 0.01,
    momentum    = 0.937,
    weight_decay= 0.0005,
    warmup_epochs = 3.0,
    # ── augmentation: only ops that don't allocate large temp arrays ──────────
    hsv_h       = 0.0,         # DISABLED — cv2.cvtColor OOMs on low RAM
    hsv_s       = 0.0,         # DISABLED
    hsv_v       = 0.0,         # DISABLED
    degrees     = 5.0,
    translate   = 0.1,
    scale       = 0.4,
    shear       = 0.0,
    perspective = 0.0,
    flipud      = 0.0,
    fliplr      = 0.5,
    mosaic      = 0.0,         # DISABLED — allocates (1920×1920×3) array
    mixup       = 0.0,         # DISABLED
    copy_paste  = 0.0,         # DISABLED
    # ── output ────────────────────────────────────────────────────────────────
    project     = PROJECT_DIR,
    name        = RUN_NAME,
    save_period = 10,
    plots       = True,
    verbose     = True,
    exist_ok    = True,
)

# Copy best weights
run_dir = Path(PROJECT_DIR) / RUN_NAME
best_src = run_dir / "weights" / "best.pt"
if best_src.exists():
    DEST_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_src, DEST_WEIGHTS)
    print(f"\n[train_lowmem] Best weights saved to: {DEST_WEIGHTS}")
else:
    print(f"[train_lowmem] WARNING: best.pt not found at {best_src}")

print("[train_lowmem] Training complete.")
