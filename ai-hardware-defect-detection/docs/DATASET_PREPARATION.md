# Dataset Preparation Guide

This project uses the standard **YOLO object detection format**. Class names are defined only in `dataset/dataset.yaml` — the codebase reads them dynamically.

## Directory Structure

```
dataset/
├── dataset.yaml
├── images/
│   ├── train/          # Training images
│   ├── val/            # Validation images
│   └── test/           # Test images (optional but recommended)
└── labels/
    ├── train/          # Training labels (.txt)
    ├── val/            # Validation labels
    └── test/           # Test labels
```

Each image must have a matching label file with the **same filename** (different extension):

```
images/train/board_001.jpg  →  labels/train/board_001.txt
```

## Label Format

Each `.txt` file contains one line per object:

```
<class_id> <x_center> <y_center> <width> <height>
```

All coordinates are **normalized** (0.0 to 1.0) relative to image dimensions.

Example (`labels/train/sample.txt`):

```
0 0.512 0.340 0.120 0.085
1 0.230 0.670 0.050 0.200
```

## Configure dataset.yaml

Edit `dataset/dataset.yaml`:

```yaml
path: ./dataset
train: images/train
val: images/val
test: images/test

nc: 4

names:
  0: crack
  1: scratch
  2: missing_component
  3: surface_defect
```

### Fields

| Field | Description |
|-------|-------------|
| `path` | Root directory of the dataset |
| `train` | Relative path to training images |
| `val` | Relative path to validation images |
| `test` | Relative path to test images |
| `nc` | Number of classes (must match `names`) |
| `names` | Class ID → name mapping |

**Important:** Update `nc` and `names` to match your annotations. Class IDs in label files must correspond to these names.

## Supported Image Formats

- JPG / JPEG
- PNG
- BMP
- TIFF
- WebP

## Dataset Split Recommendations

| Split | Recommended % | Purpose |
|-------|---------------|---------|
| Train | 70–80% | Model learning |
| Val | 10–15% | Hyperparameter tuning, early stopping |
| Test | 10–15% | Final unbiased evaluation |

## Annotation Tools

Popular tools that export YOLO format:

- [LabelImg](https://github.com/HumanSignal/labelImg)
- [CVAT](https://www.cvat.ai/)
- [Roboflow](https://roboflow.com/) (export as YOLOv8/YOLOv11)
- [makesense.ai](https://www.makesense.ai/)

## Replacing the Dataset

To use your own dataset:

1. Delete or replace contents of `dataset/images/` and `dataset/labels/`
2. Copy your images and labels into the train/val/test folders
3. Update `dataset/dataset.yaml` with correct `nc` and `names`
4. Run training — no code changes required

## Validation Checklist

- [ ] Every image has a matching `.txt` label file
- [ ] Class IDs in labels are within `0` to `nc-1`
- [ ] All coordinates are normalized (0–1)
- [ ] `nc` in dataset.yaml matches number of classes in `names`
- [ ] Train and val folders are non-empty
- [ ] Image and label filenames match exactly

## Example: Verify Dataset

```bash
python -c "
from pathlib import Path
root = Path('dataset')
for split in ['train', 'val']:
    imgs = set(p.stem for p in (root/'images'/split).glob('*') if p.suffix.lower() in {'.jpg','.png','.jpeg'})
    lbls = set(p.stem for p in (root/'labels'/split).glob('*.txt'))
    missing = imgs - lbls
    print(f'{split}: {len(imgs)} images, {len(lbls)} labels, missing labels: {len(missing)}')
"
```
