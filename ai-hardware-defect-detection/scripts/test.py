#!/usr/bin/env python3
"""Test trained model on the test split and report metrics."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO

from src.training.metrics import MetricsReporter
from src.utils.config_loader import load_dataset_config, load_train_config
from src.utils.device_utils import get_device
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test YOLOv11 defect detection model on test split",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="./models/weights/best.pt",
        help="Path to model weights",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="./dataset/dataset.yaml",
        help="Path to dataset.yaml",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Compute device: cpu, 0, cuda, or auto",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./results/test_metrics.json",
        help="Output path for test metrics JSON",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = PROJECT_ROOT / weights
    if not weights.exists():
        logger.error(f"Weights not found: {weights}")
        return 1

    dataset_yaml = Path(args.dataset)
    if not dataset_yaml.is_absolute():
        dataset_yaml = PROJECT_ROOT / dataset_yaml

    cfg = load_dataset_config(dataset_yaml)
    test_split = cfg.get("test")
    if not test_split:
        logger.error("dataset.yaml has no 'test' split defined.")
        return 1

    dataset_root = Path(cfg.get("path", "./dataset"))
    if not dataset_root.is_absolute():
        dataset_root = PROJECT_ROOT / dataset_root
    test_dir = dataset_root / test_split
    if not test_dir.exists():
        logger.error(f"Test directory not found: {test_dir}")
        return 1

    device = get_device(args.device)
    logger.info(f"Running test evaluation: weights={weights}, device={device}")

    model = YOLO(str(weights))
    results = model.val(
        data=str(dataset_yaml),
        split="test",
        device=device,
        imgsz=args.imgsz,
        plots=True,
        save_json=True,
        project=str(PROJECT_ROOT / "results" / "test_runs"),
        name="test_evaluation",
        exist_ok=True,
    )

    metrics = MetricsReporter.parse_validation_results(results)
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "weights": str(weights),
        "dataset": str(dataset_yaml),
        "test_split": str(test_dir),
        "metrics": metrics,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("Test evaluation complete.")
    logger.info("=" * 50)
    for name, value in metrics.items():
        logger.info(f"  {name}: {value}")
    logger.info(f"Metrics saved to: {output_path}")
    logger.info("=" * 50)

    return 0


if __name__ == "__main__":
    sys.exit(main())
