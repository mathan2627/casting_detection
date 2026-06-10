#!/usr/bin/env python3
"""Validate trained model on the validation split."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.trainer import DefectDetectionTrainer
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validate YOLOv11 defect detection model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/train_config.yaml",
        help="Path to training configuration YAML",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to model weights (default: models/weights/best.pt)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Override dataset.yaml path",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device: cpu, 0, cuda, or auto",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    trainer = DefectDetectionTrainer(config_path=args.config)

    if args.dataset:
        trainer.config.setdefault("dataset", {})["yaml"] = args.dataset
        trainer.dataset_yaml = trainer._resolve_dataset_yaml()

    if args.device is not None:
        trainer.config.setdefault("training", {})["device"] = args.device

    weights = args.weights
    if weights and not Path(weights).is_absolute():
        weights = PROJECT_ROOT / weights

    result = trainer.validate(weights=weights)
    metrics = result.get("metrics", {})

    logger.info("Validation complete.")
    for name, value in metrics.items():
        logger.info(f"  {name}: {value}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
