#!/usr/bin/env python3
"""Train YOLOv11 defect detection model."""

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
        description="Train YOLOv11 hardware defect detection model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/train_config.yaml",
        help="Path to training configuration YAML",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Override dataset.yaml path",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from last checkpoint",
    )
    parser.add_argument(
        "--resume-checkpoint",
        type=str,
        default=None,
        help="Path to specific checkpoint for resume",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device: cpu, 0, cuda, or auto",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="YOLO architecture weights, e.g. yolo11n.pt",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    trainer = DefectDetectionTrainer(config_path=args.config)

    if args.dataset:
        trainer.config.setdefault("dataset", {})["yaml"] = args.dataset
        trainer.dataset_yaml = trainer._resolve_dataset_yaml()
        trainer._validate_dataset_config()

    if args.resume:
        trainer.config.setdefault("model", {})["resume"] = True
    if args.resume_checkpoint:
        trainer.config.setdefault("model", {})["resume"] = True
        trainer.config["model"]["resume_checkpoint"] = args.resume_checkpoint
    if args.epochs:
        trainer.config.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size:
        trainer.config.setdefault("training", {})["batch_size"] = args.batch_size
    if args.device is not None:
        trainer.config.setdefault("training", {})["device"] = args.device
    if args.model:
        trainer.config.setdefault("model", {})["architecture"] = args.model

    summary = trainer.train()

    logger.info("Training finished successfully.")
    logger.info(f"  Run directory : {summary['run_dir']}")
    logger.info(f"  Best weights  : {summary['best_weights']}")
    if summary.get("best_metrics"):
        logger.info(f"  Best metrics  : {summary['best_metrics']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
