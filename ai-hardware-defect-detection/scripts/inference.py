#!/usr/bin/env python3
"""Run defect detection inference on images, videos, or webcam."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.detector import DefectDetector
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run YOLOv11 defect detection inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Image path, video path, directory of images, or 'webcam'",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to model weights",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/inference_config.yaml",
        help="Inference configuration YAML",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset YAML for class names",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Confidence threshold override",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save prediction results",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Display results in OpenCV window (video/webcam)",
    )
    parser.add_argument(
        "--webcam-index",
        type=int,
        default=0,
        help="Webcam device index when source=webcam",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    detector = DefectDetector(
        config_path=args.config,
        weights=args.weights,
        dataset_yaml=args.dataset,
    )

    if args.conf is not None:
        detector.config.setdefault("inference", {})["confidence_threshold"] = args.conf
    if args.device is not None:
        detector.device = args.device
        detector.config.setdefault("model", {})["device"] = args.device

    save = not args.no_save
    source = args.source

    if source.lower() == "webcam":
        logger.info(f"Starting webcam inference (index={args.webcam_index})")
        result = detector.predict_webcam(
            camera_index=args.webcam_index,
            save=save,
            display=args.display,
        )
        _log_result(result)
        return 0

    source_path = Path(source)
    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path

    if source_path.is_dir():
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
        images = sorted(
            p for p in source_path.iterdir()
            if p.suffix.lower() in extensions
        )
        if not images:
            logger.error(f"No images found in {source_path}")
            return 1
        logger.info(f"Processing {len(images)} images from {source_path}")
        results = detector.predict_images_batch(images, save=save)
        for r in results:
            _log_result(r)
        return 0

    if not source_path.exists():
        logger.error(f"Source not found: {source_path}")
        return 1

    video_ext = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"}
    if source_path.suffix.lower() in video_ext:
        logger.info(f"Processing video: {source_path}")
        result = detector.predict_video(source_path, save=save, display=args.display)
    else:
        logger.info(f"Processing image: {source_path}")
        result = detector.predict_image(source_path, save=save)

    _log_result(result)
    return 0


def _log_result(result: dict) -> None:
    logger.info(f"  Type          : {result.get('type')}")
    logger.info(f"  Session ID    : {result.get('session_id')}")
    logger.info(f"  Total defects : {result.get('total_defects', 0)}")
    counts = result.get("defect_counts", {})
    for cls, cnt in counts.items():
        logger.info(f"    {cls}: {cnt}")
    saved = result.get("saved_paths", {})
    for key, path in saved.items():
        logger.info(f"  Saved {key}: {path}")


if __name__ == "__main__":
    sys.exit(main())
