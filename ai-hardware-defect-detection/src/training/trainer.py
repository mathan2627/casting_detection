"""YOLOv11 training pipeline with transfer learning and early stopping."""

import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from ultralytics import YOLO

from src.training.metrics import MetricsReporter
from src.utils.config_loader import PROJECT_ROOT, load_dataset_config, load_train_config
from src.utils.device_utils import get_device
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DefectDetectionTrainer:
    """Train a YOLOv11 defect detection model from config files."""

    def __init__(self, config_path: str | Path | None = None):
        self.config = load_train_config() if config_path is None else self._load_config(config_path)
        self.dataset_yaml = self._resolve_dataset_yaml()
        self._validate_dataset_config()

    def _load_config(self, path: str | Path) -> Dict[str, Any]:
        from src.utils.config_loader import load_yaml
        return load_yaml(path)

    def _resolve_dataset_yaml(self) -> Path:
        yaml_rel = self.config.get("dataset", {}).get("yaml", "./dataset_new/data.yaml")
        path = Path(yaml_rel)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    def _validate_dataset_config(self) -> None:
        if not self.dataset_yaml.exists():
            raise FileNotFoundError(
                f"Dataset config not found: {self.dataset_yaml}\n"
                "Create dataset/dataset.yaml and add your YOLO-format dataset."
            )
        cfg = load_dataset_config(self.dataset_yaml)
        dataset_root = Path(cfg.get("path", "./dataset"))
        if not dataset_root.is_absolute():
            dataset_root = PROJECT_ROOT / dataset_root

        for split in ("train", "val"):
            split_path = cfg.get(split)
            if split_path:
                full = dataset_root / split_path if not Path(split_path).is_absolute() else Path(split_path)
                if not full.exists():
                    logger.warning(f"Dataset split directory not found: {full}")

        names = cfg.get("names", {})
        nc = cfg.get("nc", 0)
        if not names:
            raise ValueError("dataset.yaml must define 'names' with class labels.")
        logger.info(f"Dataset: {self.dataset_yaml} | classes ({nc}): {names}")

    def _build_train_kwargs(self) -> Dict[str, Any]:
        model_cfg = self.config.get("model", {})
        train_cfg = self.config.get("training", {})
        aug_cfg = self.config.get("augmentation", {})
        out_cfg = self.config.get("output", {})

        device = get_device(train_cfg.get("device", ""))
        resume = model_cfg.get("resume", False)
        resume_ckpt = model_cfg.get("resume_checkpoint", "")

        kwargs: Dict[str, Any] = {
            "data": str(self.dataset_yaml),
            "epochs": train_cfg.get("epochs", 100),
            "batch": train_cfg.get("batch_size", 16),
            "imgsz": train_cfg.get("image_size", 640),
            "workers": train_cfg.get("workers", 8),
            "device": device,
            "patience": train_cfg.get("patience", 20),
            "lr0": train_cfg.get("lr0", 0.01),
            "lrf": train_cfg.get("lrf", 0.01),
            "momentum": train_cfg.get("momentum", 0.937),
            "weight_decay": train_cfg.get("weight_decay", 0.0005),
            "warmup_epochs": train_cfg.get("warmup_epochs", 3.0),
            "warmup_momentum": train_cfg.get("warmup_momentum", 0.8),
            "warmup_bias_lr": train_cfg.get("warmup_bias_lr", 0.1),
            "project": str(PROJECT_ROOT / out_cfg.get("project", "./results/training_runs")),
            "name": out_cfg.get("name", "defect_detection"),
            "save_period": out_cfg.get("save_period", 10),
            "plots": out_cfg.get("plots", True),
            "verbose": out_cfg.get("verbose", True),
            "exist_ok": True,
            "hsv_h": aug_cfg.get("hsv_h", 0.015),
            "hsv_s": aug_cfg.get("hsv_s", 0.7),
            "hsv_v": aug_cfg.get("hsv_v", 0.4),
            "degrees": aug_cfg.get("degrees", 10.0),
            "translate": aug_cfg.get("translate", 0.1),
            "scale": aug_cfg.get("scale", 0.5),
            "shear": aug_cfg.get("shear", 2.0),
            "perspective": aug_cfg.get("perspective", 0.0),
            "flipud": aug_cfg.get("flipud", 0.1),
            "fliplr": aug_cfg.get("fliplr", 0.5),
            "mosaic": aug_cfg.get("mosaic", 1.0),
            "mixup": aug_cfg.get("mixup", 0.1),
            "copy_paste": aug_cfg.get("copy_paste", 0.1),
            "cache": train_cfg.get("cache", False),  # prevent image caching into RAM
        }

        if resume and resume_ckpt:
            kwargs["resume"] = str(PROJECT_ROOT / resume_ckpt) if not Path(resume_ckpt).is_absolute() else resume_ckpt
        elif resume:
            kwargs["resume"] = True

        return kwargs

    def train(self) -> Dict[str, Any]:
        """Run full training pipeline and return results summary."""
        model_cfg = self.config.get("model", {})
        architecture = model_cfg.get("architecture", "yolo11n.pt")
        pretrained = model_cfg.get("pretrained", True)
        resume = model_cfg.get("resume", False)
        resume_ckpt = model_cfg.get("resume_checkpoint", "")

        if resume and resume_ckpt:
            weights_path = Path(resume_ckpt)
            if not weights_path.is_absolute():
                weights_path = PROJECT_ROOT / weights_path
            logger.info(f"Resuming training from checkpoint: {weights_path}")
            model = YOLO(str(weights_path))
        elif resume:
            logger.info("Resuming training from last checkpoint in run directory")
            model = YOLO(architecture)
        else:
            logger.info(f"Loading model architecture: {architecture} (pretrained={pretrained})")
            model = YOLO(architecture)

        train_kwargs = self._build_train_kwargs()
        logger.info(f"Starting training with device={train_kwargs['device']}, epochs={train_kwargs['epochs']}")

        results = model.train(**train_kwargs)

        run_dir = Path(train_kwargs["project"]) / train_kwargs["name"]
        best_weights = run_dir / "weights" / "best.pt"
        last_weights = run_dir / "weights" / "last.pt"

        self._copy_best_model(best_weights)

        reporter = MetricsReporter(run_dir)
        reporter.print_summary()
        metrics_path = reporter.save_metrics_report()

        summary = {
            "run_dir": str(run_dir),
            "best_weights": str(best_weights),
            "last_weights": str(last_weights),
            "metrics_summary": str(metrics_path),
            "best_metrics": reporter.get_best_epoch_metrics(),
            "final_metrics": reporter.get_final_epoch_metrics(),
            "results": results,
        }
        logger.info(f"Training complete. Best weights: {best_weights}")
        return summary

    def _copy_best_model(self, best_weights: Path) -> None:
        """Copy best.pt to models/weights/ for inference and API."""
        if not best_weights.exists():
            logger.warning(f"Best weights not found at {best_weights}")
            return

        dest_dir = PROJECT_ROOT / "models" / "weights"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / "best.pt"
        shutil.copy2(best_weights, dest)
        logger.info(f"Best model copied to {dest}")

    def validate(self, weights: str | Path | None = None) -> Dict[str, Any]:
        """Run validation on the validation split."""
        inf_weights = weights or self._default_weights()
        device = get_device(self.config.get("training", {}).get("device", ""))
        imgsz = self.config.get("training", {}).get("image_size", 640)

        model = YOLO(str(inf_weights))
        results = model.val(
            data=str(self.dataset_yaml),
            device=device,
            imgsz=imgsz,
            plots=True,
            save_json=True,
        )

        metrics = MetricsReporter.parse_validation_results(results)
        logger.info(f"Validation metrics: {metrics}")
        return {"metrics": metrics, "results": results}

    def _default_weights(self) -> Path:
        candidates = [
            PROJECT_ROOT / "models" / "weights" / "best.pt",
            PROJECT_ROOT / self.config.get("output", {}).get("project", "./results/training_runs")
            / self.config.get("output", {}).get("name", "defect_detection")
            / "weights" / "best.pt",
        ]
        for path in candidates:
            if path.exists():
                return path
        raise FileNotFoundError(
            "No trained weights found. Run training first or specify --weights."
        )
