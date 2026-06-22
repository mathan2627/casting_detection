"""Utility helpers for loading YAML configuration files."""

from pathlib import Path
from typing import Any, Dict

import yaml


PROJECT_ROOT = Path(__file__).parents[2]


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file and return its contents as a dict."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return data or {}


def load_train_config() -> Dict[str, Any]:
    return load_yaml("config/train_config.yaml")


def load_inference_config() -> Dict[str, Any]:
    return load_yaml("config/inference_config.yaml")


def load_app_config() -> Dict[str, Any]:
    return load_yaml("config/app_config.yaml")


def load_dataset_config(yaml_path: str | Path | None = None) -> Dict[str, Any]:
    if yaml_path is None:
        # Priority: new dataset → old dataset fallback
        for candidate in (
            "dataset_new/data.yaml",
            "dataset/data.yaml",
            "dataset/dataset.yaml",
        ):
            p = PROJECT_ROOT / candidate
            if p.exists():
                return load_yaml(p)
        yaml_path = "dataset_new/data.yaml"
    return load_yaml(yaml_path)


def get_class_names(dataset_yaml: str | Path | None = None) -> Dict[int, str]:
    """Return {class_id: class_name} mapping from dataset.yaml."""
    cfg = load_dataset_config(dataset_yaml)
    names = cfg.get("names", {})
    if isinstance(names, list):
        return {i: n for i, n in enumerate(names)}
    return {int(k): str(v) for k, v in names.items()}
