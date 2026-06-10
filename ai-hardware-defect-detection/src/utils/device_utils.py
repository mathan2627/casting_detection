"""Device selection helpers for GPU / CPU execution."""

import torch
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_device(device_str: str = "") -> str:
    """
    Resolve the compute device.
    - "" or "auto" → GPU if available, else CPU
    - "cpu"        → CPU
    - "0", "1", … → specific CUDA device index
    - "cuda"       → first available CUDA device
    """
    if device_str in ("", "auto"):
        if torch.cuda.is_available():
            device = "0"
            logger.info(f"GPU detected: {torch.cuda.get_device_name(0)} — using CUDA device 0")
        else:
            device = "cpu"
            logger.info("No GPU detected — using CPU")
        return device

    if device_str == "cpu":
        logger.info("Device explicitly set to CPU")
        return "cpu"

    # Numeric string or "cuda"
    if device_str.isdigit():
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(int(device_str))
            logger.info(f"Using CUDA device {device_str}: {name}")
        else:
            logger.warning(f"CUDA device {device_str} requested but CUDA not available — falling back to CPU")
            return "cpu"
    return device_str


def device_info() -> dict:
    """Return a summary dict about available compute devices."""
    info = {
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cuda_devices": [],
        "torch_version": torch.__version__,
    }
    for i in range(info["cuda_device_count"]):
        props = torch.cuda.get_device_properties(i)
        info["cuda_devices"].append({
            "index": i,
            "name": props.name,
            "total_memory_gb": round(props.total_memory / 1e9, 2),
        })
    return info
