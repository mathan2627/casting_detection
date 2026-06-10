"""Shared FastAPI dependencies."""

from functools import lru_cache
from typing import Optional

from src.inference.detector import DefectDetector
from src.utils.logger import get_logger

logger = get_logger(__name__)

_detector: Optional[DefectDetector] = None


def get_detector() -> DefectDetector:
    """Return singleton DefectDetector instance."""
    global _detector
    if _detector is None:
        logger.info("Initializing DefectDetector for API...")
        _detector = DefectDetector()
    return _detector


def reload_detector(weights: Optional[str] = None) -> DefectDetector:
    """Reload detector with optional new weights."""
    global _detector
    _detector = DefectDetector(weights=weights)
    return _detector
