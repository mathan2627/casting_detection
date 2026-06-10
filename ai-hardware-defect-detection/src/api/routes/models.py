"""Model info and weights management endpoints."""

from pathlib import Path

from fastapi import APIRouter, HTTPException

from src.api.dependencies import get_detector, reload_detector
from src.api.schemas import ModelInfoResponse
from src.utils.config_loader import PROJECT_ROOT
from src.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1/model", tags=["Model"])


@router.get("/info", response_model=ModelInfoResponse)
async def model_info():
    """Return loaded model metadata and hardware info."""
    try:
        detector = get_detector()
        info = detector.get_model_info()
        return ModelInfoResponse(**info)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/reload")
async def reload_model(weights: str | None = None):
    """Reload model with optional new weights path."""
    try:
        if weights and not Path(weights).is_absolute():
            weights = str(PROJECT_ROOT / weights)
        detector = reload_detector(weights=weights)
        return {"success": True, "weights": str(detector.weights)}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Model reload failed")
        raise HTTPException(status_code=500, detail=str(e))
