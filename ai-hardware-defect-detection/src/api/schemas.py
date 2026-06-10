"""Pydantic request/response schemas for the REST API."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DetectionBBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionItem(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox: DetectionBBox


class ImageDetectionResponse(BaseModel):
    success: bool = True
    session_id: str
    source: str
    detections: List[DetectionItem]
    defect_counts: Dict[str, int]
    total_defects: int
    result_image_url: Optional[str] = None
    download_urls: Dict[str, str] = Field(default_factory=dict)


class BatchDetectionResponse(BaseModel):
    success: bool = True
    session_id: str
    total_images: int
    processed_images: int
    total_defects: int
    combined_defect_counts: Dict[str, int]
    results: List[ImageDetectionResponse]
    errors: List[Dict[str, str]] = Field(default_factory=list)


class VideoDetectionResponse(BaseModel):
    success: bool = True
    session_id: str
    source: str
    frames_processed: int
    defect_counts: Dict[str, int]
    total_defects: int
    elapsed_seconds: float
    download_urls: Dict[str, str] = Field(default_factory=dict)


class ModelInfoResponse(BaseModel):
    weights: str
    device: str
    classes: Dict[int, str]
    num_classes: int
    confidence_threshold: float
    iou_threshold: float
    image_size: int
    hardware: Dict[str, Any]


class TrainingMetricsResponse(BaseModel):
    run_dir: Optional[str] = None
    best_metrics: Dict[str, Any] = Field(default_factory=dict)
    final_metrics: Dict[str, Any] = Field(default_factory=dict)
    training_history: List[Dict[str, Any]] = Field(default_factory=list)
    plots_available: List[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool


class ErrorResponse(BaseModel):
    success: bool = False
    detail: str
