"""Detection endpoints: image upload, video upload, webcam."""

import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from typing import List

from src.api.dependencies import get_detector
from src.api.schemas import ImageDetectionResponse, VideoDetectionResponse, BatchDetectionResponse
from src.utils.config_loader import PROJECT_ROOT, load_app_config
from src.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1/detect", tags=["Detection"])

app_cfg = load_app_config()
UPLOAD_DIR = PROJECT_ROOT / app_cfg.get("paths", {}).get("upload_dir", "./results/uploads")
PREDICTIONS_DIR = PROJECT_ROOT / app_cfg.get("paths", {}).get("predictions_dir", "./results/predictions")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_IMAGES = set(app_cfg.get("api", {}).get("allowed_image_extensions", [".jpg", ".jpeg", ".png", ".bmp"]))
ALLOWED_VIDEOS = set(app_cfg.get("api", {}).get("allowed_video_extensions", [".mp4", ".avi", ".mov", ".mkv"]))
MAX_UPLOAD_MB = app_cfg.get("api", {}).get("max_upload_size_mb", 100)


def _check_extension(filename: str, allowed: set) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")
    return ext


def _check_file_size(content: bytes) -> None:
    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_MB} MB limit")


def _url_for_path(path: str) -> str:
    """Convert absolute path to API download URL."""
    p = Path(path)
    try:
        rel = p.relative_to(PREDICTIONS_DIR)
        return f"/api/v1/download/{rel.as_posix()}"
    except ValueError:
        return f"/api/v1/download/file?path={p.name}"


@router.post("/image", response_model=ImageDetectionResponse)
async def detect_image(file: UploadFile = File(...)):
    """Upload an image and run defect detection."""
    ext = _check_extension(file.filename or "image.jpg", ALLOWED_IMAGES)
    content = await file.read()
    _check_file_size(content)

    session_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    upload_path = UPLOAD_DIR / session_id / f"input{ext}"
    upload_path.parent.mkdir(parents=True, exist_ok=True)

    with open(upload_path, "wb") as f:
        f.write(content)

    try:
        detector = get_detector()
        result = detector.predict_image(upload_path, save=True, output_subdir=session_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Image detection failed")
        raise HTTPException(status_code=500, detail=str(e))

    download_urls = {}
    for key, path in result.get("saved_paths", {}).items():
        download_urls[key] = _url_for_path(path)

    result_image_url = download_urls.get("annotated_image")

    return ImageDetectionResponse(
        session_id=session_id,
        source=file.filename or "upload",
        detections=result["detections"],
        defect_counts=result["defect_counts"],
        total_defects=result["total_defects"],
        result_image_url=result_image_url,
        download_urls=download_urls,
    )


@router.post("/images", response_model=BatchDetectionResponse)
async def detect_images_batch(files: List[UploadFile] = File(...)):
    """Upload multiple images and run defect detection on each sequentially."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    if len(files) > 50:
        raise HTTPException(status_code=400, detail="Maximum 50 images per batch")

    session_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    detector = get_detector()
    results = []
    total_defects_all = 0
    combined_counts: dict = {}
    errors = []

    for idx, file in enumerate(files):
        try:
            ext = _check_extension(file.filename or f"image_{idx}.jpg", ALLOWED_IMAGES)
            content = await file.read()
            _check_file_size(content)

            # Save with index prefix so filenames don't collide
            upload_path = session_dir / f"img_{idx:03d}{ext}"
            with open(upload_path, "wb") as f:
                f.write(content)

            result = detector.predict_image(
                upload_path,
                save=True,
                output_subdir=f"{session_id}/img_{idx:03d}",
            )

            download_urls = {}
            for key, path in result.get("saved_paths", {}).items():
                download_urls[key] = _url_for_path(path)

            total_defects_all += result["total_defects"]
            for cls, cnt in result["defect_counts"].items():
                combined_counts[cls] = combined_counts.get(cls, 0) + cnt

            results.append(ImageDetectionResponse(
                session_id=f"{session_id}/img_{idx:03d}",
                source=file.filename or f"image_{idx}",
                detections=result["detections"],
                defect_counts=result["defect_counts"],
                total_defects=result["total_defects"],
                result_image_url=download_urls.get("annotated_image"),
                download_urls=download_urls,
            ))
        except HTTPException as e:
            errors.append({"file": file.filename, "error": e.detail})
        except Exception as e:
            logger.exception(f"Batch detection failed for {file.filename}")
            errors.append({"file": file.filename, "error": str(e)})

    if not results and errors:
        raise HTTPException(status_code=500, detail=f"All detections failed: {errors}")

    return BatchDetectionResponse(
        session_id=session_id,
        total_images=len(files),
        processed_images=len(results),
        total_defects=total_defects_all,
        combined_defect_counts=combined_counts,
        results=results,
        errors=errors,
    )


@router.post("/video", response_model=VideoDetectionResponse)
async def detect_video(file: UploadFile = File(...)):
    """Upload a video and run defect detection."""
    ext = _check_extension(file.filename or "video.mp4", ALLOWED_VIDEOS)
    content = await file.read()
    _check_file_size(content)

    session_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    upload_path = UPLOAD_DIR / session_id / f"input{ext}"
    upload_path.parent.mkdir(parents=True, exist_ok=True)

    with open(upload_path, "wb") as f:
        f.write(content)

    try:
        detector = get_detector()
        result = detector.predict_video(upload_path, save=True, display=False, output_subdir=session_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Video detection failed")
        raise HTTPException(status_code=500, detail=str(e))

    download_urls = {}
    for key, path in result.get("saved_paths", {}).items():
        download_urls[key] = _url_for_path(path)

    return VideoDetectionResponse(
        session_id=session_id,
        source=file.filename or "upload",
        frames_processed=result["frames_processed"],
        defect_counts=result["defect_counts"],
        total_defects=result["total_defects"],
        elapsed_seconds=result["elapsed_seconds"],
        download_urls=download_urls,
    )


@router.get("/webcam/stream")
async def webcam_stream():
    """MJPEG stream from default webcam (index 0)."""
    detector = get_detector()

    def generate():
        try:
            for frame, _meta in detector.stream_webcam(camera_index=0):
                _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                )
        except Exception as e:
            logger.error(f"Webcam stream error: {e}")

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
