"""File download endpoints for prediction results."""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from src.utils.config_loader import PROJECT_ROOT, load_app_config
from src.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1/download", tags=["Download"])

app_cfg = load_app_config()
PREDICTIONS_DIR = PROJECT_ROOT / app_cfg.get("paths", {}).get("predictions_dir", "./results/predictions")


@router.get("/{file_path:path}")
async def download_result(file_path: str):
    """Download a saved prediction result by relative path."""
    full_path = (PREDICTIONS_DIR / file_path).resolve()

    if not str(full_path).startswith(str(PREDICTIONS_DIR.resolve())):
        raise HTTPException(status_code=403, detail="Access denied")

    if not full_path.exists() or not full_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    media_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".json": "application/json",
        ".txt": "text/plain",
        ".mp4": "video/mp4",
    }
    media_type = media_types.get(full_path.suffix.lower(), "application/octet-stream")
    return FileResponse(str(full_path), media_type=media_type, filename=full_path.name)


@router.get("/session/{session_id}/list")
async def list_session_files(session_id: str):
    """List all result files for a detection session."""
    session_dir = PREDICTIONS_DIR / session_id
    if not session_dir.exists():
        raise HTTPException(status_code=404, detail="Session not found")

    files = []
    for f in session_dir.iterdir():
        if f.is_file():
            files.append({
                "name": f.name,
                "size_bytes": f.stat().st_size,
                "url": f"/api/v1/download/{session_id}/{f.name}",
            })
    return {"session_id": session_id, "files": files}
