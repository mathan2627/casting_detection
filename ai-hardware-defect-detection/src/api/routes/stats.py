"""Training metrics and statistics endpoints."""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from src.api.schemas import TrainingMetricsResponse
from src.training.metrics import MetricsReporter
from src.utils.config_loader import PROJECT_ROOT, load_train_config
from src.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1/stats", tags=["Statistics"])


def _get_run_dir() -> Path:
    """Return the most recently modified training run directory."""
    cfg = load_train_config()
    out = cfg.get("output", {})
    runs_root = PROJECT_ROOT / out.get("project", "./results/training_runs")
    configured = runs_root / out.get("name", "defect_detection")

    # Pick the most recently modified run dir that actually contains weights
    best_dir = configured
    best_mtime = 0.0
    if runs_root.exists():
        for d in runs_root.iterdir():
            if d.is_dir() and (d / "weights" / "best.pt").exists():
                mtime = d.stat().st_mtime
                if mtime > best_mtime:
                    best_mtime = mtime
                    best_dir = d
    return best_dir


@router.get("/training", response_model=TrainingMetricsResponse)
async def training_stats():
    """Return training metrics: Precision, Recall, mAP50, mAP50-95."""
    run_dir = _get_run_dir()
    if not run_dir.exists():
        return TrainingMetricsResponse(
            run_dir=None,
            best_metrics={},
            final_metrics={},
            training_history=[],
            plots_available=[],
        )

    reporter = MetricsReporter(run_dir)
    plots = []
    for pattern in ("results.png", "confusion_matrix.png", "F1_curve.png", "PR_curve.png", "P_curve.png", "R_curve.png"):
        for p in run_dir.rglob(pattern):
            plots.append(p.name)

    return TrainingMetricsResponse(
        run_dir=str(run_dir),
        best_metrics=reporter.get_best_epoch_metrics(),
        final_metrics=reporter.get_final_epoch_metrics(),
        training_history=reporter.get_training_history(),
        plots_available=sorted(set(plots)),
    )


@router.get("/training/plot/{plot_name}")
async def get_training_plot(plot_name: str):
    """Serve a training plot image from the latest run."""
    run_dir = _get_run_dir()
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail="No training run found")

    for p in run_dir.rglob(plot_name):
        if p.is_file():
            return FileResponse(str(p), media_type="image/png")

    raise HTTPException(status_code=404, detail=f"Plot not found: {plot_name}")
