"""FastAPI application entry point."""

from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.routes import detection, download, models, stats, auth
from src.api.schemas import HealthResponse
from src.utils.config_loader import PROJECT_ROOT, load_app_config
from src.utils.logger import get_logger

logger = get_logger(__name__)
app_cfg = load_app_config()

app = FastAPI(
    title="AI Hardware Defect Detection API",
    description="YOLOv11-based industrial defect detection REST API",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

cors_origins = app_cfg.get("api", {}).get("cors_origins", ["*"])
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(detection.router)
app.include_router(models.router)
app.include_router(stats.router)
app.include_router(download.router)
app.include_router(auth.router)

@app.middleware("http")
async def no_cache_assets(request, call_next):
    """Prevent browser from caching JS and CSS so updates load immediately."""
    response = await call_next(request)
    path = request.url.path
    if path.endswith(".js") or path.endswith(".css"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

STATIC_DIR = PROJECT_ROOT / "frontend" / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def root():
    """Redirect root to login."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/login")

@app.get("/login", include_in_schema=False)
async def login_page():
    return FileResponse(str(PROJECT_ROOT / "frontend" / "login.html"))

@app.get("/signup", include_in_schema=False)
async def signup_page():
    return FileResponse(str(PROJECT_ROOT / "frontend" / "signup.html"))

@app.get("/dashboard", include_in_schema=False)
async def dashboard():
    """Serve the main dashboard UI."""
    index = PROJECT_ROOT / "frontend" / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "AI Hardware Defect Detection API", "docs": "/api/docs"}

@app.get("/api/v1/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    model_loaded = False
    try:
        from src.api.dependencies import get_detector
        get_detector()
        model_loaded = True
    except Exception:
        pass

    return HealthResponse(status="ok", version="1.0.0", model_loaded=model_loaded)


def run_server():
    """Start uvicorn server from config."""
    server_cfg = app_cfg.get("server", {})
    host = server_cfg.get("host", "0.0.0.0")
    port = server_cfg.get("port", 8000)
    reload = server_cfg.get("reload", False)
    workers = server_cfg.get("workers", 1)

    logger.info(f"Starting server at http://{host}:{port}")
    uvicorn.run(
        "src.api.main:app",
        host=host,
        port=port,
        reload=reload,
        workers=workers if not reload else 1,
    )


if __name__ == "__main__":
    run_server()
