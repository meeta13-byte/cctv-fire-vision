"""FastAPI application factory and CORS configuration."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend import __version__
from backend.api.routes import router
from backend.api.stream_manager import StreamManager


def create_app(config_path: Path = Path("shared/configs/config.yaml")) -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """Initialize StreamManager (and probe USB cameras) on startup; stop on exit."""
        manager = StreamManager(config_path=config_path)
        manager.scan_and_sync_usb_cameras()
        application.state.stream_manager = manager
        try:
            yield
        finally:
            manager.shutdown()

    application = FastAPI(
        title="cctv-fire-vision API",
        version=__version__,
        description=(
            "FastAPI backend for spatiotemporal early fire and smoke detection "
            "(PyTorch 2.x + YOLO11s + ConvLSTM + N-of-M PersistenceGate)."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8501",
            "http://127.0.0.1:8501",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(router)
    return application


app = create_app()
