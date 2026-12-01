"""FastAPI application: REST endpoints + the Gradio demo mounted at the root."""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from . import __version__
from .config import Settings
from .image_io import ImageLoadError, from_base64, from_bytes, from_url
from .model import Detector
from .schemas import DetectionResponse, DetectRequest, HealthResponse

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 15 * 1024 * 1024


def create_app(detector: Detector | None = None, with_ui: bool = True) -> FastAPI:
    settings = detector.settings if detector else Settings.from_env()
    detector = detector or Detector(settings)

    def warm_up() -> None:
        """Load the weights and run one prediction, so the first real request is fast."""
        try:
            from PIL import Image

            detector.detect(Image.new("RGB", (640, 480), "white"), threshold=0.5)
            logger.info("Model loaded and warmed up (%s weights)", detector.mode)
        except Exception:
            logger.exception("Warm-up failed: the model will be loaded on the first request")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if os.getenv("DETECTOR_WARMUP", "1") == "1":
            threading.Thread(target=warm_up, daemon=True).start()
        yield

    app = FastAPI(
        lifespan=lifespan,
        title="RF-DETR object detection API",
        version=__version__,
        description=(
            "Detects objects (clothing, books, furniture, other) in second-hand listing photos "
            "with a fine-tuned RF-DETR Medium. Without the private weights, it falls back to the public COCO model."
        ),
        docs_url="/docs",
        redoc_url=None,
    )
    app.state.detector = detector

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        classes = detector.backend.classes if detector.loaded else list(settings.class_names)
        return HealthResponse(status="ok", model=detector.mode, model_loaded=detector.loaded, classes=classes)

    @app.post(
        "/api/detect",
        response_model=DetectionResponse,
        tags=["detection"],
        summary="Detect objects in an image sent as base64 or URL",
    )
    async def detect_json(request: DetectRequest) -> DetectionResponse:
        try:
            if request.image_base64:
                image = from_base64(request.image_base64, settings.max_image_side)
            else:
                if not settings.allow_url_input:
                    raise HTTPException(status_code=403, detail="URL input is disabled on this server")
                image = await run_in_threadpool(from_url, request.image_url, settings.max_image_side)
        except ImageLoadError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return await run_in_threadpool(detector.detect, image, request.threshold, request.return_crops)

    @app.post(
        "/api/detect/upload",
        response_model=DetectionResponse,
        tags=["detection"],
        summary="Detect objects in an uploaded image file",
    )
    async def detect_upload(
        file: UploadFile = File(..., description="JPEG / PNG / WebP image"),
        threshold: float | None = Form(default=None, ge=0.05, le=0.95),
        return_crops: bool = Form(default=False),
    ) -> DetectionResponse:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image is larger than 15 MB")
        try:
            image = from_bytes(data, settings.max_image_side)
        except ImageLoadError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return await run_in_threadpool(detector.detect, image, threshold, return_crops)

    if with_ui:
        import gradio as gr

        from .ui import build_ui

        examples = Path(os.getenv("EXAMPLES_DIR", Path(__file__).resolve().parents[2] / "samples"))
        app = gr.mount_gradio_app(app, build_ui(detector, examples), path="/")
    return app


app = create_app() if os.getenv("DETECTOR_SKIP_APP") != "1" else None
