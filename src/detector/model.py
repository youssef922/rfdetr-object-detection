"""RF-DETR wrapper: loads the weights once and turns raw predictions into API objects."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from PIL import Image

from .config import Settings
from .image_io import to_base64_jpeg
from .schemas import BoundingBox, Detection, DetectionResponse

logger = logging.getLogger(__name__)


@dataclass
class RawPredictions:
    """Model-agnostic predictions in pixel coordinates (xyxy)."""

    xyxy: np.ndarray
    confidence: np.ndarray
    class_id: np.ndarray


class Backend(Protocol):
    """Anything that can predict boxes on a PIL image (the real model or a test double)."""

    def predict(self, image: Image.Image, threshold: float) -> RawPredictions: ...

    def label_for(self, class_id: int) -> str: ...

    @property
    def classes(self) -> list[str]: ...


class RFDETRBackend:
    """RF-DETR Medium, with custom fine-tuned weights or the public COCO checkpoint."""

    def __init__(self, settings: Settings):
        from rfdetr import RFDETRMedium  # heavy import, kept lazy

        self.mode = settings.mode
        if self.mode == "local":
            logger.info("Loading fine-tuned weights from %s", settings.weights_path)
            self._model = RFDETRMedium(
                pretrain_weights=str(settings.weights_path), num_classes=len(settings.class_names)
            )
            self._names = {i: name for i, name in enumerate(settings.class_names)}
        elif self.mode == "huggingface":
            from huggingface_hub import hf_hub_download

            logger.info("Downloading weights from Hugging Face repo %s", settings.hf_model_repo)
            path = hf_hub_download(settings.hf_model_repo, settings.hf_filename, token=settings.hf_token)
            self._model = RFDETRMedium(pretrain_weights=path, num_classes=len(settings.class_names))
            self._names = {i: name for i, name in enumerate(settings.class_names)}
        else:
            from rfdetr.assets.coco_classes import COCO_CLASSES

            logger.info("No custom weights configured: using public COCO weights")
            self._model = RFDETRMedium()
            self._names = dict(COCO_CLASSES)  # COCO class ids are not contiguous (1..90)

        try:
            self._model.optimize_for_inference()
        except Exception:  # optimisation is a bonus, not a requirement
            logger.warning("optimize_for_inference() not available, running the plain model")

    @property
    def classes(self) -> list[str]:
        return list(self._names.values())

    def label_for(self, class_id: int) -> str:
        return self._names.get(int(class_id), f"class_{int(class_id)}")

    def predict(self, image: Image.Image, threshold: float) -> RawPredictions:
        detections = self._model.predict(image, threshold=threshold)
        class_id = np.asarray(detections.class_id, dtype=int).reshape(-1)
        # Fine-tuned RF-DETR heads have one extra logit slot that is not a real class: drop it.
        keep = np.isin(class_id, list(self._names))
        return RawPredictions(
            xyxy=np.asarray(detections.xyxy, dtype=float).reshape(-1, 4)[keep],
            confidence=np.asarray(detections.confidence, dtype=float).reshape(-1)[keep],
            class_id=class_id[keep],
        )


class Detector:
    """Thread-safe, lazily loaded detector used by both the API and the web UI."""

    def __init__(self, settings: Settings, backend: Backend | None = None):
        self.settings = settings
        self._backend = backend
        self._lock = threading.Lock()

    @property
    def mode(self) -> str:
        return getattr(self._backend, "mode", self.settings.mode)

    @property
    def loaded(self) -> bool:
        return self._backend is not None

    @property
    def backend(self) -> Backend:
        if self._backend is None:
            with self._lock:
                if self._backend is None:
                    self._backend = RFDETRBackend(self.settings)
        return self._backend

    def detect(
        self, image: Image.Image, threshold: float | None = None, return_crops: bool = False
    ) -> DetectionResponse:
        threshold = self.settings.threshold if threshold is None else threshold
        start = time.perf_counter()
        raw = self.backend.predict(image, threshold)
        elapsed_ms = (time.perf_counter() - start) * 1000

        width, height = image.size
        detections: list[Detection] = []
        order = np.argsort(-raw.confidence)  # most confident first
        for rank, idx in enumerate(order):
            x1, y1, x2, y2 = (float(v) for v in raw.xyxy[idx])
            x1, x2 = max(0.0, min(x1, x2)), min(float(width), max(x1, x2))
            y1, y2 = max(0.0, min(y1, y2)), min(float(height), max(y1, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = to_base64_jpeg(image.crop((x1, y1, x2, y2))) if return_crops else None
            detections.append(
                Detection(
                    id=f"obj_{rank:03d}",
                    label=self.backend.label_for(int(raw.class_id[idx])),
                    class_id=int(raw.class_id[idx]),
                    confidence=round(float(raw.confidence[idx]), 4),
                    box=BoundingBox(
                        x_center=round((x1 + x2) / 2 / width, 6),
                        y_center=round((y1 + y2) / 2 / height, 6),
                        width=round((x2 - x1) / width, 6),
                        height=round((y2 - y1) / height, 6),
                    ),
                    crop_base64=crop,
                )
            )

        return DetectionResponse(
            model=self.mode,
            image_width=width,
            image_height=height,
            processing_time_ms=round(elapsed_ms, 1),
            detections=detections,
        )
