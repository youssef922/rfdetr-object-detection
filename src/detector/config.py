"""Runtime configuration, read from environment variables.

Three ways to provide the model weights, checked in this order:

1. ``WEIGHTS_PATH``   - a local ``.pth`` checkpoint (e.g. mounted as a Docker volume)
2. ``HF_MODEL_REPO``  - a (private) Hugging Face model repo, read with ``HF_TOKEN``
3. nothing            - public RF-DETR Medium weights pre-trained on COCO
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CUSTOM_CLASSES = ("clothing", "book", "furniture", "other")


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name, default)
    return value.strip() if isinstance(value, str) and value.strip() else default


@dataclass(frozen=True)
class Settings:
    weights_path: Path | None = None
    hf_model_repo: str | None = None
    hf_filename: str = "checkpoint_best_total.pth"
    hf_token: str | None = None
    class_names: tuple[str, ...] = field(default=DEFAULT_CUSTOM_CLASSES)
    threshold: float = 0.4
    max_image_side: int = 2048
    allow_url_input: bool = True

    @property
    def mode(self) -> str:
        if self.weights_path is not None and self.weights_path.is_file():
            return "local"
        if self.hf_model_repo:
            return "huggingface"
        return "coco"

    @classmethod
    def from_env(cls) -> Settings:
        weights = _env("WEIGHTS_PATH")
        classes = _env("CLASS_NAMES")
        return cls(
            weights_path=Path(weights) if weights else None,
            hf_model_repo=_env("HF_MODEL_REPO"),
            hf_filename=_env("HF_FILENAME", "checkpoint_best_total.pth"),
            hf_token=_env("HF_TOKEN"),
            class_names=tuple(c.strip() for c in classes.split(",")) if classes else DEFAULT_CUSTOM_CLASSES,
            threshold=float(_env("DETECTION_THRESHOLD", "0.4")),
            max_image_side=int(_env("MAX_IMAGE_SIDE", "2048")),
            allow_url_input=_env("ALLOW_URL_INPUT", "true").lower() in {"1", "true", "yes"},
        )
