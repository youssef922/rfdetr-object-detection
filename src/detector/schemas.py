"""Request / response models of the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class BoundingBox(BaseModel):
    """Box normalised to [0, 1], centre format (same convention as YOLO labels)."""

    x_center: float = Field(ge=0, le=1)
    y_center: float = Field(ge=0, le=1)
    width: float = Field(ge=0, le=1)
    height: float = Field(ge=0, le=1)


class Detection(BaseModel):
    id: str
    label: str
    class_id: int
    confidence: float = Field(ge=0, le=1)
    box: BoundingBox
    crop_base64: str | None = Field(default=None, description="JPEG crop of the object, if requested")


class DetectionResponse(BaseModel):
    model: str = Field(description="Which weights produced the result: local, huggingface or coco")
    image_width: int
    image_height: int
    processing_time_ms: float
    detections: list[Detection]


class DetectRequest(BaseModel):
    image_base64: str | None = Field(default=None, description="Image encoded in base64 (data URI accepted)")
    image_url: str | None = Field(default=None, description="Public http(s) URL of an image")
    threshold: float | None = Field(default=None, ge=0.05, le=0.95)
    return_crops: bool = False

    @model_validator(mode="after")
    def _exactly_one_source(self) -> DetectRequest:
        if bool(self.image_base64) == bool(self.image_url):
            raise ValueError("Provide exactly one of image_base64 or image_url")
        return self


class HealthResponse(BaseModel):
    status: str
    model: str
    model_loaded: bool
    classes: list[str]
