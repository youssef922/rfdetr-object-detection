import base64
import os
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

os.environ["DETECTOR_SKIP_APP"] = "1"  # do not build the module-level app on import
os.environ["DETECTOR_WARMUP"] = "0"

from detector.config import Settings  # noqa: E402
from detector.model import Detector, RawPredictions  # noqa: E402


class FakeBackend:
    """Stands in for RF-DETR so the tests run in seconds, without weights or a GPU."""

    mode = "fake"
    classes = ["clothing", "book", "furniture", "other"]

    def __init__(self):
        self.calls = []

    def label_for(self, class_id: int) -> str:
        return self.classes[class_id]

    def predict(self, image, threshold):
        self.calls.append(threshold)
        w, h = image.size
        boxes = np.array(
            [
                [0.10 * w, 0.10 * h, 0.40 * w, 0.60 * h],  # clothing, 0.91
                [0.50 * w, 0.20 * h, 0.90 * w, 0.80 * h],  # book, 0.55
                [0.95 * w, 0.95 * h, 1.20 * w, 1.10 * h],  # partly outside the image -> clipped
                [0.30 * w, 0.30 * h, 0.30 * w, 0.50 * h],  # zero width -> dropped
            ]
        )
        scores = np.array([0.91, 0.55, 0.47, 0.80])
        classes = np.array([0, 1, 2, 3])
        keep = scores > threshold
        return RawPredictions(boxes[keep], scores[keep], classes[keep])


@pytest.fixture
def backend():
    return FakeBackend()


@pytest.fixture
def detector(backend):
    return Detector(Settings(), backend=backend)


@pytest.fixture
def image():
    return Image.new("RGB", (640, 480), "white")


@pytest.fixture
def image_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def image_b64(image_bytes):
    return base64.b64encode(image_bytes).decode()
