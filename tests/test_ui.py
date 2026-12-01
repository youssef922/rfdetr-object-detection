from fastapi.testclient import TestClient

from detector.api import create_app
from detector.ui import build_ui


def test_ui_builds(detector, tmp_path):
    assert build_ui(detector, tmp_path) is not None


def test_ui_is_mounted_at_root(detector):
    client = TestClient(create_app(detector, with_ui=True))
    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200
