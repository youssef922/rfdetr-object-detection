import pytest
from fastapi.testclient import TestClient

from detector.api import create_app


@pytest.fixture
def client(detector):
    return TestClient(create_app(detector, with_ui=False))


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["classes"] == ["clothing", "book", "furniture", "other"]


def test_detect_base64(client, image_b64):
    response = client.post("/api/detect", json={"image_base64": image_b64, "threshold": 0.4})
    assert response.status_code == 200
    body = response.json()
    assert body["image_width"] == 640 and body["image_height"] == 480
    assert [d["label"] for d in body["detections"]] == ["clothing", "book", "furniture"]


def test_detect_data_uri_and_crops(client, image_b64):
    response = client.post(
        "/api/detect", json={"image_base64": f"data:image/jpeg;base64,{image_b64}", "return_crops": True}
    )
    assert response.status_code == 200
    assert response.json()["detections"][0]["crop_base64"]


def test_detect_upload(client, image_bytes):
    response = client.post(
        "/api/detect/upload", files={"file": ("a.jpg", image_bytes, "image/jpeg")}, data={"threshold": "0.6"}
    )
    assert response.status_code == 200
    assert len(response.json()["detections"]) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"image_base64": "abc", "image_url": "https://example.com/a.jpg"},
        {"image_base64": "not base64 !!"},
        {"image_base64": "aGVsbG8="},  # valid base64, not an image
        {"image_url": "http://127.0.0.1/private.jpg"},
        {"image_url": "file:///etc/passwd"},
    ],
)
def test_bad_inputs_are_rejected(client, payload):
    assert client.post("/api/detect", json=payload).status_code == 422


def test_upload_rejects_non_image(client):
    response = client.post("/api/detect/upload", files={"file": ("a.txt", b"hello", "text/plain")})
    assert response.status_code == 422


def test_openapi_lists_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/api/detect", "/api/detect/upload"} <= set(paths)


def test_warm_up_loads_the_model_at_startup(detector, monkeypatch):
    import time

    monkeypatch.setenv("DETECTOR_WARMUP", "1")
    with TestClient(create_app(detector, with_ui=False)) as client:
        for _ in range(50):
            if detector.backend.calls:
                break
            time.sleep(0.02)
        assert detector.backend.calls, "warm-up should run one prediction at startup"
        assert client.get("/health").json()["model_loaded"] is True
