from detector.config import Settings
from detector.draw import annotate


def test_boxes_are_normalised_sorted_and_cleaned(detector, image):
    result = detector.detect(image, threshold=0.4)

    assert [d.label for d in result.detections] == ["clothing", "book", "furniture"]  # zero-width box dropped
    assert [d.confidence for d in result.detections] == sorted((d.confidence for d in result.detections), reverse=True)
    for det in result.detections:
        b = det.box
        assert 0 <= b.x_center - b.width / 2 and b.x_center + b.width / 2 <= 1 + 1e-6
        assert 0 <= b.y_center - b.height / 2 and b.y_center + b.height / 2 <= 1 + 1e-6

    first = result.detections[0].box
    assert round(first.x_center, 3) == 0.25 and round(first.width, 3) == 0.30


def test_threshold_is_forwarded(detector, backend, image):
    # above 0.6: clothing (0.91) and the zero-width box (0.80), which is dropped
    assert len(detector.detect(image, threshold=0.6).detections) == 1
    assert backend.calls[-1] == 0.6


def test_default_threshold_comes_from_settings(backend, image):
    from detector.model import Detector

    Detector(Settings(threshold=0.5), backend=backend).detect(image)
    assert backend.calls[-1] == 0.5


def test_crops_only_when_requested(detector, image):
    assert detector.detect(image).detections[0].crop_base64 is None
    assert detector.detect(image, return_crops=True).detections[0].crop_base64


def test_annotate_keeps_size(detector, image):
    out = annotate(image, detector.detect(image))
    assert out.size == image.size
    assert out.tobytes() != image.tobytes()


def test_settings_mode(tmp_path, monkeypatch):
    assert Settings().mode == "coco"
    assert Settings(hf_model_repo="user/repo").mode == "huggingface"
    weights = tmp_path / "w.pth"
    weights.write_bytes(b"x")
    assert Settings(weights_path=weights).mode == "local"
    assert Settings(weights_path=tmp_path / "missing.pth").mode == "coco"

    monkeypatch.setenv("CLASS_NAMES", "a, b")
    monkeypatch.setenv("DETECTION_THRESHOLD", "0.3")
    env = Settings.from_env()
    assert env.class_names == ("a", "b") and env.threshold == 0.3
