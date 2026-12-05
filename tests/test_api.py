import io

from fastapi.testclient import TestClient
from PIL import Image

from src.api.main import app

client = TestClient(app)


def make_image_bytes(fmt="PNG"):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(200, 50, 20)).save(buf, fmt)
    return buf.getvalue()


def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "model_version" in body


def test_predict_valid_image():
    r = client.post("/predict", files={"file": ("t.png", make_image_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["image_label"] in {"fire", "smoke", "normal"}
    assert isinstance(body["detections"], list)
    assert body["inference_ms"] >= 0
    for d in body["detections"]:
        assert {"label", "confidence", "box"} <= set(d)
        assert len(d["box"]) == 4


def test_predict_jpeg_also_works():
    r = client.post("/predict", files={"file": ("t.jpg", make_image_bytes("JPEG"), "image/jpeg")})
    assert r.status_code == 200


def test_predict_rejects_non_image():
    r = client.post("/predict", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 400


def test_predict_rejects_empty_file():
    r = client.post("/predict", files={"file": ("e.png", b"", "image/png")})
    assert r.status_code == 400


def test_predict_missing_file_is_422():
    r = client.post("/predict")
    assert r.status_code == 422