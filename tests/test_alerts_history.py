import io
import logging

from fastapi.testclient import TestClient
from PIL import Image

from src.api import alerts
from src.api.main import app

client = TestClient(app)


def png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(200, 50, 20)).save(buf, "PNG")
    return buf.getvalue()


def post(model=None):
    url = "/predict" + (f"?model={model}" if model else "")
    return client.post(url, files={"file": ("t.png", png_bytes(), "image/png")})


def det(label, conf):
    return {"label": label, "confidence": conf, "box": [0, 0, 1, 1]}


# --- alert rule -------------------------------------------------------------

def test_should_alert_above_threshold():
    assert alerts.should_alert([det("fire", 0.9)], 0.5) is True


def test_should_not_alert_below_threshold():
    assert alerts.should_alert([det("fire", 0.3)], 0.5) is False


def test_should_not_alert_without_detections():
    assert alerts.should_alert([], 0.5) is False


def test_threshold_read_from_env(monkeypatch):
    monkeypatch.setenv("ALERT_THRESHOLD", "0.95")
    assert alerts.threshold() == 0.95
    assert alerts.should_alert([det("fire", 0.9)]) is False


def test_bad_threshold_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("ALERT_THRESHOLD", "not-a-number")
    assert alerts.threshold() == 0.5


# --- alert behaviour through the API ---------------------------------------

def test_predict_raises_alert_and_logs(caplog):
    with caplog.at_level(logging.WARNING, logger="firewatch.alerts"):
        body = post().json()
    assert body["alerted"] is True
    assert any("ALERT" in r.getMessage() for r in caplog.records)


def test_high_threshold_suppresses_alert(monkeypatch):
    monkeypatch.setenv("ALERT_THRESHOLD", "0.99")
    assert post().json()["alerted"] is False


def test_webhook_called_on_alert(monkeypatch):
    sent = []
    monkeypatch.setattr(alerts, "send_webhook", lambda payload: sent.append(payload))
    post()
    assert len(sent) == 1
    assert sent[0]["label"] == "fire"


def test_webhook_not_called_without_alert(monkeypatch):
    sent = []
    monkeypatch.setenv("ALERT_THRESHOLD", "0.99")
    monkeypatch.setattr(alerts, "send_webhook", lambda payload: sent.append(payload))
    post()
    assert sent == []


# --- model selector ---------------------------------------------------------

def test_models_endpoint_lists_both():
    body = client.get("/models").json()
    assert set(body["models"]) == {"baseline", "detector"}


def test_default_model_is_detector():
    body = post().json()
    assert body["model_name"] == "detector"
    assert body["model_version"] == "stub-0"


def test_baseline_model_selectable():
    body = post("baseline").json()
    assert body["model_name"] == "baseline"
    assert body["model_version"] == "stub-baseline-0"


def test_unknown_model_rejected():
    assert post("resnet").status_code == 400


# --- history ----------------------------------------------------------------

def test_history_starts_empty():
    assert client.get("/api/history").json() == []


def test_history_records_a_prediction():
    post()
    items = client.get("/api/history").json()
    assert len(items) == 1
    item = items[0]
    assert item["model_name"] == "detector"
    assert item["image_label"] == "fire"
    assert item["alerted"] is True
    assert item["filename"] == "t.png"
    assert item["n_detections"] == 1
    assert item["detections"][0]["label"] == "fire"


def test_history_newest_first_and_limit():
    post("detector")
    post("baseline")
    post("detector")
    items = client.get("/api/history?limit=2").json()
    assert len(items) == 2
    assert items[0]["model_name"] == "detector"
    assert items[1]["model_name"] == "baseline"


def test_history_limit_validated():
    assert client.get("/api/history?limit=0").status_code == 422


def test_failed_predict_not_recorded():
    client.post("/predict", files={"file": ("x.txt", b"nope", "text/plain")})
    assert client.get("/api/history").json() == []


def test_history_page_served():
    r = client.get("/history")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "history" in r.text.lower()