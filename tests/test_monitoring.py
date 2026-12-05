"""Tests for Prometheus metrics, model loading fallbacks and the Evidently drift check + retrain hook."""
import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api import history, model
from src.api.main import app
from src.monitoring import drift

client = TestClient(app)


def png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(200, 50, 20)).save(buf, "PNG")
    return buf.getvalue()


def metric_value(text, prefix):
    """Sum of all samples whose line starts with `prefix` in Prometheus text output."""
    return sum(float(line.rsplit(" ", 1)[1]) for line in text.splitlines() if line.startswith(prefix))


# --- metrics -----------------------------------------------------------------
def test_metrics_endpoint_counts_predictions_and_requests():
    before = client.get("/metrics").text
    client.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")})
    client.post("/predict", files={"file": ("bad.txt", b"not an image", "text/plain")})  # 400
    after = client.get("/metrics").text
    assert 'firewatch_predictions_total{label="fire",model="detector"}' in after
    assert metric_value(after, "firewatch_predictions_total") == metric_value(before, "firewatch_predictions_total") + 1
    assert metric_value(after, 'firewatch_requests_total{method="POST",path="/predict",status="400"}') >= 1
    assert "firewatch_request_latency_seconds_bucket" in after
    assert "firewatch_inference_seconds_bucket" in after


def test_health_reports_model_source():
    body = client.get("/health").json()
    assert body["model_source"] == "stub"
    assert 'firewatch_model_info{model="detector"' in client.get("/metrics").text


# --- model loading -----------------------------------------------------------
def test_load_model_defaults_to_stub():
    assert model.load_model("detector").source == "stub"
    assert model.load_model("baseline").version == "stub-baseline-0"


def test_load_model_falls_back_to_stub_when_weights_missing(tmp_path, monkeypatch):
    (tmp_path / "detector").mkdir()  # directory exists but holds no best.pt
    monkeypatch.setenv("FIREWATCH_WEIGHTS_DIR", str(tmp_path))
    assert model.load_model("detector").source == "stub"


def test_load_model_require_real_raises(tmp_path, monkeypatch):
    (tmp_path / "detector").mkdir()
    monkeypatch.setenv("FIREWATCH_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setenv("FIREWATCH_REQUIRE_REAL", "1")
    with pytest.raises(FileNotFoundError):
        model.load_model("detector")


# --- drift -------------------------------------------------------------------
def add(label, conf, ms, n=1):
    history.add_record(filename="x.png", model_name="detector", model_version="t", image_label=label,
                       detections=[{"label": label, "confidence": conf, "box": [0, 0, 1, 1]}] * n,
                       inference_ms=ms, alerted=False)


def fill(n_ref, n_cur, shifted):
    for i in range(n_ref):  # reference: mostly confident fires
        add("fire", 0.80 + (i % 10) / 100, 90 + i % 7)
    for i in range(n_cur):
        if shifted:  # current: mostly low-confidence smoke, more boxes, slower
            add("smoke", 0.30 + (i % 10) / 100, 160 + i % 9, n=3)
        else:
            add("fire", 0.80 + (i % 10) / 100, 90 + i % 7)


def test_drift_insufficient_data(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFT_REPORT_DIR", str(tmp_path))
    fill(5, 5, shifted=False)
    out = drift.run_check(window=20)
    assert out["status"] == "insufficient_data"


def test_drift_detected_writes_report_and_triggers_hook(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFT_REPORT_DIR", str(tmp_path))
    fill(30, 30, shifted=True)
    out = drift.check_and_trigger(trigger=True, window=30)
    assert out["status"] == "ok" and out["drift_detected"] is True
    assert "top_confidence" in out["drifted_columns"]
    assert (tmp_path / "latest.html").stat().st_size > 1000
    flag = json.loads((tmp_path / "retrain_requested.json").read_text())
    assert flag["drift_detected"] is True
    assert out["retraining"]["github_dispatch"].startswith("skipped")


def test_no_drift_when_distribution_is_stable(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFT_REPORT_DIR", str(tmp_path))
    fill(30, 30, shifted=False)
    out = drift.check_and_trigger(trigger=True, window=30)
    assert out["drift_detected"] is False
    assert not (tmp_path / "retrain_requested.json").exists()


def test_retrain_hook_sends_github_dispatch(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFT_REPORT_DIR", str(tmp_path))
    monkeypatch.setenv("GITHUB_TOKEN", "tkn")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    sent = {}

    class Resp:
        status = 204
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout=0):
        sent["url"], sent["body"] = req.full_url, json.loads(req.data)
        return Resp()

    monkeypatch.setattr(drift.urllib.request, "urlopen", fake_urlopen)
    result = drift.trigger_retraining({"drifted_columns": ["top_confidence"], "drift_share": 0.75,
                                       "checked_at": "now"})
    assert sent["url"] == "https://api.github.com/repos/owner/repo/dispatches"
    assert sent["body"]["event_type"] == "drift-detected"
    assert result["github_dispatch"] == "sent (HTTP 204)"


def test_drift_endpoint_and_report_page(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFT_REPORT_DIR", str(tmp_path))
    assert client.get("/drift/report").status_code == 404
    fill(30, 30, shifted=True)
    monkeypatch.setenv("DRIFT_WINDOW", "30")
    body = client.get("/drift").json()
    assert body["drift_detected"] is True
    assert client.get("/drift/report").status_code == 200
    assert "firewatch_drift_detected 1.0" in client.get("/metrics").text
