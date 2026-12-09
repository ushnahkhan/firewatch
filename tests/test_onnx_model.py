"""ONNX serving path: pre/post-processing in numpy and the loader picking model.onnx.

The onnxruntime session is replaced by a fake that returns a chosen raw output, so these tests
need neither real weights nor onnxruntime.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.api import model

NAMES = {0: "smoke", 1: "fire"}


def yolo_output(rows):
    """rows of (cx, cy, w, h, smoke_score, fire_score) in letterboxed pixels -> (1, 6, N)."""
    arr = np.zeros((1, 6, 8400), dtype=np.float32)
    for i, r in enumerate(rows):
        arr[0, :, i] = r
    return arr


class FakeSession:
    def __init__(self, output, input_name="images"):
        self.output = output
        self.input_name = input_name
        self.inputs = []

    def get_inputs(self):
        return [SimpleNamespace(name=self.input_name)]

    def run(self, _names, feed):
        self.inputs.append(feed[self.input_name])
        return [self.output]


# --- detector post-processing -------------------------------------------------
def test_letterbox_keeps_aspect_and_pads():
    x, scale, pad = model.letterbox(Image.new("RGB", (1280, 640)), 640)
    assert x.shape == (1, 3, 640, 640) and x.dtype == np.float32
    assert scale == 0.5 and pad == (0, 160)
    assert abs(float(x[0, 0, 0, 0]) - 114 / 255) < 1e-6  # grey padding row


def test_decode_maps_box_back_to_original_image():
    # 1280x640 image -> scale 0.5, pad_y 160. A fire box at original (200,100)-(600,300)
    # is at letterboxed (100,210)-(300,310): cx 200, cy 260, w 200, h 100.
    out = model.decode_yolo(yolo_output([(200, 260, 200, 100, 0.01, 0.8)]), NAMES, 0.5, (0, 160), (1280, 640))
    assert len(out) == 1
    assert out[0]["label"] == "fire"
    assert out[0]["confidence"] == pytest.approx(0.8)
    assert out[0]["box"] == pytest.approx([200, 100, 600, 300], abs=1e-3)


def test_decode_drops_low_scores_so_normal_images_get_nothing():
    rows = [(320, 320, 100, 100, 0.10, 0.20), (100, 100, 50, 50, 0.05, 0.24)]
    assert model.decode_yolo(yolo_output(rows), NAMES, 1.0, (0, 0), (640, 640)) == []
    assert model.image_label([]) == "normal"


def test_decode_nms_merges_overlapping_boxes_per_class():
    rows = [
        (320, 320, 100, 100, 0.0, 0.9),   # fire
        (322, 321, 100, 100, 0.0, 0.7),   # same fire, should be suppressed
        (320, 320, 100, 100, 0.6, 0.0),   # smoke at the same spot: other class, kept
        (100, 100, 40, 40, 0.0, 0.5),     # separate fire, kept
    ]
    out = model.decode_yolo(yolo_output(rows), NAMES, 1.0, (0, 0), (640, 640))
    assert [(d["label"], round(d["confidence"], 2)) for d in out] == [("fire", 0.9), ("smoke", 0.6), ("fire", 0.5)]


# --- baseline ------------------------------------------------------------------
def test_classify_normal_returns_no_detection():
    assert model.classify(np.array([[0.1, 0.2, 3.0]]), model.BASELINE_CLASSES, (64, 64)) == []


def test_classify_fire_covers_whole_image():
    out = model.classify(np.array([[4.0, 0.1, 0.2]]), model.BASELINE_CLASSES, (64, 48))
    assert out[0]["label"] == "fire" and out[0]["confidence"] > 0.9
    assert out[0]["box"] == [0.0, 0.0, 64.0, 48.0]


def test_classifier_input_is_normalized_nchw():
    x = model.classifier_input(Image.new("RGB", (300, 200), (124, 116, 104)))
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    assert np.abs(x).max() < 0.05  # those RGB values are the ImageNet mean


# --- loader --------------------------------------------------------------------
def _weights_dir(tmp_path, name, meta):
    d = tmp_path / name
    d.mkdir()
    (d / "model.onnx").write_bytes(b"fake")
    (d / "meta.json").write_text(json.dumps(meta))
    return tmp_path


def test_load_model_prefers_local_onnx(tmp_path, monkeypatch):
    root = _weights_dir(tmp_path, "detector", {"names": {"0": "smoke", "1": "fire"}, "imgsz": 640})
    monkeypatch.setenv("FIREWATCH_WEIGHTS_DIR", str(root))
    monkeypatch.setattr(model, "_ort_session", lambda path: FakeSession(yolo_output([])))
    m = model.load_model("detector")
    assert m.source == "local" and m.version == "local-detector-onnx"
    assert m.predict(Image.new("RGB", (320, 240))) == []


def test_onnx_detector_end_to_end_finds_fire(tmp_path, monkeypatch):
    root = _weights_dir(tmp_path, "detector", {"names": {"0": "smoke", "1": "fire"}, "imgsz": 640})
    monkeypatch.setenv("FIREWATCH_WEIGHTS_DIR", str(root))
    fake = FakeSession(yolo_output([(320, 320, 64, 64, 0.0, 0.88)]))
    monkeypatch.setattr(model, "_ort_session", lambda path: fake)
    out = model.load_model("detector").predict(Image.new("RGB", (640, 640)))
    assert out[0]["label"] == "fire" and out[0]["box"] == pytest.approx([288, 288, 352, 352], abs=1e-3)
    assert fake.inputs[0].shape == (1, 3, 640, 640)


def test_onnx_baseline_loader(tmp_path, monkeypatch):
    root = _weights_dir(tmp_path, "baseline", {"classes": ["fire", "smoke", "normal"], "size": 224})
    monkeypatch.setenv("FIREWATCH_WEIGHTS_DIR", str(root))
    monkeypatch.setattr(model, "_ort_session",
                        lambda path: FakeSession(np.array([[0.0, 0.0, 5.0]], dtype=np.float32), "input"))
    m = model.load_model("baseline")
    assert m.version == "local-baseline-onnx"
    assert m.predict(Image.new("RGB", (100, 100))) == []


def test_require_real_without_any_model_raises(monkeypatch):
    monkeypatch.delenv("FIREWATCH_WEIGHTS_DIR", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("FIREWATCH_REQUIRE_REAL", "1")
    with pytest.raises(RuntimeError, match="no real 'detector' model"):
        model.load_model("detector")


# --- decision thresholds (weak guesses count as normal) ------------------------
def test_detector_drops_boxes_below_serving_threshold(tmp_path, monkeypatch):
    root = _weights_dir(tmp_path, "detector", {"names": {"0": "smoke", "1": "fire"}, "imgsz": 640})
    monkeypatch.setenv("FIREWATCH_WEIGHTS_DIR", str(root))
    # 0.29 fire: above the 0.25 eval threshold, below the 0.40 serving default
    monkeypatch.setattr(model, "_ort_session", lambda path: FakeSession(yolo_output([(320, 320, 64, 64, 0.0, 0.29)])))
    assert model.load_model("detector").predict(Image.new("RGB", (640, 640))) == []
    monkeypatch.setenv("FIREWATCH_CONF_DETECTOR", "0.25")
    assert model.load_model("detector").predict(Image.new("RGB", (640, 640)))[0]["label"] == "fire"


def test_baseline_unsure_guess_is_normal():
    unsure = np.log(np.array([[0.30, 0.51, 0.19]]))  # smoke 0.51, as on a busy street photo
    assert model.classify(unsure, model.BASELINE_CLASSES, (64, 64), min_prob=0.6) == []
    assert model.classify(unsure, model.BASELINE_CLASSES, (64, 64))[0]["label"] == "smoke"


def test_threshold_defaults_and_override(monkeypatch):
    assert model.decision_threshold("detector") == 0.40
    assert model.decision_threshold("baseline") == 0.60
    monkeypatch.setenv("FIREWATCH_CONF_BASELINE", "0.8")
    assert model.decision_threshold("baseline") == 0.8


# --- raw scores behind a "normal" result ----------------------------------------
def test_detector_reports_peak_scores_even_when_image_is_normal(tmp_path, monkeypatch):
    root = _weights_dir(tmp_path, "detector", {"names": {"0": "smoke", "1": "fire"}, "imgsz": 640})
    monkeypatch.setenv("FIREWATCH_WEIGHTS_DIR", str(root))
    rows = [(320, 320, 64, 64, 0.0, 0.29), (100, 100, 40, 40, 0.12, 0.0)]
    monkeypatch.setattr(model, "_ort_session", lambda path: FakeSession(yolo_output(rows)))
    m = model.load_model("detector")
    detections, scores = m.predict_with_scores(Image.new("RGB", (640, 640)))
    assert detections == []  # both below the 0.40 serving threshold
    assert scores == pytest.approx({"smoke": 0.12, "fire": 0.29})
    assert m.threshold == 0.40


def test_baseline_reports_all_class_probabilities():
    probs = model.class_probs(np.log(np.array([[0.30, 0.51, 0.19]])), model.BASELINE_CLASSES)
    assert probs == pytest.approx({"fire": 0.30, "smoke": 0.51, "normal": 0.19})


def test_predict_response_carries_scores_and_threshold(monkeypatch):
    import io

    from fastapi.testclient import TestClient

    from src.api import main

    fake = SimpleNamespace(version="fake-1", source="local", threshold=0.6,
                           predict_with_scores=lambda image: ([], {"fire": 0.2, "smoke": 0.1, "normal": 0.7}))
    monkeypatch.setitem(main._models, "baseline", fake)
    buf = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buf, "PNG")
    r = TestClient(main.app).post("/predict?model=baseline", files={"file": ("x.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["image_label"] == "normal"
    assert body["scores"] == {"fire": 0.2, "smoke": 0.1, "normal": 0.7}
    assert body["threshold"] == 0.6
