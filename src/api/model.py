"""Model loading for the API.

Interface the rest of the app relies on:
    load_model(name) -> object with .version, .source and .predict(PIL.Image) -> list[dict].
    Real models also have .threshold and .predict_with_scores(image) -> (detections, scores), where
    scores holds each class's raw score before the decision threshold (shown for "normal" results).
    each dict: {"label": "fire"|"smoke", "confidence": float, "box": [x1,y1,x2,y2]}

Where the weights come from (first match wins):
    1. FIREWATCH_WEIGHTS_DIR/<name>/  (offline: model.onnx, else detector/best.pt or
       baseline/model.pt / model.pth)
    2. the MLflow model registry (needs MLFLOW_TRACKING_URI / USERNAME / PASSWORD):
       firewatch-detector and firewatch-baseline, alias "staging" or else the newest version.
       The run's onnx/ artifacts (written by src.tracking.export_onnx) are preferred; the
       registered_model/ torch weights are only used when torch is installed.
    3. placeholder stub models (used by tests and when nothing above is configured)

The ONNX path needs only onnxruntime + numpy, so the serving image fits in 512 MB of RAM.

If 1 or 2 is configured but loading fails, the error is logged and the stub is used, so the
service still starts. Set FIREWATCH_REQUIRE_REAL=1 to fail instead (recommended in production).
/health reports model_source ("local", "mlflow" or "stub") so a silent fallback is visible.
"""
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

logger = logging.getLogger("firewatch.model")

CONF = 0.25  # box threshold used in the offline evaluation (params.yaml detector.conf)
IOU = 0.45
# Serving decision thresholds: weaker outputs count as "normal". Higher than CONF because a
# false fire alarm on everyday photos costs more here than in the benchmark; override with
# FIREWATCH_CONF_DETECTOR / FIREWATCH_CONF_BASELINE (0..1).
DEFAULT_THRESHOLDS = {"detector": 0.40, "baseline": 0.60}


def decision_threshold(name: str) -> float:
    raw = os.environ.get(f"FIREWATCH_CONF_{name.upper()}")
    return float(raw) if raw else DEFAULT_THRESHOLDS[name]
MODEL_NAMES = ("baseline", "detector")
REGISTERED = {"baseline": "firewatch-baseline", "detector": "firewatch-detector"}
BASELINE_CLASSES = ["fire", "smoke", "normal"]  # index order of the Phase 1 classifier
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- stubs
def _stub(name: str):
    if name == "baseline":
        def predict(image):
            w, h = image.size
            return [{"label": "smoke", "confidence": 0.7, "box": [0.0, 0.0, float(w), float(h)]}]
        return SimpleNamespace(version="stub-baseline-0", source="stub", predict=predict)

    def predict(image):
        w, h = image.size
        return [{"label": "fire", "confidence": 0.9, "box": [w * 0.25, h * 0.25, w * 0.75, h * 0.75]}]
    return SimpleNamespace(version="stub-0", source="stub", predict=predict)


# ---------------------------------------------------------------- weights
def _find(root: Path, patterns: list[str]) -> Path | None:
    for pat in patterns:
        hits = sorted(root.rglob(pat))
        if hits:
            return hits[0]
    return None


def _weights_patterns(name: str) -> list[str]:
    return ["best.pt"] if name == "detector" else ["model.pth", "model.pt"]


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _local_weights(name: str):
    root = os.environ.get("FIREWATCH_WEIGHTS_DIR")
    if not root or not (Path(root) / name).is_dir():
        return None
    folder = Path(root) / name
    path = _find(folder, ["model.onnx"]) or _find(folder, _weights_patterns(name))
    if path is None:
        raise FileNotFoundError(f"no weights file for '{name}' under {folder}")
    return path, f"local-{name}" + ("-onnx" if path.suffix == ".onnx" else ""), "local"


def resolve_version(client, reg: str):
    """The registered version to serve: alias 'staging', else the newest version."""
    try:
        return client.get_model_version_by_alias(reg, "staging")
    except Exception:  # no alias set: fall back to the newest registered version
        versions = client.search_model_versions(f"name='{reg}'")
        if not versions:
            raise RuntimeError(f"no registered versions for '{reg}'")
        return max(versions, key=lambda v: int(v.version))


def _mlflow_weights(name: str):
    """Download the registered model's files for `name` and return (weights_path, version, 'mlflow').

    Prefers the run's onnx/ artifacts; falls back to registered_model/ (torch) if torch is installed."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return None
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "30")  # fail fast instead of hanging
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
    import mlflow
    from mlflow import MlflowClient

    client = MlflowClient()
    reg = REGISTERED[name]
    mv = resolve_version(client, reg)
    cache = Path(os.environ.get("FIREWATCH_CACHE", "/tmp/firewatch_models")) / reg / str(mv.version)
    cache.mkdir(parents=True, exist_ok=True)
    try:
        folder = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="onnx", dst_path=str(cache))
        path = _find(Path(folder), ["model.onnx"])
        if path is not None:
            return path, f"{reg}-v{mv.version}-onnx", "mlflow"
    except Exception as exc:
        if not _torch_available():
            raise RuntimeError(f"no onnx/ artifacts in run {mv.run_id} of '{reg}' and torch is not "
                               "installed; run `python -m src.tracking.export_onnx` first") from exc
        logger.warning("no onnx/ artifacts for %s v%s; trying the torch weights", reg, mv.version)
    folder = mlflow.artifacts.download_artifacts(
        run_id=mv.run_id, artifact_path="registered_model", dst_path=str(cache))
    path = _find(Path(folder), _weights_patterns(name))
    if path is None:
        raise FileNotFoundError(f"no weights file in registered_model of run {mv.run_id}")
    return path, f"{reg}-v{mv.version}", "mlflow"


# ---------------------------------------------------------------- real models
def _served(version: str, source: str, predict_with_scores, threshold: float):
    """Model object: predict() for detections only, predict_with_scores() for (detections, scores)."""
    return SimpleNamespace(version=version, source=source, threshold=threshold,
                           predict=lambda image: predict_with_scores(image)[0],
                           predict_with_scores=predict_with_scores)


def _build_detector(path: Path, version: str, source: str):
    from ultralytics import YOLO

    yolo = YOLO(str(path))
    min_conf = decision_threshold("detector")

    def predict_with_scores(image):
        res = yolo.predict(image, conf=0.001, imgsz=640, verbose=False)[0]
        out, peaks = [], {name: 0.0 for name in yolo.names.values()}
        for cls, conf, box in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist()):
            label = yolo.names[int(cls)]
            peaks[label] = max(peaks[label], float(conf))
            if conf >= min_conf:
                out.append({"label": label, "confidence": float(conf), "box": [float(v) for v in box]})
        return out, peaks

    return _served(version, source, predict_with_scores, min_conf)


def _build_baseline(path: Path, version: str, source: str):
    import torch
    from torchvision import transforms

    # the registered file is a whole pickled MobileNetV3 saved by our own register script
    model = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(model, dict):  # plain state_dict (models/baseline/model.pt)
        from torchvision.models import mobilenet_v3_small
        net = mobilenet_v3_small(weights=None)
        net.classifier[3] = torch.nn.Linear(net.classifier[3].in_features, len(BASELINE_CLASSES))
        net.load_state_dict(model)
        model = net
    model.eval()
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    min_prob = decision_threshold("baseline")

    def predict_with_scores(image):
        with torch.no_grad():
            logits = model(tf(image).unsqueeze(0)).numpy()
        return (classify(logits, BASELINE_CLASSES, image.size, min_prob),
                class_probs(logits, BASELINE_CLASSES))

    return _served(version, source, predict_with_scores, min_prob)


# ---------------------------------------------------------------- ONNX models (no torch)
def _ort_session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get("FIREWATCH_THREADS", "1"))
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _read_meta(path: Path) -> dict:
    meta = path.parent / "meta.json"
    return json.loads(meta.read_text()) if meta.exists() else {}


def letterbox(image, size: int):
    """Resize keeping aspect ratio and pad to size x size with grey (as Ultralytics does).
    Returns (NCHW float32 in [0,1], scale, (pad_x, pad_y))."""
    from PIL import Image

    w, h = image.size
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(image.convert("RGB").resize((nw, nh), Image.BILINEAR), (pad_x, pad_y))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return x, scale, (pad_x, pad_y)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float = IOU) -> list[int]:
    """Greedy non-maximum suppression on xyxy boxes; returns kept indices, best first."""
    order = scores.argsort()[::-1]
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        overlap = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[overlap <= iou]
    return keep


def decode_yolo(output: np.ndarray, names: dict, scale: float, pad: tuple, image_size: tuple,
                conf: float = CONF, iou: float = IOU) -> list[dict]:
    """YOLOv8 ONNX output (1, 4 + nc, N) with cx,cy,w,h in letterboxed pixels -> detection dicts
    in original image pixels (per-class NMS)."""
    pred = output[0].T  # (N, 4 + nc)
    cls_scores = pred[:, 4:]
    cls = cls_scores.argmax(1)
    score = cls_scores.max(1)
    mask = score >= conf
    if not mask.any():
        return []
    pred, cls, score = pred[mask], cls[mask], score[mask]
    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad[0]) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad[1]) / scale
    w, h = image_size
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    out = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        for k in nms(boxes[idx], score[idx], iou):
            j = idx[k]
            out.append({"label": names[int(c)], "confidence": float(score[j]),
                        "box": [float(v) for v in boxes[j]]})
    return sorted(out, key=lambda d: d["confidence"], reverse=True)


def class_peaks(output: np.ndarray, names: dict) -> dict:
    """Highest score each class reaches anywhere in the image, before any threshold."""
    cls_scores = output[0].T[:, 4:]
    return {names[i]: float(cls_scores[:, i].max()) for i in range(cls_scores.shape[1])}


def _build_detector_onnx(path: Path, version: str, source: str):
    meta = _read_meta(path)
    names = {int(k): v for k, v in meta.get("names", {"0": "smoke", "1": "fire"}).items()}
    size = int(meta.get("imgsz", 640))
    conf = decision_threshold("detector")
    sess = _ort_session(path)
    input_name = sess.get_inputs()[0].name

    def predict_with_scores(image):
        x, scale, pad = letterbox(image, size)
        output = sess.run(None, {input_name: x})[0]
        return decode_yolo(output, names, scale, pad, image.size, conf=conf), class_peaks(output, names)

    return _served(version, source, predict_with_scores, conf)


def classifier_input(image, size: int = 224, mean=MEAN, std=STD) -> np.ndarray:
    from PIL import Image

    x = np.asarray(image.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    x = (x - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def class_probs(logits: np.ndarray, classes: list[str]) -> dict:
    """Softmax probability of every class."""
    z = logits.reshape(-1).astype(np.float64)
    probs = np.exp(z - z.max())
    probs /= probs.sum()
    return {c: float(p) for c, p in zip(classes, probs)}


def classify(logits: np.ndarray, classes: list[str], image_size: tuple, min_prob: float = 0.0) -> list[dict]:
    """Softmax + argmax; "normal", or a fire/smoke guess below min_prob, gives no detection."""
    probs = np.array(list(class_probs(logits, classes).values()))
    idx = int(probs.argmax())
    if classes[idx] == "normal" or probs[idx] < min_prob:
        return []
    w, h = image_size
    return [{"label": classes[idx], "confidence": float(probs[idx]), "box": [0.0, 0.0, float(w), float(h)]}]


def _build_baseline_onnx(path: Path, version: str, source: str):
    meta = _read_meta(path)
    classes = meta.get("classes", BASELINE_CLASSES)
    size = int(meta.get("size", 224))
    mean, std = tuple(meta.get("mean", MEAN)), tuple(meta.get("std", STD))
    min_prob = decision_threshold("baseline")
    sess = _ort_session(path)
    input_name = sess.get_inputs()[0].name

    def predict_with_scores(image):
        logits = sess.run(None, {input_name: classifier_input(image, size, mean, std)})[0]
        return classify(logits, classes, image.size, min_prob), class_probs(logits, classes)

    return _served(version, source, predict_with_scores, min_prob)


# ---------------------------------------------------------------- public
def load_model(name: str = "detector"):
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown model '{name}'")
    try:
        found = _local_weights(name) or _mlflow_weights(name)
        if found is not None:
            path, version, source = found
            if path.suffix == ".onnx":
                build = _build_detector_onnx if name == "detector" else _build_baseline_onnx
            else:
                build = _build_detector if name == "detector" else _build_baseline
            model = build(path, version, source)
            logger.info("loaded %s model %s from %s", name, version, source)
            return model
    except Exception:
        if os.environ.get("FIREWATCH_REQUIRE_REAL") == "1":
            raise
        logger.exception("could not load real '%s' model; falling back to the stub", name)
    if os.environ.get("FIREWATCH_REQUIRE_REAL") == "1":
        raise RuntimeError(f"no real '{name}' model configured (set MLFLOW_TRACKING_URI or "
                           "FIREWATCH_WEIGHTS_DIR) and FIREWATCH_REQUIRE_REAL=1")
    logger.warning("serving the PLACEHOLDER '%s' model: its outputs are fixed, not real predictions", name)
    return _stub(name)


def image_label(detections: list[dict], conf: float = CONF) -> str:
    """Same rule as Phase 1: fire if any fire box, else smoke, else normal."""
    labels = {d["label"] for d in detections if d["confidence"] >= conf}
    if "fire" in labels:
        return "fire"
    if "smoke" in labels:
        return "smoke"
    return "normal"
