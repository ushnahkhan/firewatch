"""Model loading for the API.

Interface the rest of the app relies on:
    load_model(name) -> object with .version, .source and .predict(PIL.Image) -> list[dict]
    each dict: {"label": "fire"|"smoke", "confidence": float, "box": [x1,y1,x2,y2]}

Where the weights come from (first match wins):
    1. FIREWATCH_WEIGHTS_DIR/<name>/  (offline: detector/best.pt, baseline/model.pt or model.pth)
    2. the MLflow model registry (needs MLFLOW_TRACKING_URI / USERNAME / PASSWORD):
       firewatch-detector and firewatch-baseline, alias "staging" or else the newest version
    3. placeholder stub models (used by tests and when nothing above is configured)

If 1 or 2 is configured but loading fails, the error is logged and the stub is used, so the
service still starts. Set FIREWATCH_REQUIRE_REAL=1 to fail instead (recommended in production).
/health reports model_source ("local", "mlflow" or "stub") so a silent fallback is visible.
"""
import logging
import os
from pathlib import Path
from types import SimpleNamespace

logger = logging.getLogger("firewatch.model")

CONF = 0.25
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


def _local_weights(name: str):
    root = os.environ.get("FIREWATCH_WEIGHTS_DIR")
    if not root or not (Path(root) / name).is_dir():
        return None
    path = _find(Path(root) / name, _weights_patterns(name))
    if path is None:
        raise FileNotFoundError(f"no weights file for '{name}' under {Path(root) / name}")
    return path, f"local-{name}", "local"


def _mlflow_weights(name: str):
    """Download the registered model's files for `name` and return (weights_path, version, 'mlflow')."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return None
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "30")  # fail fast instead of hanging
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
    import mlflow
    from mlflow import MlflowClient

    client = MlflowClient()
    reg = REGISTERED[name]
    try:
        mv = client.get_model_version_by_alias(reg, "staging")
    except Exception:  # no alias set: fall back to the newest registered version
        versions = client.search_model_versions(f"name='{reg}'")
        if not versions:
            raise RuntimeError(f"no registered versions for '{reg}'")
        mv = max(versions, key=lambda v: int(v.version))
    cache = Path(os.environ.get("FIREWATCH_CACHE", "/tmp/firewatch_models")) / reg / str(mv.version)
    cache.mkdir(parents=True, exist_ok=True)
    folder = mlflow.artifacts.download_artifacts(
        run_id=mv.run_id, artifact_path="registered_model", dst_path=str(cache))
    path = _find(Path(folder), _weights_patterns(name))
    if path is None:
        raise FileNotFoundError(f"no weights file in registered_model of run {mv.run_id}")
    return path, f"{reg}-v{mv.version}", "mlflow"


# ---------------------------------------------------------------- real models
def _build_detector(path: Path, version: str, source: str):
    from ultralytics import YOLO

    yolo = YOLO(str(path))

    def predict(image):
        res = yolo.predict(image, conf=CONF, imgsz=640, verbose=False)[0]
        out = []
        for cls, conf, box in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist()):
            out.append({"label": yolo.names[int(cls)], "confidence": float(conf),
                        "box": [float(v) for v in box]})
        return out

    return SimpleNamespace(version=version, source=source, predict=predict)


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

    def predict(image):
        with torch.no_grad():
            probs = torch.softmax(model(tf(image).unsqueeze(0)), dim=1)[0]
        idx = int(probs.argmax())
        label = BASELINE_CLASSES[idx]
        if label == "normal":
            return []
        w, h = image.size
        return [{"label": label, "confidence": float(probs[idx]), "box": [0.0, 0.0, float(w), float(h)]}]

    return SimpleNamespace(version=version, source=source, predict=predict)


# ---------------------------------------------------------------- public
def load_model(name: str = "detector"):
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown model '{name}'")
    try:
        found = _local_weights(name) or _mlflow_weights(name)
        if found is not None:
            path, version, source = found
            build = _build_detector if name == "detector" else _build_baseline
            model = build(path, version, source)
            logger.info("loaded %s model %s from %s", name, version, source)
            return model
    except Exception:
        if os.environ.get("FIREWATCH_REQUIRE_REAL") == "1":
            raise
        logger.exception("could not load real '%s' model; falling back to the stub", name)
    return _stub(name)
"""Model loading. Lamia replaces load_model() with the MLflow registry loader.

Interface the rest of the app relies on:
    load_model(name) -> object with .version and .predict(PIL.Image) -> list[dict]
    each dict: {"label": "fire"|"smoke", "confidence": float, "box": [x1,y1,x2,y2]}
"""
from PIL import Image

CONF = 0.25
MODEL_NAMES = ("baseline", "detector")


class StubDetector:
    version = "stub-0"

    def predict(self, image: Image.Image) -> list[dict]:
        w, h = image.size
        return [{"label": "fire", "confidence": 0.9,
                 "box": [w * 0.25, h * 0.25, w * 0.75, h * 0.75]}]


class StubBaseline:
    """Classifier stand-in: a classifier has no boxes, so the box is the whole image."""

    version = "stub-baseline-0"

    def predict(self, image: Image.Image) -> list[dict]:
        w, h = image.size
        return [{"label": "smoke", "confidence": 0.7,
                 "box": [0.0, 0.0, float(w), float(h)]}]


def load_model(name: str = "detector"):
    if name == "baseline":
        return StubBaseline()
    return StubDetector()


def image_label(detections: list[dict], conf: float = CONF) -> str:
    """Same rule as Phase 1: fire if any fire box, else smoke, else normal."""
    labels = {d["label"] for d in detections if d["confidence"] >= conf}
    if "fire" in labels:
        return "fire"
    if "smoke" in labels:
        return "smoke"
    return "normal"
