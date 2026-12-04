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