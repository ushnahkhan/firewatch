"""Model loading. Lamia replaces load_model() with the MLflow registry loader."""
from PIL import Image

CONF = 0.25


class StubDetector:
    version = "stub-0"

    def predict(self, image: Image.Image) -> list[dict]:
        w, h = image.size
        return [{"label": "fire", "confidence": 0.9,
                 "box": [w * 0.25, h * 0.25, w * 0.75, h * 0.75]}]


def load_model():
    return StubDetector()


def image_label(detections: list[dict], conf: float = CONF) -> str:
    """Same rule as Phase 1: fire if any fire box, else smoke, else normal."""
    labels = {d["label"] for d in detections if d["confidence"] >= conf}
    if "fire" in labels:
        return "fire"
    if "smoke" in labels:
        return "smoke"
    return "normal"