from pydantic import BaseModel


class Detection(BaseModel):
    label: str
    confidence: float
    box: list[float]  # x1, y1, x2, y2 in pixels


class PredictResponse(BaseModel):
    image_label: str  # fire | smoke | normal
    detections: list[Detection]
    inference_ms: float
    model_version: str
    model_name: str = "detector"  # baseline | detector
    alerted: bool = False
    # raw score per class before the decision threshold (detector: best region score per class;
    # baseline: softmax probability), so a "normal" result still shows how close it came
    scores: dict[str, float] = {}
    threshold: float | None = None