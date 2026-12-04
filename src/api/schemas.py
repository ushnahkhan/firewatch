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