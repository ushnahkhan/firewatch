import io
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from src.api.model import image_label, load_model
from src.api.schemas import PredictResponse

app = FastAPI(title="FireWatch API")
_model = None


def get_model():
    global _model
    if _model is None:
        _model = load_model()
    return _model


@app.get("/health")
def health():
    return {"status": "ok", "model_version": get_model().version}


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Not a valid image")
    model = get_model()
    start = time.perf_counter()
    detections = model.predict(image)
    ms = (time.perf_counter() - start) * 1000
    return PredictResponse(
        image_label=image_label(detections),
        detections=detections,
        inference_ms=round(ms, 1),
        model_version=model.version,
    )