import io
import logging
import time
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image

from src.api import alerts, history
from src.api.model import MODEL_NAMES, image_label, load_model
from src.api.schemas import PredictResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

app = FastAPI(title="FireWatch API")
_models: dict = {}
STATIC_DIR = Path(__file__).parent / "static"


def get_model(name: str = "detector"):
    if name not in MODEL_NAMES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{name}'. Choose from {list(MODEL_NAMES)}",
        )
    if name not in _models:
        _models[name] = load_model(name)
    return _models[name]


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/history", response_class=HTMLResponse, include_in_schema=False)
def history_page():
    return (STATIC_DIR / "history.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {"status": "ok", "model_version": get_model().version}


@app.get("/models")
def models():
    return {"models": list(MODEL_NAMES), "default": "detector"}


@app.get("/api/history")
def api_history(limit: int = Query(50, ge=1, le=500)):
    return history.list_records(limit)


@app.post("/predict", response_model=PredictResponse)
async def predict(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    model: str = Query("detector"),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Not a valid image")
    detector = get_model(model)
    start = time.perf_counter()
    detections = detector.predict(image)
    ms = round((time.perf_counter() - start) * 1000, 1)
    label = image_label(detections)
    alerted = alerts.should_alert(detections)
    if alerted:
        payload = {
            "label": label,
            "model": model,
            "model_version": detector.version,
            "filename": file.filename,
            "top_confidence": max(d["confidence"] for d in detections),
            "threshold": alerts.threshold(),
        }
        alerts.log_alert(payload)
        background_tasks.add_task(alerts.send_webhook, payload)
    history.add_record(
        filename=file.filename,
        model_name=model,
        model_version=detector.version,
        image_label=label,
        detections=detections,
        inference_ms=ms,
        alerted=alerted,
    )
    return PredictResponse(
        image_label=label,
        detections=detections,
        inference_ms=ms,
        model_version=detector.version,
        model_name=model,
        alerted=alerted,
    )