import asyncio
import io
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image

from src.api import alerts, history, metrics
from src.api.model import MODEL_NAMES, image_label, load_model
from src.api.schemas import PredictResponse
from src.monitoring import drift

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

_models: dict = {}
STATIC_DIR = Path(__file__).parent / "static"
logger = logging.getLogger("firewatch.api")


async def drift_loop(interval: int):
    """Background drift check every `interval` seconds; updates the Prometheus gauges and, with
    DRIFT_AUTO_TRIGGER=1, runs the retraining hook when drift is found."""
    while True:
        await asyncio.sleep(interval)
        try:
            summary = await run_in_threadpool(drift.check_and_trigger, os.environ.get("DRIFT_AUTO_TRIGGER") == "1")
            metrics.record_drift(summary)
        except Exception:
            logger.exception("scheduled drift check failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load both models once at startup (so the first request is fast and load errors show in the
    logs) and start the periodic drift check when DRIFT_INTERVAL_SECONDS > 0.
    With FIREWATCH_REQUIRE_REAL=1 a model that cannot be loaded stops the startup, so a deploy
    without real weights fails visibly instead of serving placeholder predictions."""
    for name in MODEL_NAMES:
        try:
            get_model(name)
        except Exception:
            logger.exception("startup: could not load model %s", name)
            if os.environ.get("FIREWATCH_REQUIRE_REAL") == "1":
                raise
    task = None
    interval = int(os.environ.get("DRIFT_INTERVAL_SECONDS", "0") or 0)
    if interval > 0:
        task = asyncio.create_task(drift_loop(interval))
    yield
    if task:
        task.cancel()


app = FastAPI(title="FireWatch API", lifespan=lifespan)


@app.middleware("http")
async def track_requests(request: Request, call_next):
    """Count every request (by route template, status) and observe its latency."""
    start = metrics.now()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = route.path if route else "unmatched"
        if path != "/metrics":
            metrics.record_request(request.method, path, status, metrics.now() - start)


def get_model(name: str = "detector"):
    if name not in MODEL_NAMES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{name}'. Choose from {list(MODEL_NAMES)}",
        )
    if name not in _models:
        _models[name] = load_model(name)
        metrics.record_model(name, _models[name].version, _models[name].source)
    return _models[name]


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/history", response_class=HTMLResponse, include_in_schema=False)
def history_page():
    return (STATIC_DIR / "history.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    model = get_model()
    return {"status": "ok", "model_version": model.version, "model_source": model.source}


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics():
    body, content_type = metrics.render()
    return Response(body, media_type=content_type)


@app.get("/drift")
async def drift_check(trigger: bool = False):
    """Run the Evidently drift check on the stored history. trigger=true also runs the retraining hook."""
    try:
        summary = await run_in_threadpool(drift.check_and_trigger, trigger)
    except ImportError:
        raise HTTPException(status_code=503, detail="evidently is not installed in this image")
    metrics.record_drift(summary)
    return summary


@app.get("/drift/report", response_class=HTMLResponse, include_in_schema=False)
def drift_report():
    path = drift.report_dir() / "latest.html"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No drift report yet. Call GET /drift first.")
    return FileResponse(path, media_type="text/html")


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
    with_scores = getattr(detector, "predict_with_scores", None)
    if with_scores:
        detections, scores = await run_in_threadpool(with_scores, image)
    else:  # placeholder models: no raw scores, report the detections' own confidences
        detections = await run_in_threadpool(detector.predict, image)
        scores = {}
        for d in detections:
            scores[d["label"]] = max(scores.get(d["label"], 0.0), d["confidence"])
    seconds = time.perf_counter() - start
    ms = round(seconds * 1000, 1)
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
    metrics.record_prediction(model, label, max((d["confidence"] for d in detections), default=0.0),
                              seconds, alerted)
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
        scores={k: round(float(v), 4) for k, v in scores.items()},
        threshold=getattr(detector, "threshold", None),
    )