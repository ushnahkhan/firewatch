"""Prometheus metrics for the FireWatch API (scraped from GET /metrics).

Service health: request count (with status code, so error rate = 5xx / all) and latency.
Model health: predictions per label, alerts, inference time, confidence distribution, and the
latest drift result. Plain module-level collectors; no classes of our own.
"""
import time

from prometheus_client import (CONTENT_TYPE_LATEST, Counter, Gauge, Histogram,
                               generate_latest)

REQUESTS = Counter("firewatch_requests_total", "HTTP requests", ["method", "path", "status"])
LATENCY = Histogram("firewatch_request_latency_seconds", "HTTP request latency", ["path"],
                    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))
PREDICTIONS = Counter("firewatch_predictions_total", "Predictions by model and image label",
                      ["model", "label"])
ALERTS = Counter("firewatch_alerts_total", "Alerts raised", ["model"])
INFERENCE = Histogram("firewatch_inference_seconds", "Model inference time", ["model"],
                      buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1, 2, 5))
CONFIDENCE = Histogram("firewatch_prediction_confidence", "Top detection confidence (0 = none)",
                       ["model"], buckets=(0.0, 0.1, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
MODEL_INFO = Gauge("firewatch_model_info", "Loaded model (value is always 1)",
                   ["model", "version", "source"])
DRIFT_DETECTED = Gauge("firewatch_drift_detected", "1 if the last drift check found drift")
DRIFT_SHARE = Gauge("firewatch_drift_share", "Share of monitored columns that drifted")


def record_request(method: str, path: str, status: int, seconds: float) -> None:
    REQUESTS.labels(method, path, str(status)).inc()
    LATENCY.labels(path).observe(seconds)


def record_prediction(model: str, label: str, confidence: float, seconds: float, alerted: bool) -> None:
    PREDICTIONS.labels(model, label).inc()
    INFERENCE.labels(model).observe(seconds)
    CONFIDENCE.labels(model).observe(confidence)
    if alerted:
        ALERTS.labels(model).inc()


def record_model(name: str, version: str, source: str) -> None:
    MODEL_INFO.labels(name, version, source).set(1)


def record_drift(summary: dict) -> None:
    if "drift_detected" in summary:
        DRIFT_DETECTED.set(1 if summary["drift_detected"] else 0)
        DRIFT_SHARE.set(summary.get("drift_share", 0.0))


def render() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST


def now() -> float:
    return time.perf_counter()
