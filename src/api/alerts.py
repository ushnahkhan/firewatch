"""Simulated alerting: always a log entry, plus a webhook if ALERT_WEBHOOK_URL is set."""
import json
import logging
import os
import urllib.request

logger = logging.getLogger("firewatch.alerts")
HAZARDS = {"fire", "smoke"}


def threshold() -> float:
    try:
        return float(os.environ.get("ALERT_THRESHOLD", "0.5"))
    except ValueError:
        return 0.5


def should_alert(detections: list[dict], thr: float | None = None) -> bool:
    thr = threshold() if thr is None else thr
    return any(d["label"] in HAZARDS and d["confidence"] >= thr for d in detections)


def log_alert(payload: dict) -> None:
    logger.warning("ALERT %s", json.dumps(payload))


def send_webhook(payload: dict) -> None:
    url = os.environ.get("ALERT_WEBHOOK_URL")
    if not url:
        return
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=3).close()
    except Exception as exc:
        logger.warning("webhook failed: %s", exc)