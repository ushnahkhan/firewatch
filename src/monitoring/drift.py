"""Prediction/data drift check with Evidently, plus the retraining hook.

What is compared (both come from the detection history the API already stores):
    top_confidence, n_detections, inference_ms (numerical) and image_label (categorical)
  reference = a CSV with the same columns (--reference / DRIFT_REFERENCE_CSV, e.g. exported
              from validation predictions), or else the OLDEST `window` predictions
  current   = the NEWEST `window` predictions
Drift is declared when at least half of the columns drift (Evidently DataDriftPreset defaults:
K-S test for numbers, chi-square for labels, p < 0.05 per column).

When drift is found and trigger is on, the retraining hook runs:
  1. writes retrain_requested.json next to the report (a flag a pipeline can poll),
  2. logs a WARNING,
  3. if GITHUB_TOKEN and GITHUB_REPOSITORY are set, sends a repository_dispatch event
     "drift-detected", which starts .github/workflows/retrain.yml.

Usage:
  python -m src.monitoring.drift                 # one check, writes the HTML report + JSON
  python -m src.monitoring.drift --trigger       # also run the retraining hook on drift
  python -m src.monitoring.drift --loop 3600     # repeat every hour (docker compose service)
"""
import argparse
import json
import logging
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from src.api import history

logger = logging.getLogger("firewatch.drift")
COLUMNS = ["top_confidence", "n_detections", "inference_ms", "image_label"]
NUMERICAL = ["top_confidence", "n_detections", "inference_ms"]
CATEGORICAL = ["image_label"]


def report_dir() -> Path:
    path = Path(os.environ.get("DRIFT_REPORT_DIR", "reports/drift"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def window_size() -> int:
    try:
        return max(5, int(os.environ.get("DRIFT_WINDOW", "50")))
    except ValueError:
        return 50


def load_frames(window: int, reference_csv: str | None = None):
    """Return (reference_df, current_df), or None when there is not enough history yet."""
    import pandas as pd

    rows = history.list_records(10000)  # newest first
    df = pd.DataFrame(rows, columns=["id"] + COLUMNS) if rows else pd.DataFrame(columns=["id"] + COLUMNS)
    df = df.sort_values("id")[COLUMNS].reset_index(drop=True)
    if reference_csv:
        if len(df) < window:
            return None
        return pd.read_csv(reference_csv)[COLUMNS], df.tail(window).reset_index(drop=True)
    if len(df) < 2 * window:
        return None
    return df.head(window).reset_index(drop=True), df.tail(window).reset_index(drop=True)


def run_check(window: int | None = None, reference_csv: str | None = None) -> dict:
    """Run the drift check; always returns a JSON-able summary (also saved as latest.json)."""
    window = window or window_size()
    reference_csv = reference_csv or os.environ.get("DRIFT_REFERENCE_CSV") or None
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    frames = load_frames(window, reference_csv)
    if frames is None:
        summary = {"status": "insufficient_data", "checked_at": now, "window": window,
                   "message": f"need at least {window if reference_csv else 2 * window} predictions"}
        (report_dir() / "latest.json").write_text(json.dumps(summary, indent=2))
        return summary
    ref, cur = frames

    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL)
    snapshot = Report([DataDriftPreset()]).run(
        Dataset.from_pandas(cur, data_definition=definition),
        Dataset.from_pandas(ref, data_definition=definition))
    p_values, share = {}, 0.0
    for metric in snapshot.dict()["metrics"]:
        cfg, value = metric.get("config", {}), metric.get("value")
        if cfg.get("column"):
            p_values[cfg["column"]] = value
        elif isinstance(value, dict) and "share" in value:
            share = float(value["share"])
    drifted = [c for c, p in p_values.items() if p < 0.05]
    html = report_dir() / "latest.html"
    snapshot.save_html(str(html))
    summary = {
        "status": "ok", "checked_at": now, "window": window,
        "reference": reference_csv or "oldest predictions in history",
        "n_reference": len(ref), "n_current": len(cur),
        "drift_detected": share >= 0.5, "drift_share": share,
        "drifted_columns": drifted, "p_values": p_values, "report": str(html),
    }
    (report_dir() / "latest.json").write_text(json.dumps(summary, indent=2))
    logger.info("drift check: detected=%s share=%.2f drifted=%s",
                summary["drift_detected"], share, drifted)
    return summary


def trigger_retraining(summary: dict) -> dict:
    """Retraining hook: flag file + log line + optional GitHub repository_dispatch."""
    flag = report_dir() / "retrain_requested.json"
    flag.write_text(json.dumps(summary, indent=2))
    logger.warning("RETRAIN requested: drift in %s (flag file %s)", summary.get("drifted_columns"), flag)
    result = {"flag_file": str(flag), "github_dispatch": "skipped (GITHUB_TOKEN / GITHUB_REPOSITORY not set)"}
    token, repo = os.environ.get("GITHUB_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
    if token and repo:
        body = {"event_type": "drift-detected",
                "client_payload": {k: summary[k] for k in ("checked_at", "drift_share", "drifted_columns")}}
        req = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/dispatches", data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                     "Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                result["github_dispatch"] = f"sent (HTTP {resp.status})"
        except Exception as exc:
            result["github_dispatch"] = f"failed: {exc}"
            logger.warning("retrain dispatch failed: %s", exc)
    return result


def check_and_trigger(trigger: bool = False, **kwargs) -> dict:
    summary = run_check(**kwargs)
    if trigger and summary.get("drift_detected"):
        summary["retraining"] = trigger_retraining(summary)
    return summary


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--reference", default=None, help="CSV with the same columns as the reference")
    ap.add_argument("--trigger", action="store_true", help="run the retraining hook when drift is found")
    ap.add_argument("--loop", type=int, default=0, help="repeat every N seconds")
    args = ap.parse_args()
    while True:
        summary = check_and_trigger(args.trigger, window=args.window, reference_csv=args.reference)
        print(json.dumps({k: v for k, v in summary.items() if k != "p_values"}, indent=2), flush=True)
        if not args.loop:
            break
        time.sleep(args.loop)


if __name__ == "__main__":
    main()
