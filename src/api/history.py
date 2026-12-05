"""Detection history stored in SQLite. Path comes from FIREWATCH_DB at call time."""
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    filename TEXT,
    model_name TEXT NOT NULL,
    model_version TEXT,
    image_label TEXT NOT NULL,
    top_confidence REAL NOT NULL,
    n_detections INTEGER NOT NULL,
    inference_ms REAL,
    alerted INTEGER NOT NULL DEFAULT 0,
    detections_json TEXT NOT NULL
)
"""


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(os.environ.get("FIREWATCH_DB", "firewatch_history.db"))
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    return conn


def add_record(*, filename, model_name, model_version, image_label,
               detections, inference_ms, alerted) -> int:
    top = max((d["confidence"] for d in detections), default=0.0)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_conn()) as conn, conn:
        cur = conn.execute(
            "INSERT INTO detections (created_at, filename, model_name, model_version,"
            " image_label, top_confidence, n_detections, inference_ms, alerted,"
            " detections_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (now, filename, model_name, model_version, image_label, top,
             len(detections), inference_ms, int(alerted), json.dumps(detections)),
        )
        return cur.lastrowid


def list_records(limit: int = 50) -> list[dict]:
    with closing(_conn()) as conn:
        rows = conn.execute(
            "SELECT * FROM detections ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for row in rows:
        rec = dict(row)
        rec["alerted"] = bool(rec["alerted"])
        rec["detections"] = json.loads(rec.pop("detections_json"))
        out.append(rec)
    return out