import hashlib
import json
import os
import sqlite3
import threading
from datetime import datetime, UTC
from pathlib import Path

_HERE = Path(__file__).parent.parent
DB_PATH = Path(os.getenv("ML_SERVE_DB_PATH", str(_HERE / "predictions.db")))
_lock = threading.Lock()


def _conn():
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    with _lock:
        c = _conn()
        c.executescript("""
            CREATE TABLE IF NOT EXISTS predictions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   TEXT    NOT NULL,
                text_hash   TEXT    NOT NULL,
                snippet     TEXT    NOT NULL,
                label       TEXT    NOT NULL,
                confidence  REAL    NOT NULL,
                scores      TEXT    NOT NULL,
                latency_ms  REAL    NOT NULL,
                model_ver   TEXT    NOT NULL
            );
            CREATE TABLE IF NOT EXISTS feedback (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id   INTEGER NOT NULL,
                true_label      TEXT    NOT NULL,
                timestamp       TEXT    NOT NULL,
                FOREIGN KEY (prediction_id) REFERENCES predictions(id)
            );
        """)
        c.commit()
        c.close()


def log_prediction(text: str, label: str, confidence: float,
                   scores: dict, latency_ms: float, model_ver: str) -> int:
    text_hash = hashlib.sha256(text.encode()).hexdigest()[:16]
    snippet = text[:120].replace("\n", " ").strip()
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with _lock:
        c = _conn()
        cur = c.execute(
            "INSERT INTO predictions (timestamp,text_hash,snippet,label,confidence,scores,latency_ms,model_ver) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (ts, text_hash, snippet, label, confidence, json.dumps(scores), latency_ms, model_ver),
        )
        c.commit()
        pid = cur.lastrowid
        c.close()
    return pid


def log_feedback(prediction_id: int, true_label: str):
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with _lock:
        c = _conn()
        c.execute(
            "INSERT INTO feedback (prediction_id,true_label,timestamp) VALUES (?,?,?)",
            (prediction_id, true_label, ts),
        )
        c.commit()
        c.close()


def get_analytics(window: int = 100) -> dict:
    with _lock:
        c = _conn()

        recent_rows = c.execute(
            "SELECT label, confidence FROM predictions ORDER BY id DESC LIMIT ?", (window,)
        ).fetchall()

        distribution: dict[str, int] = {}
        class_confidence: dict[str, list] = {}
        for row in recent_rows:
            lbl = row["label"]
            distribution[lbl] = distribution.get(lbl, 0) + 1
            class_confidence.setdefault(lbl, []).append(row["confidence"])

        avg_confidence = {
            lbl: round(sum(vals) / len(vals), 4)
            for lbl, vals in class_confidence.items()
        }

        fb_rows = c.execute("""
            SELECT p.label, f.true_label
            FROM feedback f
            JOIN predictions p ON f.prediction_id = p.id
        """).fetchall()
        correct = sum(1 for r in fb_rows if r["label"] == r["true_label"])
        fb_count = len(fb_rows)
        fb_accuracy = round(correct / fb_count, 4) if fb_count else None

        total = c.execute("SELECT COUNT(*) AS n FROM predictions").fetchone()["n"]

        recent = c.execute(
            "SELECT id,timestamp,snippet,label,confidence,latency_ms FROM predictions ORDER BY id DESC LIMIT 10"
        ).fetchall()

        c.close()

    # drift: flag if any class dominates or disappears (needs ≥20 samples)
    drift = False
    if len(recent_rows) >= 20:
        for lbl, cnt in distribution.items():
            pct = cnt / len(recent_rows)
            if pct > 0.55 or pct < 0.05:
                drift = True
                break

    return {
        "total_predictions": total,
        "window_size": len(recent_rows),
        "distribution": distribution,
        "avg_confidence_by_class": avg_confidence,
        "feedback_count": fb_count,
        "feedback_accuracy": fb_accuracy,
        "drift_detected": drift,
        "recent_predictions": [
            {
                "id": r["id"],
                "timestamp": r["timestamp"],
                "snippet": r["snippet"],
                "label": r["label"],
                "confidence": r["confidence"],
                "latency_ms": r["latency_ms"],
            }
            for r in recent
        ],
    }
