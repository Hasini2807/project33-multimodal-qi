"""SQLite persistence for demo predictions and reviewer feedback.

Two tables:
    predictions  every model call made through the demo (audit trail)
    feedback     one optional review per prediction (helpful vote + correction)

Keeping predictions server-side means the feedback endpoint only has to trust a
prediction id, not client-supplied model output.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent / "demo_feedback.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,
    sample_id TEXT,
    degradation TEXT,
    evidence_level TEXT,
    note_text TEXT,
    predicted_class TEXT NOT NULL,
    predicted_disposition TEXT NOT NULL,
    confidence REAL NOT NULL,
    vision_class TEXT NOT NULL,
    vision_conf REAL NOT NULL,
    text_class TEXT NOT NULL,
    text_conf REAL NOT NULL,
    model_version TEXT NOT NULL,
    latency_ms REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    actual_class TEXT,
    helpful INTEGER,
    comment TEXT,
    FOREIGN KEY (prediction_id) REFERENCES predictions(id)
);
CREATE INDEX IF NOT EXISTS idx_feedback_prediction ON feedback(prediction_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _resolve(db_path: Optional[Path] = None) -> Path:
    return Path(db_path) if db_path is not None else DB_PATH


def connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    conn = sqlite3.connect(_resolve(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    db_path = _resolve(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


def save_prediction(rec: Dict, db_path: Optional[Path] = None) -> None:
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO predictions (
                id, created_at, source, sample_id, degradation, evidence_level,
                note_text, predicted_class, predicted_disposition, confidence,
                vision_class, vision_conf, text_class, text_conf,
                model_version, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec["id"],
                rec.get("created_at", _now()),
                rec["source"],
                rec.get("sample_id"),
                rec.get("degradation"),
                rec.get("evidence_level"),
                rec.get("note_text", ""),
                rec["predicted_class"],
                rec["predicted_disposition"],
                float(rec["confidence"]),
                rec["vision_class"],
                float(rec["vision_conf"]),
                rec["text_class"],
                float(rec["text_conf"]),
                rec["model_version"],
                float(rec["latency_ms"]),
            ),
        )


def save_feedback(
    prediction_id: str,
    actual_class: Optional[str],
    helpful: Optional[bool],
    comment: str = "",
    db_path: Optional[Path] = None,
) -> Dict:
    init_db(db_path)
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT id FROM predictions WHERE id = ?", (prediction_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown prediction id {prediction_id!r}")
        conn.execute(
            """
            INSERT INTO feedback (prediction_id, created_at, actual_class, helpful, comment)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(prediction_id) DO UPDATE SET
                created_at = excluded.created_at,
                actual_class = excluded.actual_class,
                helpful = excluded.helpful,
                comment = excluded.comment
            """,
            (
                prediction_id,
                _now(),
                actual_class or None,
                None if helpful is None else int(bool(helpful)),
                (comment or "").strip()[:1000],
            ),
        )
    return stats(db_path)


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def stats(db_path: Optional[Path] = None) -> Dict:
    init_db(db_path)
    with connect(db_path) as conn:
        n_pred = conn.execute("SELECT COUNT(*) AS n FROM predictions").fetchone()["n"]
        n_fb = conn.execute("SELECT COUNT(*) AS n FROM feedback").fetchone()["n"]
        helpful = conn.execute(
            "SELECT SUM(CASE WHEN helpful = 1 THEN 1 ELSE 0 END) AS yes, "
            "SUM(CASE WHEN helpful = 0 THEN 1 ELSE 0 END) AS no FROM feedback"
        ).fetchone()
        labeled = conn.execute(
            "SELECT COUNT(*) AS n, "
            "SUM(CASE WHEN f.actual_class = p.predicted_class THEN 1 ELSE 0 END) AS correct "
            "FROM feedback f JOIN predictions p ON p.id = f.prediction_id "
            "WHERE f.actual_class IS NOT NULL AND f.actual_class != ''"
        ).fetchone()
        per_class = conn.execute(
            "SELECT p.predicted_class AS cls, COUNT(*) AS n, "
            "SUM(CASE WHEN f.actual_class = p.predicted_class THEN 1 ELSE 0 END) AS correct "
            "FROM predictions p LEFT JOIN feedback f ON f.prediction_id = p.id "
            "GROUP BY p.predicted_class ORDER BY n DESC"
        ).fetchall()
        recent = conn.execute(
            "SELECT p.id, p.created_at, p.sample_id, p.evidence_level, p.note_text, "
            "p.predicted_class, p.confidence, p.vision_class, p.text_class, "
            "f.actual_class, f.helpful, f.comment "
            "FROM predictions p JOIN feedback f ON f.prediction_id = p.id "
            "ORDER BY f.created_at DESC LIMIT 15"
        ).fetchall()

    yes = int(helpful["yes"] or 0)
    no = int(helpful["no"] or 0)
    labeled_n = int(labeled["n"] or 0)
    labeled_correct = int(labeled["correct"] or 0)
    return {
        "n_predictions": int(n_pred),
        "n_feedback": int(n_fb),
        "feedback_coverage": round(_safe_div(n_fb, n_pred), 3),
        "helpful_yes": yes,
        "helpful_no": no,
        "helpful_rate": round(_safe_div(yes, yes + no), 3),
        "n_labeled": labeled_n,
        "n_correct": labeled_correct,
        "accuracy_on_feedback": round(_safe_div(labeled_correct, labeled_n), 3),
        "correction_rate": round(1.0 - _safe_div(labeled_correct, labeled_n), 3) if labeled_n else 0.0,
        "per_class": [dict(r) for r in per_class],
        "recent": [dict(r) for r in recent],
    }


def recent_feedback(limit: int = 25, db_path: Optional[Path] = None) -> List[Dict]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT f.created_at, p.predicted_class, f.actual_class, f.helpful, f.comment "
            "FROM feedback f JOIN predictions p ON p.id = f.prediction_id "
            "ORDER BY f.created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
