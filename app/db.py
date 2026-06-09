"""
DocPilot AI – SQLite persistence layer.
Stores and retrieves ExecutiveReport objects as JSON blobs.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from app.models.schemas import ExecutiveReport

_DB_PATH = Path("docpilot_history.db")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the reports table if it doesn't exist."""
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                document_name TEXT NOT NULL,
                document_type TEXT NOT NULL,
                risk_score  INTEGER NOT NULL,
                risk_level  TEXT NOT NULL,
                cost_usd    REAL NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                analysed_at TEXT NOT NULL,
                report_json TEXT NOT NULL
            )
        """)
        conn.commit()


def save_report(report: ExecutiveReport) -> int:
    """Persist an ExecutiveReport. Returns the new row id."""
    init_db()
    analysed_at = datetime.now().isoformat(timespec="seconds")
    with _connect() as conn:
        cur = conn.execute(
            """INSERT INTO reports
               (document_name, document_type, risk_score, risk_level,
                cost_usd, total_tokens, analysed_at, report_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                report.document_name,
                report.document_type.value,
                report.risk_score.score,
                report.risk_score.level.value,
                report.cost_usd,
                report.token_usage.get("total_tokens", 0),
                analysed_at,
                report.model_dump_json(),
            ),
        )
        conn.commit()
        return cur.lastrowid


def list_reports(limit: int = 50) -> list[dict]:
    """Return summary rows (no full JSON) ordered by most recent."""
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            """SELECT id, document_name, document_type, risk_score, risk_level,
                      cost_usd, total_tokens, analysed_at
               FROM reports ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def load_report(report_id: int) -> Optional[ExecutiveReport]:
    """Load a full ExecutiveReport by id."""
    init_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT report_json FROM reports WHERE id = ?", (report_id,)
        ).fetchone()
    if row is None:
        return None
    return ExecutiveReport.model_validate_json(row["report_json"])


def delete_report(report_id: int) -> None:
    """Delete a report by id."""
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM reports WHERE id = ?", (report_id,))
        conn.commit()
