from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

SQL_FILE = Path(__file__).resolve().parents[1] / "sql" / "recsys_analysis.sql"


def _records(connection: sqlite3.Connection, query: str) -> list[dict[str, Any]]:
    frame = pd.read_sql_query(query, connection)
    return frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")


def run_sql_analysis(events: pd.DataFrame) -> dict[str, Any]:
    required = {"user_id", "timestamp", "event_type"}
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(f"Missing normalized event fields: {sorted(missing)}")
    if events.empty:
        raise ValueError("SQL analysis requires at least one event")
    work = events[["user_id", "timestamp", "event_type"]].copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True).dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    with sqlite3.connect(":memory:") as connection:
        work.to_sql("events", connection, index=False, if_exists="replace")
        connection.executescript(SQL_FILE.read_text(encoding="utf-8"))
        return {
            "engine": "sqlite3",
            "rows": len(work),
            "funnel": _records(connection, "SELECT * FROM funnel_summary ORDER BY stage_order"),
            "behavior_uv": _records(connection, "SELECT * FROM behavior_uv ORDER BY event_type"),
            "daily_trend": _records(connection, "SELECT * FROM daily_behavior ORDER BY event_date"),
            "activity_purchase": _records(connection, "SELECT * FROM activity_purchase ORDER BY activity_order"),
        }
