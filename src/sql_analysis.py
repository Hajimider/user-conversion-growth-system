from __future__ import annotations

import io
import os
from contextlib import closing
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg2
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
SQL_FILE = ROOT / "sql" / "recsys_analysis.sql"
ENV_FILE = ROOT / ".env"
COPY_CHUNK_ROWS = 200_000


def _resolve_database_url(database_url: str | None = None) -> str:
    if database_url and database_url.strip():
        return database_url.strip()
    env_value = os.getenv("DATABASE_URL")
    if env_value and env_value.strip():
        return env_value.strip()
    if ENV_FILE.is_file():
        file_value = dotenv_values(ENV_FILE).get("DATABASE_URL")
        if file_value and file_value.strip():
            return file_value.strip()
    raise RuntimeError(
        "未配置 PostgreSQL 连接串 DATABASE_URL：请在环境变量或项目根目录 .env 中配置 DATABASE_URL（格式示例见 .env.example）。"
    )


def _normalize_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def _records(cursor: Any, query: str) -> list[dict[str, Any]]:
    cursor.execute(query)
    columns = [desc[0] for desc in cursor.description]
    return [
        {col: _normalize_value(val) for col, val in zip(columns, row)}
        for row in cursor.fetchall()
    ]


def _copy_events(cursor: Any, frame: pd.DataFrame) -> None:
    for start in range(0, len(frame), COPY_CHUNK_ROWS):
        chunk = frame.iloc[start : start + COPY_CHUNK_ROWS]
        buffer = io.StringIO()
        chunk.to_csv(buffer, index=False, header=False)
        buffer.seek(0)
        cursor.copy_expert(
            "COPY events (user_id, timestamp, event_type) FROM STDIN WITH (FORMAT CSV)",
            buffer,
        )


def run_sql_analysis(
    events: pd.DataFrame,
    *,
    database_url: str | None = None,
) -> dict[str, Any]:
    required = {"user_id", "timestamp", "event_type"}
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(f"Missing normalized event fields: {sorted(missing)}")
    if events.empty:
        raise ValueError("SQL analysis requires at least one event")

    dsn = _resolve_database_url(database_url)
    work = events[["user_id", "timestamp", "event_type"]].copy()
    work["user_id"] = work["user_id"].astype("string")
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True).dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    work["event_type"] = work["event_type"].astype("string")

    sql_script = SQL_FILE.read_text(encoding="utf-8")
    with closing(psycopg2.connect(dsn)) as connection:
        with connection, connection.cursor() as cursor:
            cursor.execute("SET TIME ZONE 'UTC'")
            cursor.execute("CREATE TEMP TABLE events (user_id TEXT, timestamp TIMESTAMP, event_type TEXT)")
            _copy_events(cursor, work)
            cursor.execute("ANALYZE events")
            cursor.execute(sql_script)
            return {
                "engine": "postgresql",
                "rows": len(work),
                "funnel": _records(cursor, "SELECT * FROM funnel_summary ORDER BY stage_order"),
                "behavior_uv": _records(cursor, "SELECT * FROM behavior_uv ORDER BY event_type"),
                "daily_trend": _records(cursor, "SELECT * FROM daily_behavior ORDER BY event_date"),
                "activity_purchase": _records(cursor, "SELECT * FROM activity_purchase ORDER BY activity_order"),
            }
