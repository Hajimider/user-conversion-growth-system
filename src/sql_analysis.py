from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.amex import AMEX_FEATURE_COLUMNS

SQL_FILE = Path(__file__).resolve().parents[1] / "sql" / "amex_analysis.sql"


def _records(connection: sqlite3.Connection, query: str) -> list[dict[str, Any]]:
    frame = pd.read_sql_query(query, connection)
    return frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")


def run_sql_analysis(frame: pd.DataFrame) -> dict[str, Any]:
    """Execute the repository SQL pipeline over a normalized Amex sample."""
    required = {"user_id", "item_id", "timestamp", "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"缺少 SQL 分析字段：{sorted(missing)}")
    if frame.empty:
        raise ValueError("SQL 分析没有可用记录")

    feature_columns = [column for column in AMEX_FEATURE_COLUMNS if column in frame.columns]
    base_columns = ["user_id", "item_id", "timestamp", "label"]
    work = frame[[*base_columns, *feature_columns]].copy()
    for column in AMEX_FEATURE_COLUMNS:
        if column not in work:
            work[column] = None
    work = work[[*base_columns, *AMEX_FEATURE_COLUMNS]]
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True).dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    work["label"] = pd.to_numeric(work["label"], errors="raise").astype(int)

    with sqlite3.connect(":memory:") as connection:
        work.to_sql("raw_offer_events", connection, index=False, if_exists="replace")
        connection.executescript(SQL_FILE.read_text(encoding="utf-8"))

        customers = pd.read_sql_query("SELECT * FROM customer_rollup ORDER BY user_id", connection)
        group_count = min(3, len(customers))
        labels = ["low", "medium", "high"][:group_count]
        customers["activity_group"] = pd.qcut(customers["exposure_rows"].rank(method="first"), q=group_count, labels=labels).astype(str)
        customers.to_sql("customer_activity", connection, index=False, if_exists="append")

        training_sample = _records(connection, "SELECT * FROM training_sample_summary")[0]
        training_sample["feature_count"] = len(feature_columns)
        return {
            "engine": "sqlite3",
            "input_rows": int(len(work)),
            "rows": int(training_sample["rows"]),
            "start": training_sample["start"],
            "end": training_sample["end"],
            "funnel": _records(connection, "SELECT * FROM funnel_summary")[0],
            "daily": _records(connection, "SELECT * FROM daily_trend ORDER BY event_date"),
            "weekly": _records(connection, "SELECT * FROM weekly_trend ORDER BY week_start"),
            "training_sample": training_sample,
            "user_activity": _records(connection, "SELECT * FROM user_activity_summary ORDER BY CASE activity_group WHEN 'low' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END"),
            "customer_baseline": _records(connection, "SELECT * FROM customer_baseline")[0],
            "duplicates": _records(connection, "SELECT * FROM duplicate_summary")[0],
        }
