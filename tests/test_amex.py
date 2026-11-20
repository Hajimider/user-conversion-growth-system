from __future__ import annotations

import pandas as pd
import pytest

from src.data.amex import AMEX_FEATURE_COLUMNS, amex_behavior_summary, amex_quality_report, deduplicate_amex_events, load_amex_dataset
from src.experiments import build_ab_test_plan, two_proportion_sample_size
from src.sql_analysis import run_sql_analysis


def _write_csv(path) -> None:
    rows = []
    for index in range(20):
        rows.append({
            "customer_id": 1000 + index % 4,
            "offer_id": 2000 + index % 3,
            "event_ts": "invalid" if index == 0 else f"2023-11-{(index % 9) + 1:02d} 00:00:00",
            "event_dt": "2023-11-01 00:00:00" if index == 0 else f"2023-11-{(index % 9) + 1:02d} 00:00:00",
            "offer_action": True if index % 3 == 0 else False,
            **{feature: float(index % 5) for feature in AMEX_FEATURE_COLUMNS},
        })
    rows.extend(rows[1].copy() for _ in range(100))
    pd.DataFrame(rows).to_csv(path, index=False)


def test_amex_loader_cleans_labels_timestamps_and_duplicates(tmp_path):
    path = tmp_path / "amex.csv"
    _write_csv(path)

    frame = load_amex_dataset(path, row_limit=100, sample_seed=7)
    quality = amex_quality_report(frame)

    assert set(frame["label"].unique()) <= {0, 1}
    assert frame["timestamp"].notna().all()
    assert quality["profile"] == "amex_offer_click"
    assert quality["rows_before_dedup"] > quality["rows"]
    assert quality["rows_removed_by_dedup"] >= 1
    assert quality["duplicate_rate"] == quality["rows_removed_by_dedup"] / quality["rows_before_dedup"]
    assert quality["positive_rows"] > 0
    assert quality["positive_rate"] == quality["positive_rows"] / quality["rows"]


def test_amex_loader_respects_row_limit_and_behavior_summary(tmp_path):
    path = tmp_path / "amex.csv"
    _write_csv(path)

    frame = load_amex_dataset(path, row_limit=5, sample_seed=2025)
    summary = amex_behavior_summary(frame)

    assert len(frame) <= 5
    assert summary["funnel"]["offer_view"] == len(frame)
    assert summary["funnel"]["offer_click"] == int(frame["label"].sum())
    assert len(summary["daily_trend"]) >= 1
    assert all(0 <= row["click_rate"] <= 1 for row in summary["activity_purchase"])


def test_sql_analysis_matches_cleaned_frame(tmp_path):
    path = tmp_path / "amex.csv"
    _write_csv(path)
    raw_frame = load_amex_dataset(path, row_limit=100, sample_seed=7, deduplicate=False)
    raw_quality = amex_quality_report(raw_frame)
    frame = deduplicate_amex_events(raw_frame)
    result = run_sql_analysis(raw_frame)
    assert raw_quality["duplicate_rows"] > 0
    assert raw_quality["rows_removed_by_dedup"] == 0
    assert result["input_rows"] == len(raw_frame)
    assert result["rows"] == len(frame)
    assert result["funnel"]["exposure_rows"] == len(frame)
    assert result["funnel"]["click_rows"] == int(frame["label"].sum())
    assert result["duplicates"]["duplicate_rows"] == len(raw_frame) - len(frame)
    assert result["duplicates"]["duplicate_rows"] > 0
    assert result["training_sample"]["rows"] == len(frame)
    assert result["training_sample"]["feature_count"] == len(AMEX_FEATURE_COLUMNS)
    assert sum(row["exposure_rows"] for row in result["daily"]) == len(frame)
    assert sum(row["exposure_rows"] for row in result["weekly"]) == len(frame)
    daily_python = frame.assign(event_date=frame["timestamp"].dt.strftime("%Y-%m-%d")).groupby("event_date")["label"].agg(["size", "sum"])
    for row in result["daily"]:
        assert row["exposure_rows"] == int(daily_python.loc[row["event_date"], "size"])
        assert row["click_rows"] == int(daily_python.loc[row["event_date"], "sum"])
    week_column = frame["timestamp"].dt.tz_convert(None).dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")
    weekly_python = frame.assign(week_start=week_column).groupby("week_start")["label"].agg(["size", "sum"])
    for row in result["weekly"]:
        assert row["exposure_rows"] == int(weekly_python.loc[row["week_start"], "size"])
        assert row["click_rows"] == int(weekly_python.loc[row["week_start"], "sum"])
    activity_python = amex_behavior_summary(frame)["activity_purchase"]
    for sql_row, python_row in zip(result["user_activity"], activity_python):
        assert sql_row["customer_count"] == python_row["count"]
        assert sql_row["click_rows"] == python_row["sum"]
        assert sql_row["clicking_customers"] == python_row["clickers"]
        assert abs(sql_row["customer_click_rate"] - python_row["click_rate"]) < 1e-12


def test_ab_plan_is_explicit_design_only():
    sample_size = two_proportion_sample_size(0.0665, 0.10)
    assert sample_size > 0
    plan = build_ab_test_plan(0.0665)
    assert plan["status"] == "design_only"
    assert plan["sample_size_status"] == "illustrative_only_not_itt_powered"
    assert plan["per_arm_sample_size"] is None
    assert plan["total_sample_size"] is None
    assert plan["illustrative_total_sample_size"] == 2 * plan["illustrative_per_arm_sample_size"]
    assert "分母不等于" in plan["baseline_source"]
    assert "随机" in plan["causal_boundary"]
    with pytest.raises(ValueError):
        two_proportion_sample_size(0.95, 0.10)


def test_sql_activity_terciles_match_pandas_qcut_boundary():
    frame = pd.DataFrame({
        "user_id": [f"user-{index:05d}" for index in range(9_913)],
        "item_id": ["offer"] * 9_913,
        "timestamp": pd.to_datetime(["2023-11-01"] * 9_913, utc=True),
        "label": [index % 2 for index in range(9_913)],
    })
    result = run_sql_analysis(frame)
    groups = [row["customer_count"] for row in result["user_activity"]]
    assert groups == [3_304, 3_304, 3_305]
