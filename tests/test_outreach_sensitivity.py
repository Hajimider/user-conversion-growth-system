from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.decision.outreach_sensitivity import (
    DEFAULT_CAPACITIES,
    OPERATIONAL_FEEDBACK_COLUMNS,
    ChannelSpec,
    build_ops_target_list_sample,
    compute_outreach_analysis,
    render_outreach_report_markdown,
    wilson_confidence_interval,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_holdout(n_users: int = 200, n_cutoffs: int = 3) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    rows = []
    cutoffs = pd.date_range("2022-10-15", periods=n_cutoffs, freq="7D", tz="UTC")
    for c_idx, cutoff in enumerate(cutoffs):
        for u in range(n_users):
            high_intent = u < 20
            recent_cart = int(high_intent and (rng.random() < 0.8))
            net_cart = recent_cart
            purchase_cnt = int(high_intent and rng.random() < 0.4)
            days_last = float(rng.uniform(0.1, 3.0) if high_intent else rng.uniform(5.0, 29.0))
            label = int(rng.random() < (0.25 if high_intent else 0.005))
            rows.append(
                {
                    "user_id": f"u_{u:04d}",
                    "cutoff": cutoff,
                    "label": label,
                    "recent_7d_add_to_cart": recent_cart,
                    "net_add_to_cart": net_cart,
                    "recent_7d_purchases": purchase_cnt,
                    "recent_7d_views": int(5 if high_intent else 1),
                    "recent_7d_searches": int(c_idx % 2),
                    "purchase_count": purchase_cnt,
                    "days_since_last_event": days_last,
                    "active_days": int(4 if high_intent else 1),
                }
            )
    frame = pd.DataFrame(rows)
    # Construct deterministic scores where top users score higher
    is_top = frame["user_id"].str.slice(2).astype(int) < 20
    logistic_score = np.where(is_top, 0.30, 0.005) + rng.uniform(0, 0.01, size=len(frame))
    lgb_score = np.where(is_top, 0.32, 0.004) + rng.uniform(0, 0.01, size=len(frame))
    return frame, {"logistic": logistic_score, "lightgbm": lgb_score}


def test_wilson_confidence_interval_bounds_and_edge_cases():
    low, high = wilson_confidence_interval(344, 12065)
    rate = 344 / 12065
    assert 0.0 <= low <= rate <= high <= 1.0
    assert high - low < 0.01

    low0, high0 = wilson_confidence_interval(0, 100)
    assert low0 == 0.0 and 0.0 < high0 < 0.05

    low1, high1 = wilson_confidence_interval(100, 100)
    assert 0.95 < low1 < 1.0 and high1 == 1.0

    assert wilson_confidence_interval(0, 0) == (0.0, 0.0)
    with pytest.raises(ValueError):
        wilson_confidence_interval(101, 100)


def test_outreach_analysis_reproducibility_and_capacity_caps():
    holdout, scores = _make_synthetic_holdout()
    res1 = compute_outreach_analysis(holdout, scores, planned_per_arm_sample_size=385_191)
    res2 = compute_outreach_analysis(holdout, scores, planned_per_arm_sample_size=385_191)

    pd.testing.assert_frame_equal(res1["strategy_summary"], res2["strategy_summary"])
    pd.testing.assert_frame_equal(res1["sensitivity_matrix"], res2["sensitivity_matrix"])
    assert res1["pool_feasibility"] == res2["pool_feasibility"]

    summary = res1["strategy_summary"]
    n_total = len(holdout)
    for strategy_id, group in summary.groupby("strategy_id"):
        ordered = group.sort_values("capacity_fraction")
        expected_k = [max(1, int(n_total * cap)) for cap in DEFAULT_CAPACITIES]
        assert ordered["reachable_snapshots"].tolist() == expected_k
        assert ordered["recall_capture"].is_monotonic_increasing
        for _, row in ordered.iterrows():
            assert 0.0 <= row["wilson_ci_low"] <= row["observed_purchase_rate"] <= row["wilson_ci_high"] <= 1.0
            assert 1 <= row["reachable_unique_users"] <= row["reachable_snapshots"]
            assert 0.0 <= row["repeat_snapshot_ratio"] < 1.0
            assert 0.0 <= row["user_snapshot_jaccard_overlap"] <= 1.0
            assert 0.0 <= row["snapshot_user_containment"] <= 1.0


def test_user_snapshot_overlap_and_pool_feasibility_gap():
    holdout, scores = _make_synthetic_holdout(n_users=150, n_cutoffs=3)
    res = compute_outreach_analysis(
        holdout,
        scores,
        planned_per_arm_sample_size=385_191,
        latest_reachable_users=120,
    )
    pool = res["pool_feasibility"]
    assert pool["ab_plan_status"] == "design_only_not_executed"
    assert pool["planned_per_arm_users"] == 385_191
    assert pool["planned_total_users"] == 770_382
    assert pool["holdout_unique_users"] == 150
    assert pool["holdout_shortfall_vs_total_ab"] == 770_382 - 150
    assert pool["latest_shortfall_vs_total_ab"] == 770_382 - 120

    # Top-10% model selection across 3 cutoffs should exhibit multi-snapshot user repetition
    log10 = res["strategy_summary"].query("strategy_id == 'model_logistic' and capacity_pct == 10.0").iloc[0]
    assert log10["repeat_snapshot_ratio"] > 0.0
    assert log10["avg_snapshots_per_selected_user"] > 1.0


def test_negative_roi_failure_regime_detection():
    holdout, scores = _make_synthetic_holdout()
    channels = (
        ChannelSpec("cheap_push", "Cheap Push", 0.01),
        ChannelSpec("expensive_coupon", "Expensive Coupon", 10.0),
    )
    res = compute_outreach_analysis(
        holdout,
        scores,
        channels=channels,
        gross_margins=(50.0,),
        assumed_lifts=(0.10,),
    )
    sens = res["sensitivity_matrix"]
    assert (sens["scenario_assumption_note"] == "OFFLINE_ASSUMPTION_NOT_CAUSAL_UPLIFT").all()
    assert (sens["regime_label"] == "unprofitable_over_contact").any()
    assert (sens["regime_label"] == "profitable").any()

    # Verify exact mathematical consistency of profitability and break-even lift
    for _, row in sens.iterrows():
        assert row["is_profitable"] == (row["net_profit"] > 0)
        assert row["regime_label"] == ("profitable" if row["is_profitable"] else "unprofitable_over_contact")
        if row["observed_purchase_rate"] > 0 and pd.notna(row["break_even_relative_lift"]):
            expected_be = row["contact_cost"] / (row["observed_purchase_rate"] * row["gross_margin_per_order"])
            assert math.isclose(row["break_even_relative_lift"], expected_be, rel_tol=1e-2, abs_tol=1e-3)


def test_build_ops_target_list_sample_schema_and_blank_feedback():
    rng = np.random.default_rng(7)
    n = 300
    customers = pd.DataFrame(
        {
            "customer_id": [f"c_{i:05d}" for i in range(n)],
            "cutoff": pd.Timestamp("2022-11-09 23:58:10+00:00"),
            "purchase_probability_7d": rng.uniform(0.0005, 0.05, size=n),
            "user_segment": np.where(np.arange(n) % 10 == 0, "沉睡客户", "高意向加购待转化"),
            "recent_7d_add_to_cart": rng.integers(0, 4, size=n),
            "days_since_last_event": rng.uniform(0.1, 25.0, size=n),
        }
    )
    sample = build_ops_target_list_sample(customers, model_name="logistic", sample_size=80)
    assert len(sample) == 80
    assert sample["customer_id"].is_unique
    for col in OPERATIONAL_FEEDBACK_COLUMNS:
        assert col in sample.columns
        assert (sample[col] == "").all()

    dormant = sample[sample["user_segment"] == "沉睡客户"]
    if not dormant.empty:
        assert (dormant["recommended_channel"] == "no_proactive_outreach").all()
        assert (dormant["cooldown_rule_tag"] == "COOLDOWN_SUPPRESS_DORMANT").all()

    md = render_outreach_report_markdown(
        compute_outreach_analysis(*_make_synthetic_holdout()),
        selected_model="logistic",
        target_sample_rows=len(sample),
    )
    assert "静态排序 != 因果增量提升" in md
    assert "design_only" in md


def test_generated_deliverables_schemas_and_no_local_path_leaks():
    comparison_path = REPO_ROOT / "outputs" / "outreach_strategy_comparison.csv"
    target_path = REPO_ROOT / "outputs" / "ops_campaign_target_list_sample.csv"
    report_path = REPO_ROOT / "reports" / "outreach_strategy_report.md"

    assert comparison_path.is_file()
    assert target_path.is_file()
    assert report_path.is_file()

    comp_df = pd.read_csv(comparison_path)
    required_comp_cols = {
        "strategy_id",
        "capacity_pct",
        "reachable_snapshots",
        "reachable_unique_users",
        "observed_purchase_rate",
        "wilson_ci_low",
        "wilson_ci_high",
        "lift_vs_random",
        "user_snapshot_jaccard_overlap",
        "planned_ab_per_arm_users",
        "channel_id",
        "contact_cost",
        "gross_margin_per_order",
        "assumed_relative_lift",
        "net_profit",
        "roi",
        "break_even_relative_lift",
        "is_profitable",
        "regime_label",
    }
    assert required_comp_cols.issubset(comp_df.columns)
    assert set(comp_df["capacity_pct"].unique()) == {5.0, 10.0, 20.0, 30.0}
    assert (comp_df["regime_label"] == "unprofitable_over_contact").any()

    # Verify verified Lift@10% for selected logistic model (6.69x) is preserved without drift
    log10 = comp_df.query("strategy_id == 'model_logistic' and capacity_pct == 10.0").iloc[0]
    assert math.isclose(float(log10["lift_vs_random"]), 6.6931, abs_tol=0.01)
    assert int(log10["planned_ab_per_arm_users"]) == 385_191

    target_df = pd.read_csv(target_path, dtype=str, keep_default_na=False)
    assert 50 <= len(target_df) <= 100
    for col in OPERATIONAL_FEEDBACK_COLUMNS:
        assert col in target_df.columns
        assert (target_df[col] == "").all()

    report_text = report_path.read_text(encoding="utf-8")
    assert "385,191" in report_text
    assert "6.69x" in report_text
    assert "design_only" in report_text
    # Zero absolute local Windows/POSIX user path leaks in deliverables
    local_path_pattern = re.compile(r"[A-Za-z]:\\|/Users/|/home/")
    for file_path in (comparison_path, target_path, report_path):
        content = file_path.read_text(encoding="utf-8")
        assert not local_path_pattern.search(content), f"Local absolute path leak in {file_path.name}"
