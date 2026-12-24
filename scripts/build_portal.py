"""Build a self-contained Apache ECharts static analytics portal from reports/latest/."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "latest"
PORTAL_PATH = ROOT / "portal" / "index.html"

EVENT_LABELS: dict[str, str] = {
    "view": "浏览",
    "search": "搜索",
    "add_to_cart": "加购",
    "remove_from_cart": "移出购物车",
    "purchase": "购买",
}
ACTIVITY_LABELS: dict[str, str] = {
    "low": "低活跃",
    "medium": "中活跃",
    "high": "高活跃",
}
MODEL_LABELS: dict[str, str] = {
    "logistic": "逻辑回归",
    "tree": "LightGBM",
}
FEATURE_LABELS: dict[str, str] = {
    "view_count": "近 30 日浏览次数",
    "search_count": "近 30 日搜索次数",
    "add_to_cart_count": "近 30 日加购次数",
    "remove_from_cart_count": "近 30 日移出购物车次数",
    "purchase_count": "近 30 日购买次数",
    "active_days": "近 30 日活跃天数",
    "unique_items": "近 30 日去重商品数",
    "days_since_last_event": "距最近交互天数",
    "recent_7d_views": "近 7 日浏览次数",
    "recent_7d_searches": "近 7 日搜索次数",
    "recent_7d_add_to_cart": "近 7 日加购次数",
    "recent_7d_remove_from_cart": "近 7 日移出购物车次数",
    "recent_7d_purchases": "近 7 日购买次数",
    "recent_7d_activity_ratio": "近 7 日活跃占比",
    "cart_to_view_ratio": "加购/浏览比率",
    "purchase_to_view_ratio": "购买/浏览比率",
    "net_add_to_cart": "净加购次数（加购−移出）",
    "mean_price_bucket_30d": "近 30 日平均价格桶",
    "max_price_bucket_30d": "近 30 日最高价格桶",
    "price_bucket_spread": "近 30 日价格桶跨度",
    "unique_categories_30d": "近 30 日去重类目数",
}
PRIORITIES: list[str] = ["优先触达", "持续观察", "低频培育"]


def _read_json(name: str) -> dict[str, Any]:
    path = REPORT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing required report artifact: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_parquet(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    path = REPORT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing required parquet artifact: {name}")
    return pd.read_parquet(path, columns=columns)


def _num(value: Any, digits: int | None = None) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val):
        return None
    return round(val, digits) if digits is not None else val


def _build_overview(
    growth: dict[str, Any],
    sql: dict[str, Any],
) -> dict[str, Any]:
    summary = growth.get("business_summary", {})
    model_section = growth.get("model", {})
    selected_name = str(model_section.get("selected_model", "logistic"))
    selected_test = model_section.get("models", {}).get(selected_name, {}).get("test", {})
    scoring = growth.get("scoring", {})
    event_range = growth.get("event_range", [])
    start_date = str(event_range[0])[:10] if len(event_range) >= 1 else ""
    end_date = str(event_range[1])[:10] if len(event_range) >= 2 else ""

    # Sequential funnel (PostgreSQL)
    raw_funnel = sorted(sql.get("funnel", []), key=lambda x: int(x.get("stage_order", 0)))
    top_users = int(raw_funnel[0]["reached_users"]) if raw_funnel else 1
    funnel_stages = []
    prev_users = top_users
    for idx, item in enumerate(raw_funnel):
        users = int(item["reached_users"])
        stage_rate = 1.0 if idx == 0 else (users / prev_users if prev_users > 0 else 0.0)
        overall_rate = users / top_users if top_users > 0 else 0.0
        funnel_stages.append(
            {
                "stage_order": int(item.get("stage_order", idx + 1)),
                "event_type": item["event_type"],
                "label": EVENT_LABELS.get(item["event_type"], item["event_type"]),
                "reached_users": users,
                "stage_rate": round(stage_rate, 6),
                "overall_rate": round(overall_rate, 6),
            }
        )
        prev_users = users

    # 5 behavior unique UV
    uv_rows = [
        {
            "event_type": item["event_type"],
            "label": EVENT_LABELS.get(item["event_type"], item["event_type"]),
            "unique_users": int(item["unique_users"]),
            "event_count": int(growth.get("event_counts", {}).get(item["event_type"], 0)),
        }
        for item in sql.get("behavior_uv", [])
    ]
    uv_rows.sort(key=lambda r: r["unique_users"], reverse=True)

    # RFM segment distribution
    seg_counts = growth.get("segment_counts", {})
    total_scored = int(scoring.get("rows", sum(seg_counts.values())))
    rfm_segments = [
        {
            "segment": name,
            "count": int(cnt),
            "share": round(int(cnt) / max(total_scored, 1), 6),
        }
        for name, cnt in sorted(seg_counts.items(), key=lambda kv: kv[1], reverse=True)
    ]

    priority_counts = growth.get("priority_counts", {})

    return {
        "source": growth.get("source", ""),
        "date_range": [start_date, end_date],
        "sql_engine": str(sql.get("engine", "postgresql")),
        "rows": int(growth.get("rows", 0)),
        "users": int(growth.get("users", 0)),
        "snapshot_count": int(growth.get("snapshot_count", 0)),
        "scoring_rows": total_scored,
        "scoring_cutoff": str(scoring.get("cutoff", ""))[:10],
        "prediction_days": int(scoring.get("prediction_days", 7)),
        "prediction_end": str(scoring.get("prediction_end", ""))[:10],
        "selected_model": selected_name,
        "selected_model_label": MODEL_LABELS.get(selected_name, selected_name),
        "test_pr_auc": _num(selected_test.get("pr_auc"), 6),
        "test_roc_auc": _num(selected_test.get("roc_auc"), 6),
        "lift_at_10": _num(summary.get("lift_at_10"), 4),
        "top_k_precision": _num(summary.get("top_k_precision"), 6),
        "top_k_recall": _num(summary.get("top_k_recall"), 6),
        "baseline_positive_rate": _num(summary.get("baseline_positive_rate"), 6),
        "test_rows": int(summary.get("test_rows", 0)),
        "priority_high_count": int(priority_counts.get("优先触达", 0)),
        "funnel": funnel_stages,
        "behavior_uv": uv_rows,
        "rfm_segments": rfm_segments,
        "limitations": list(growth.get("limitations", [])),
    }


def _build_behavior(
    growth: dict[str, Any],
    behavior: dict[str, Any],
    sql: dict[str, Any],
    cart_assoc: dict[str, Any],
) -> dict[str, Any]:
    # Weekly high-intent UV from behavior_trend.parquet
    trend_df = _read_parquet("behavior_trend.parquet").copy()
    trend_df["week_str"] = trend_df["week"].astype(str).str[:10]
    weeks = sorted(trend_df["week_str"].unique().tolist())
    weekly_series: dict[str, list[int]] = {}
    for ev_name in ["加购", "搜索", "购买", "移出购物车", "浏览"]:
        sub = trend_df.loc[trend_df["event_name"] == ev_name].set_index("week_str")["customers"].to_dict()
        weekly_series[ev_name] = [int(sub.get(w, 0)) for w in weeks]

    # Daily trend from sql_analysis.json (includes active_users DAU and all 5 events)
    daily_src = sql.get("daily_trend", [])
    daily_trend = {
        "dates": [str(row["event_date"])[:10] for row in daily_src],
        "view": [int(row["views"]) for row in daily_src],
        "search": [int(row["searches"]) for row in daily_src],
        "add_to_cart": [int(row["carts"]) for row in daily_src],
        "remove_from_cart": [int(row["removes"]) for row in daily_src],
        "purchase": [int(row["purchases"]) for row in daily_src],
        "active_users": [int(row["active_users"]) for row in daily_src],
    }

    # Activity purchase rate (exclude direct-purchase-only 'none', report separately)
    raw_activity = behavior.get("activity_purchase", [])
    none_users = 0
    tiers: list[dict[str, Any]] = []
    order_map = {"low": 1, "medium": 2, "high": 3}
    for row in raw_activity:
        grp = str(row.get("activity_group", ""))
        if grp == "none":
            none_users = int(row.get("users", row.get("count", 0)))
            continue
        users = int(row.get("users", row.get("count", 0)))
        buyers = int(row.get("buyers", row.get("sum", 0)))
        rate = _num(row.get("purchase_rate", row.get("mean")), 6) or 0.0
        tiers.append(
            {
                "group": grp,
                "label": ACTIVITY_LABELS.get(grp, grp),
                "order": order_map.get(grp, 99),
                "users": users,
                "buyers": buyers,
                "purchase_rate": rate,
            }
        )
    tiers.sort(key=lambda r: r["order"])
    total_active_users = sum(t["users"] for t in tiers)
    total_active_buyers = sum(t["buyers"] for t in tiers)
    merged_rate = round(total_active_buyers / max(total_active_users, 1), 6)

    # Adjacent behavior transitions from behavior_paths.parquet
    paths_df = _read_parquet("behavior_paths.parquet")
    paths_df = paths_df.sort_values(["occurrences", "path"], ascending=[False, True])
    cross_paths = [
        {
            "path": str(row.path),
            "occurrences": int(row.occurrences),
            "is_same_event": bool(row.is_same_event),
        }
        for row in paths_df.loc[~paths_df["is_same_event"]].head(10).itertuples(index=False)
    ]
    all_paths = [
        {
            "path": str(row.path),
            "occurrences": int(row.occurrences),
            "is_same_event": bool(row.is_same_event),
        }
        for row in paths_df.head(10).itertuples(index=False)
    ]

    # D7 retention from retention.parquet
    ret_df = _read_parquet("retention.parquet").copy()
    ret_df["cohort_date_str"] = pd.to_datetime(ret_df["cohort_date"], utc=True).dt.strftime("%Y-%m-%d")
    ret_df = ret_df.sort_values("cohort_date_str")
    ret_summary = growth.get("retention_summary", {})

    return {
        "weekly": {
            "weeks": weeks,
            "series": weekly_series,
            "complete_week_count": int(behavior.get("complete_week_count", len(weeks))),
            "excluded_incomplete_weeks": list(behavior.get("excluded_incomplete_weeks", [])),
            "rule": str(behavior.get("weekly_trend_rule", "")),
        },
        "daily": daily_trend,
        "activity_purchase": {
            "tiers": tiers,
            "merged_rate": merged_rate,
            "total_active_users": total_active_users,
            "total_active_buyers": total_active_buyers,
            "excluded_direct_only_users": none_users,
        },
        "cart_association": {
            "scope": str(cart_assoc.get("scope", "")),
            "n": int(cart_assoc.get("n", 0)),
            "add_to_cart_n": int(cart_assoc.get("add_to_cart_n", 0)),
            "no_add_to_cart_n": int(cart_assoc.get("no_add_to_cart_n", 0)),
            "add_to_cart_rate": _num(cart_assoc.get("add_to_cart_rate"), 6),
            "no_add_to_cart_rate": _num(cart_assoc.get("no_add_to_cart_rate"), 6),
            "rate_difference": _num(cart_assoc.get("rate_difference"), 6),
            "ci95": [_num(v, 6) for v in cart_assoc.get("ci95", [])],
            "chi2": _num(cart_assoc.get("chi2"), 2),
            "p_value": cart_assoc.get("p_value"),
            "cramers_v": _num(cart_assoc.get("cramers_v"), 4),
            "interpretation": str(cart_assoc.get("interpretation", "")),
        },
        "transitions": {
            "cross_top10": cross_paths,
            "all_top10": all_paths,
            "rule": str(behavior.get("transition_rule", "")),
            "excluded_same_second_pairs": int(behavior.get("excluded_same_second_pairs", 0)),
            "excluded_over_gap_pairs": int(behavior.get("excluded_over_gap_pairs", 0)),
        },
        "retention": {
            "dates": ret_df["cohort_date_str"].tolist(),
            "cohort_users": [int(v) for v in ret_df["cohort_users"].tolist()],
            "retained_users_7d": [int(v) for v in ret_df["retained_users_7d"].tolist()],
            "rates": [round(float(v), 6) for v in ret_df["retention_rate_7d"].tolist()],
            "d7_weighted_rate": _num(ret_summary.get("d7_weighted_rate"), 6),
            "d7_unweighted_daily_mean": _num(ret_summary.get("d7_unweighted_daily_mean"), 6),
            "cohort_count": int(ret_summary.get("cohort_count", len(ret_df))),
            "left_censoring_note": str(ret_summary.get("left_censoring_note", "")),
        },
    }


def _build_modeling(growth: dict[str, Any]) -> dict[str, Any]:
    model_sec = growth.get("model", {})
    models = model_sec.get("models", {})
    selected_name = str(model_sec.get("selected_model", "logistic"))
    split = model_sec.get("split", {})
    early_stop = model_sec.get("early_stopping", {})

    comparison: list[dict[str, Any]] = []
    calibration: dict[str, list[dict[str, float]]] = {}
    stability: dict[str, list[dict[str, Any]]] = {}

    for key in ["logistic", "tree"]:
        if key not in models:
            continue
        val = models[key].get("validation", {})
        test = models[key].get("test", {})
        pos_rate = _num(test.get("positive_rate")) or 0.0
        prec10 = _num(test.get("precision_at_10")) or 0.0
        lift10 = round(prec10 / pos_rate, 4) if pos_rate > 0 else None
        comparison.append(
            {
                "key": key,
                "label": MODEL_LABELS.get(key, key),
                "is_selected": key == selected_name,
                "val_pr_auc": _num(val.get("pr_auc"), 6),
                "val_roc_auc": _num(val.get("roc_auc"), 6),
                "val_recall_at_10": _num(val.get("recall_at_10"), 6),
                "test_pr_auc": _num(test.get("pr_auc"), 6),
                "test_roc_auc": _num(test.get("roc_auc"), 6),
                "test_precision_at_10": _num(test.get("precision_at_10"), 6),
                "test_recall_at_10": _num(test.get("recall_at_10"), 6),
                "test_lift_at_10": lift10,
                "test_brier": _num(test.get("brier"), 6),
                "test_log_loss": _num(test.get("log_loss"), 6),
            }
        )
        calibration[key] = [
            {
                "pred": round(float(pt["mean_predicted"]), 6),
                "actual": round(float(pt["fraction_positive"]), 6),
            }
            for pt in test.get("calibration_curve", [])
        ]
        stability[key] = [
            {
                "window": str(seg["time_segment"])[:10],
                "n": int(seg["n"]),
                "positive_rate": round(float(seg["positive_rate"]), 6),
                "pr_auc": round(float(seg["pr_auc"]), 6),
                "roc_auc": round(float(seg["roc_auc"]), 6),
                "brier": round(float(seg["brier"]), 6),
            }
            for seg in test.get("time_segments", [])
        ]

    primary_exp = model_sec.get("explanation", {})
    lgb_exp = model_sec.get("lightgbm_explanation", {})

    def _format_imp(exp: dict[str, Any]) -> dict[str, Any]:
        items = [
            {
                "feature": row["feature"],
                "label": FEATURE_LABELS.get(row["feature"], row["feature"]),
                "importance": round(float(row["importance"]), 6),
            }
            for row in exp.get("global_importance", [])[:12]
        ]
        return {
            "method": str(exp.get("method", "")),
            "model_name": str(exp.get("model_name", "")),
            "items": items,
        }

    # Cluster-robust Logit OR & VIF
    stats = growth.get("statistics", {})
    vif_map = {
        row["feature"]: _num(row.get("vif"), 2)
        for row in (stats.get("vif", {}) or {}).get("features", [])
        if isinstance(row, dict) and "feature" in row
    }
    logit_rows = []
    for row in stats.get("features", []):
        feat = str(row["feature"])
        ci = row.get("ci95_or") or [None, None]
        ci_low = _num(ci[0], 4) if len(ci) >= 1 else None
        ci_high = _num(ci[1], 4) if len(ci) >= 2 else None
        sig = "不显著"
        if ci_low is not None and ci_high is not None:
            if ci_low > 1.0:
                sig = "正向显著"
            elif ci_high < 1.0:
                sig = "负向显著"
        logit_rows.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "coefficient": _num(row.get("coefficient"), 4),
                "odds_ratio": _num(row.get("odds_ratio"), 4),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "vif": vif_map.get(feat),
                "significance": sig,
            }
        )

    return {
        "feature_version": str(model_sec.get("feature_version", "")),
        "feature_count": len(model_sec.get("feature_columns", [])),
        "selected_model": selected_name,
        "selected_model_label": MODEL_LABELS.get(selected_name, selected_name),
        "selection_note": str(model_sec.get("selection_note", "")),
        "split": {
            "train_rows": int(split.get("train_rows", 0)),
            "valid_rows": int(split.get("valid_rows", 0)),
            "test_rows": int(split.get("test_rows", 0)),
            "train_end": str(split.get("train_end", ""))[:10],
            "valid_start": str(growth.get("validation_cutoff_start", ""))[:10],
            "test_start": str(split.get("test_start", ""))[:10],
        },
        "early_stopping": {
            "used": bool(early_stop.get("used", False)),
            "fit_rows": int(early_stop.get("fit_rows", 0)),
            "early_stop_rows": int(early_stop.get("early_stop_rows", 0)),
            "best_iteration": int(early_stop.get("best_iteration", 0)),
            "valid_used_for_early_stopping": bool(early_stop.get("valid_used_for_early_stopping", False)),
        },
        "comparison": comparison,
        "calibration": calibration,
        "stability": stability,
        "importance_primary": _format_imp(primary_exp),
        "importance_lgbm": _format_imp(lgb_exp),
        "statistics": {
            "model": str(stats.get("model", "")),
            "scope": str(stats.get("scope", "")),
            "cov_type": str(stats.get("cov_type", "")),
            "n": int(stats.get("n", 0)),
            "n_clusters": int(stats.get("n_clusters", 0)),
            "positive_rate": _num(stats.get("positive_rate"), 6),
            "dropped_collinear": [FEATURE_LABELS.get(f, f) for f in stats.get("dropped_collinear", [])],
            "dropped_redundant": [FEATURE_LABELS.get(f, f) for f in stats.get("dropped_redundant", [])],
            "vif_note": str((stats.get("vif") or {}).get("threshold_note", "")),
            "limitation": str(stats.get("limitation", "")),
            "rows": logit_rows,
        },
    }


def _build_operations(
    ab_plan: dict[str, Any],
    quality: dict[str, Any],
) -> dict[str, Any]:
    # Aggregate-only read from customers.parquet (strictly excluding customer_id/user_id)
    cols = [
        "user_segment",
        "recommendation_priority",
        "purchase_probability_7d",
        "propensity_band",
        "recommended_action",
    ]
    df = _read_parquet("customers.parquet", columns=cols)
    total_customers = int(len(df))

    # Priority summary
    prio_summary = []
    for prio in PRIORITIES:
        sub = df.loc[df["recommendation_priority"] == prio]
        cnt = int(len(sub))
        prio_summary.append(
            {
                "priority": prio,
                "count": cnt,
                "share": round(cnt / max(total_customers, 1), 6),
                "mean_prob": round(float(sub["purchase_probability_7d"].mean()), 6) if cnt else 0.0,
                "median_prob": round(float(sub["purchase_probability_7d"].median()), 6) if cnt else 0.0,
            }
        )

    # Propensity band summary
    band_order = ["前 10%", "其后 40%", "剩余 50%"]
    band_counts = df["propensity_band"].value_counts().to_dict()
    propensity_bands = [
        {
            "band": b,
            "count": int(band_counts.get(b, 0)),
            "share": round(int(band_counts.get(b, 0)) / max(total_customers, 1), 6),
        }
        for b in band_order
    ]

    # Segment x Priority crosstab + aggregated segment stats
    ct = pd.crosstab(df["user_segment"], df["recommendation_priority"])
    seg_totals = df["user_segment"].value_counts()
    segments_order = seg_totals.index.tolist()

    cross_rows = []
    for seg in segments_order:
        sub = df.loc[df["user_segment"] == seg]
        total_seg = int(seg_totals[seg])
        top_action = str(sub["recommended_action"].mode().iloc[0]) if not sub.empty else ""
        row_obj: dict[str, Any] = {
            "segment": str(seg),
            "total": total_seg,
            "share": round(total_seg / max(total_customers, 1), 6),
            "mean_prob": round(float(sub["purchase_probability_7d"].mean()), 6) if total_seg else 0.0,
            "primary_action": top_action,
        }
        for prio in PRIORITIES:
            c = int(ct.loc[seg, prio]) if (seg in ct.index and prio in ct.columns) else 0
            row_obj[prio] = c
            row_obj[f"{prio}_share"] = round(c / max(total_seg, 1), 6)
        cross_rows.append(row_obj)

    # Data quality audit summary
    before = quality.get("before_cleaning", {})
    sampling = quality.get("sampling", {})
    missing = quality.get("missing_rates", {})
    before_ev = before.get("event_counts", {})
    after_ev = quality.get("event_counts", {})

    event_audit = []
    for key in ["view", "search", "add_to_cart", "remove_from_cart", "purchase"]:
        b_cnt = int(before_ev.get(key, 0))
        a_cnt = int(after_ev.get(key, 0))
        removed = b_cnt - a_cnt
        event_audit.append(
            {
                "event_type": key,
                "label": EVENT_LABELS.get(key, key),
                "before": b_cnt,
                "after": a_cnt,
                "removed": removed,
                "removed_rate": round(removed / max(b_cnt, 1), 6),
            }
        )

    missing_audit = [
        {"field": field, "missing_rate": round(float(rate), 6)}
        for field, rate in missing.items()
    ]

    quality_summary = {
        "source": str(quality.get("source", "")),
        "start": str(quality.get("start", ""))[:10],
        "end": str(quality.get("end", ""))[:10],
        "input_rows": int(sampling.get("input_rows", 0)),
        "sampling_modulus": int(sampling.get("modulus", 0)),
        "sampling_method": str(sampling.get("method", "")),
        "before_rows": int(before.get("rows", 0)),
        "after_rows": int(quality.get("rows", 0)),
        "duplicate_rows_removed": int(quality.get("duplicate_rows_removed", 0)),
        "duplicate_rate_before": _num(before.get("duplicate_rate"), 6),
        "invalid_rows_removed": int(quality.get("invalid_rows_removed", 0)),
        "unknown_event_rows": int(quality.get("unknown_event_rows", 0)),
        "missing_timestamp_rows": int(quality.get("missing_timestamp_rows", 0)),
        "timestamp_anomaly_rows": int(quality.get("timestamp_anomaly_rows", 0)),
        "users": int(quality.get("users", 0)),
        "items": int(quality.get("items", 0)),
        "event_audit": event_audit,
        "missing_audit": missing_audit,
    }

    return {
        "total_customers": total_customers,
        "priority_summary": prio_summary,
        "propensity_bands": propensity_bands,
        "crosstab": cross_rows,
        "ab_plan": ab_plan,
        "data_quality": quality_summary,
    }


def build_payload() -> dict[str, Any]:
    growth = _read_json("growth_metrics.json")
    sql = _read_json("sql_analysis.json")
    behavior = _read_json("behavior_summary.json")
    quality = _read_json("data_quality.json")
    ab_plan = _read_json("ab_test_plan.json")
    cart_assoc = _read_json("cart_association.json")

    return {
        "overview": _build_overview(growth, sql),
        "behavior": _build_behavior(growth, behavior, sql, cart_assoc),
        "modeling": _build_modeling(growth),
        "operations": _build_operations(ab_plan, quality),
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>用户转化预测与智能运营决策系统 · 增长分析门户</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cdefs%3E%3ClinearGradient id='g' x1='0' y1='0' x2='1' y2='1'%3E%3Cstop offset='0%25' stop-color='%237C3AED'/%3E%3Cstop offset='100%25' stop-color='%230EA5E9'/%3E%3C/linearGradient%3E%3C/defs%3E%3Crect width='32' height='32' rx='9' fill='url(%23g)'/%3E%3Cpath d='M7 21.5L13 15.5L17.2 19L24.5 10.5' fill='none' stroke='%23FFFFFF' stroke-width='2.6' stroke-linecap='round' stroke-linejoin='round'/%3E%3Ccircle cx='24.5' cy='10.5' r='2.3' fill='%236EE7B7'/%3E%3C/svg%3E">
<style>
:root {
  --sidebar-w: 228px;
  --sidebar-bg: #F7F5FD;
  --sidebar-border: #EAE6F7;
  --canvas: #FFFFFF;
  --surface-tint: #F9F8FD;
  --surface-pill: #F2EFFA;
  --card: #FFFFFF;
  --border: #ECE8F6;
  --border-strong: #DDD6FE;

  --ink: #18181B;
  --ink-sub: #52525B;
  --ink-muted: #71717A;
  --ink-faint: #A1A1AA;

  --purple: #6D28D9;
  --purple-deep: #5B21B6;
  --purple-mid: #7C3AED;
  --purple-soft: #8B5CF6;
  --purple-pale: #C4B5FD;
  --purple-bg: #EDE9FE;
  --purple-wash: #F5F3FF;

  --emerald: #059669;
  --emerald-mid: #10B981;
  --emerald-pale: #6EE7B7;
  --emerald-bg: #ECFDF5;
  --emerald-border: #A7F3D0;

  --coral: #F97316;
  --coral-deep: #EA580C;
  --coral-soft: #FB923C;
  --coral-bg: #FFF7ED;
  --coral-border: #FED7AA;

  --cyan: #0EA5E9;
  --cyan-deep: #0284C7;
  --cyan-soft: #38BDF8;
  --cyan-bg: #F0F9FF;
  --cyan-border: #BAE6FD;

  --rose: #E11D48;
  --rose-soft: #FB7185;
  --rose-bg: #FFF1F2;
  --rose-border: #FECDD3;

  --radius: 14px;
  --radius-sm: 10px;
  --shadow-card: 0 1px 2px rgba(91, 33, 182, 0.03), 0 8px 24px -12px rgba(91, 33, 182, 0.09);
  --shadow-hover: 0 2px 6px rgba(91, 33, 182, 0.05), 0 12px 28px -12px rgba(91, 33, 182, 0.14);
}

* { box-sizing: border-box; }

html, body {
  margin: 0;
  padding: 0;
  background: var(--canvas);
  color: var(--ink);
  font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  font-size: 14px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}

.num, td.num, .kpi-value, .meta-val {
  font-variant-numeric: tabular-nums;
}

/* ==================== LAYOUT ==================== */
.app-shell {
  display: flex;
  min-height: 100vh;
  background: var(--canvas);
}

.sidebar {
  position: fixed;
  top: 0;
  left: 0;
  bottom: 0;
  width: var(--sidebar-w);
  background: var(--sidebar-bg);
  color: var(--ink);
  display: flex;
  flex-direction: column;
  padding: 18px 12px 14px;
  border-right: 1px solid var(--sidebar-border);
  z-index: 40;
  overflow-y: auto;
  transition: transform 0.22s ease;
}

.brand-row {
  display: flex;
  align-items: center;
  gap: 9px;
  padding: 2px 6px;
  margin-bottom: 4px;
}

.brand-badge {
  width: 30px;
  height: 30px;
  border-radius: 9px;
  background: linear-gradient(135deg, #7C3AED 0%, #6D28D9 58%, #0EA5E9 100%);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  box-shadow: 0 4px 12px -2px rgba(109, 40, 217, 0.32);
}

.brand-title {
  font-size: 13.5px;
  font-weight: 700;
  color: var(--ink);
  letter-spacing: -0.015em;
  line-height: 1.28;
}

.brand-sub {
  font-size: 11px;
  color: var(--ink-muted);
  padding: 0 6px;
  margin: 4px 0 18px;
  letter-spacing: 0.01em;
}

.nav-section-label {
  font-size: 10.5px;
  font-weight: 600;
  color: #8B80A8;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  padding: 0 10px;
  margin-bottom: 7px;
}

.nav-list {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.nav-btn {
  display: flex;
  align-items: center;
  gap: 9px;
  width: 100%;
  padding: 9px 10px;
  border: 1px solid transparent;
  border-radius: 10px;
  background: transparent;
  color: #4A4458;
  font-size: 13px;
  font-weight: 500;
  text-align: left;
  cursor: pointer;
  white-space: nowrap;
  transition: background 0.16s ease, color 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
}

.nav-btn:hover {
  background: #EFEBF9;
  color: var(--purple-deep);
}

.nav-btn.active {
  background: var(--purple-bg);
  border-color: #DDD6FE;
  color: var(--purple-deep);
  font-weight: 600;
  box-shadow: 0 1px 2px rgba(91, 33, 182, 0.06);
}

.nav-index {
  width: 20px;
  height: 20px;
  border-radius: 6px;
  background: #ECE7F8;
  color: #6D28D9;
  font-size: 11px;
  font-weight: 700;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  transition: all 0.16s ease;
}

.nav-btn.active .nav-index {
  background: var(--purple);
  color: #FFFFFF;
}

.sidebar-bottom {
  margin-top: auto;
  padding-top: 16px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.meta-panel {
  background: #FFFFFF;
  border: 1px solid var(--sidebar-border);
  border-radius: 12px;
  padding: 11px 11px;
  box-shadow: 0 1px 4px rgba(91, 33, 182, 0.04);
}

.meta-heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 10.5px;
  font-weight: 700;
  color: var(--purple-deep);
  letter-spacing: 0.04em;
  margin-bottom: 7px;
  padding-bottom: 6px;
  border-bottom: 1px solid #F2EFFA;
}

.meta-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--emerald-mid);
  box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.16);
}

.meta-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  line-height: 1.9;
  color: var(--ink-muted);
  white-space: nowrap;
}

.meta-row > span:first-child {
  flex-shrink: 0;
  white-space: nowrap;
}

.meta-val {
  color: var(--ink);
  font-weight: 600;
  font-size: 11px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.sidebar-foot {
  padding: 9px 10px 4px;
  font-size: 10.5px;
  line-height: 1.55;
  color: var(--ink-muted);
  border-top: 1px solid #EAE6F7;
}

.sidebar-foot ul {
  margin: 4px 0 0;
  padding-left: 14px;
}

.sidebar-foot li {
  margin-bottom: 2px;
}

/* ==================== MAIN WORKSPACE ==================== */
.main-wrap {
  flex: 1;
  margin-left: var(--sidebar-w);
  min-width: 0;
  background: var(--canvas);
  padding: 18px 24px 36px;
}

.main-inner {
  max-width: 1400px;
  margin: 0 auto;
}

.mobile-bar {
  display: none;
  align-items: center;
  justify-content: space-between;
  background: var(--sidebar-bg);
  color: var(--ink);
  border-bottom: 1px solid var(--sidebar-border);
  padding: 11px 16px;
  position: sticky;
  top: 0;
  z-index: 35;
}

.mobile-menu-btn {
  background: var(--purple-bg);
  border: 1px solid #DDD6FE;
  color: var(--purple-deep);
  border-radius: 8px;
  padding: 5px 11px;
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
}

.backdrop {
  display: none;
  position: fixed;
  inset: 0;
  background: rgba(24, 24, 27, 0.28);
  backdrop-filter: blur(2px);
  z-index: 38;
}

.backdrop.show { display: block; }

/* ==================== HERO SUMMARY BAND ==================== */
.hero-band {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  padding: 18px 22px;
  margin-bottom: 16px;
  border-radius: 16px;
  background: linear-gradient(122deg, #F5F1FF 0%, #FAF8FF 52%, #EDF9FD 100%);
  border: 1px solid #E9E2FA;
  position: relative;
  overflow: hidden;
}

.hero-band::after {
  content: "";
  position: absolute;
  right: -60px;
  top: -80px;
  width: 240px;
  height: 240px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(14, 165, 233, 0.10) 0%, rgba(14, 165, 233, 0) 70%);
  pointer-events: none;
}

.hero-title-wrap {
  position: relative;
  z-index: 1;
}

.hero-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  font-weight: 600;
  color: var(--purple-deep);
  letter-spacing: 0.03em;
  margin-bottom: 4px;
}

.page-title {
  margin: 0;
  font-size: 21px;
  font-weight: 700;
  color: var(--ink);
  letter-spacing: -0.025em;
  line-height: 1.25;
}

.page-subtitle {
  margin-top: 4px;
  font-size: 12.5px;
  color: var(--ink-sub);
}

.header-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  position: relative;
  z-index: 1;
}

.pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 11px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 500;
  background: rgba(255, 255, 255, 0.9);
  border: 1px solid var(--border);
  color: var(--ink-sub);
}

.pill .dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--emerald-mid);
}

.pill.purple { background: var(--purple-bg); border-color: #DDD6FE; color: var(--purple-deep); font-weight: 600; }
.pill.green { background: var(--emerald-bg); border-color: var(--emerald-border); color: var(--emerald); font-weight: 600; }
.pill.coral { background: var(--coral-bg); border-color: var(--coral-border); color: var(--coral-deep); font-weight: 600; }
.pill.cyan { background: var(--cyan-bg); border-color: var(--cyan-border); color: var(--cyan-deep); font-weight: 600; }

/* Error Banner */
.cdn-banner {
  display: none;
  background: var(--rose-bg);
  border: 1px solid var(--rose-border);
  color: #9F1239;
  padding: 12px 16px;
  border-radius: var(--radius-sm);
  margin-bottom: 16px;
  font-size: 13px;
}

/* Views */
.view-section { display: none; }
.view-section.active { display: block; animation: fadeIn 0.2s ease; }

@keyframes fadeIn {
  from { opacity: 0.4; transform: translateY(3px); }
  to { opacity: 1; transform: translateY(0); }
}

/* ==================== KPI GRIDS ==================== */
.kpi-grid-6 {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 16px;
}

.kpi-grid-4 {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 16px;
}

.kpi-grid-3 {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 16px;
}

.kpi-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 16px;
  box-shadow: var(--shadow-card);
  transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
  min-width: 0;
}

.kpi-card:hover {
  transform: translateY(-1px);
  box-shadow: var(--shadow-hover);
  border-color: var(--border-strong);
}

.kpi-label {
  font-size: 12px;
  font-weight: 500;
  color: var(--ink-muted);
  display: flex;
  align-items: center;
  gap: 7px;
  margin-bottom: 8px;
}

.kpi-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--purple);
  flex-shrink: 0;
}

.kpi-card.accent-emerald .kpi-dot { background: var(--emerald-mid); }
.kpi-card.accent-coral .kpi-dot { background: var(--coral); }
.kpi-card.accent-rose .kpi-dot { background: var(--rose); }
.kpi-card.accent-cyan .kpi-dot { background: var(--cyan); }
.kpi-card.accent-purple .kpi-dot { background: var(--purple); }
.kpi-card.accent-ink .kpi-dot { background: var(--ink); }

.kpi-value {
  font-size: 22px;
  font-weight: 700;
  color: var(--ink);
  letter-spacing: -0.025em;
  line-height: 1.2;
}

.kpi-value.emerald { color: var(--emerald); }
.kpi-value.purple { color: var(--purple-deep); }
.kpi-value.coral { color: var(--coral-deep); }
.kpi-value.rose { color: var(--rose); }
.kpi-value.cyan { color: var(--cyan-deep); }

.kpi-note {
  margin-top: 6px;
  font-size: 11.5px;
  color: var(--ink-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.kpi-progress {
  margin-top: 8px;
  height: 4px;
  background: var(--surface-pill);
  border-radius: 999px;
  overflow: hidden;
}

.kpi-progress > span {
  display: block;
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, var(--purple) 0%, var(--cyan) 100%);
}

.kpi-card.accent-emerald .kpi-progress > span { background: linear-gradient(90deg, var(--emerald-mid), #34D399); }
.kpi-card.accent-coral .kpi-progress > span { background: linear-gradient(90deg, var(--coral), #FDBA74); }
.kpi-card.accent-rose .kpi-progress > span { background: linear-gradient(90deg, var(--rose), var(--rose-soft)); }
.kpi-card.accent-cyan .kpi-progress > span { background: linear-gradient(90deg, var(--cyan), #7DD3FC); }

/* ==================== GRID & CARDS ==================== */
.grid-2 {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
  margin-bottom: 16px;
}

.grid-2-wide-left {
  display: grid;
  grid-template-columns: 1.08fr 0.92fr;
  gap: 16px;
  margin-bottom: 16px;
}

.grid-ops-split {
  display: grid;
  grid-template-columns: 0.94fr 1.06fr;
  gap: 16px;
  margin-bottom: 16px;
}

.grid-1 {
  margin-bottom: 16px;
}

.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px 20px;
  box-shadow: var(--shadow-card);
  min-width: 0;
}

.card-head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 12px;
}

.card-title {
  font-size: 14.5px;
  font-weight: 650;
  color: var(--ink);
  letter-spacing: -0.01em;
  line-height: 1.35;
}

.card-subtitle {
  font-size: 12px;
  color: var(--ink-muted);
  margin-top: 2px;
}

.card-caption {
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px solid #F2EFFA;
  font-size: 12px;
  color: var(--ink-muted);
  line-height: 1.6;
}

/* ==================== SEGMENTED CONTROLS ==================== */
.seg-group {
  display: inline-flex;
  background: var(--surface-pill);
  border: 1px solid #E6E0F5;
  border-radius: 999px;
  padding: 3px;
  gap: 2px;
}

.seg-btn {
  border: none;
  background: transparent;
  color: var(--ink-sub);
  font-size: 11.5px;
  font-weight: 500;
  padding: 4px 11px;
  border-radius: 999px;
  cursor: pointer;
  transition: all 0.16s ease;
  white-space: nowrap;
}

.seg-btn:hover {
  color: var(--purple-deep);
}

.seg-btn.active {
  background: #FFFFFF;
  color: var(--purple-deep);
  box-shadow: 0 1px 3px rgba(91, 33, 182, 0.12);
  font-weight: 600;
}

.checkbox-label {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 12px;
  font-weight: 500;
  color: var(--ink-sub);
  cursor: pointer;
  user-select: none;
  background: var(--surface-tint);
  border: 1px solid var(--border);
  padding: 5px 11px;
  border-radius: 999px;
}

.checkbox-label input {
  accent-color: var(--purple);
  cursor: pointer;
  margin: 0;
}

/* ==================== CHARTS ==================== */
.chart-box {
  width: 100%;
  height: 310px;
}
.chart-box.tall { height: 360px; }
.chart-box.short { height: 270px; }
.chart-box.compact { height: 245px; }
.chart-box.xl { height: 390px; }

/* ==================== TABLES ==================== */
.table-wrap {
  width: 100%;
  overflow-x: auto;
}

.table-scroll {
  max-height: 375px;
  overflow-y: auto;
  border: 1px solid var(--border);
  border-radius: 10px;
}

table.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}

table.data-table thead th {
  position: sticky;
  top: 0;
  background: var(--surface-tint);
  color: #4A4458;
  font-weight: 600;
  font-size: 11.5px;
  text-align: left;
  padding: 9px 11px;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
  z-index: 2;
}

table.data-table thead th.num,
table.data-table tbody td.num {
  text-align: right;
}

table.data-table tbody td {
  padding: 9px 11px;
  border-bottom: 1px solid #F3F0FA;
  color: var(--ink);
  vertical-align: middle;
}

table.data-table tbody tr:last-child td {
  border-bottom: none;
}

table.data-table tbody tr:hover {
  background: #FAF8FE;
}

table.data-table tbody tr.row-selected {
  background: #FAF7FF;
}

table.data-table th.sortable {
  cursor: pointer;
  user-select: none;
}

table.data-table th.sortable:hover {
  color: var(--purple);
}

.badge {
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  white-space: nowrap;
}

.badge-purple { background: var(--purple-bg); color: var(--purple-deep); }
.badge-emerald { background: var(--emerald-bg); color: var(--emerald); }
.badge-coral { background: var(--coral-bg); color: var(--coral-deep); }
.badge-cyan { background: var(--cyan-bg); color: var(--cyan-deep); }
.badge-rose { background: var(--rose-bg); color: var(--rose); }
.badge-slate { background: var(--surface-pill); color: var(--ink-sub); }

.table-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 10px;
}

.search-input {
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 6px 13px;
  font-size: 12px;
  color: var(--ink);
  background: var(--surface-tint);
  min-width: 185px;
  outline: none;
  transition: all 0.15s ease;
}

.search-input:focus {
  background: #FFFFFF;
  border-color: var(--purple-soft);
  box-shadow: 0 0 0 3px rgba(109, 40, 217, 0.10);
}

/* Inline progress bar in tables */
.bar-cell {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 8px;
}

.mini-bar {
  width: 66px;
  height: 6px;
  background: #EFEBF9;
  border-radius: 999px;
  overflow: hidden;
  flex-shrink: 0;
}

.mini-bar-fill {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, var(--purple) 0%, var(--purple-soft) 100%);
}

.mini-bar-fill.emerald {
  background: linear-gradient(90deg, var(--emerald) 0%, var(--emerald-mid) 100%);
}

.mini-bar-fill.coral {
  background: linear-gradient(90deg, var(--coral-deep) 0%, var(--coral-soft) 100%);
}

/* Stat Callout & AB Plan */
.callout-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin-top: 12px;
}

.callout-item {
  background: var(--surface-tint);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 12px;
}

.callout-k {
  font-size: 11px;
  color: var(--ink-muted);
}

.callout-v {
  font-size: 14.5px;
  font-weight: 700;
  color: var(--ink);
  margin-top: 3px;
  font-variant-numeric: tabular-nums;
}

.ab-spec-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
  margin-top: 12px;
}

.ab-spec {
  background: var(--surface-tint);
  border: 1px solid var(--border);
  border-radius: 11px;
  padding: 12px 14px;
  font-size: 12.5px;
  color: var(--ink-sub);
  line-height: 1.55;
}

.ab-spec strong {
  display: block;
  font-size: 11.5px;
  color: var(--purple-deep);
  font-weight: 600;
  margin-bottom: 4px;
}

.ab-warn {
  margin-top: 12px;
  background: var(--coral-bg);
  border: 1px solid var(--coral-border);
  color: #9A3412;
  border-radius: 11px;
  padding: 11px 14px;
  font-size: 12.5px;
  line-height: 1.6;
}

.guardrail-list {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 6px;
}

code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 11.5px;
  background: var(--purple-wash);
  color: var(--purple-deep);
  padding: 1px 6px;
  border-radius: 5px;
}

/* ==================== RESPONSIVE ==================== */
@media (max-width: 1280px) {
  .kpi-grid-6 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}

@media (max-width: 1060px) {
  .grid-2, .grid-2-wide-left, .grid-ops-split { grid-template-columns: 1fr; }
  .kpi-grid-4, .callout-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .ab-spec-grid { grid-template-columns: 1fr; }
}

@media (max-width: 860px) {
  .mobile-bar { display: flex; }
  .sidebar { transform: translateX(-100%); }
  .sidebar.open { transform: translateX(0); box-shadow: 4px 0 28px rgba(91, 33, 182, 0.14); }
  .main-wrap { margin-left: 0; padding: 14px 14px 28px; }
  .kpi-grid-6, .kpi-grid-3 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (max-width: 520px) {
  .kpi-grid-6, .kpi-grid-4, .kpi-grid-3, .callout-grid { grid-template-columns: 1fr; }
  .hero-band { padding: 15px 16px; }
}
</style>
</head>
<body>

<div class="mobile-bar">
  <div style="font-weight:700;font-size:14px;color:#18181B;">用户转化预测与智能运营决策系统</div>
  <button class="mobile-menu-btn" id="mobileMenuBtn" type="button">导航</button>
</div>
<div class="backdrop" id="sidebarBackdrop"></div>

<div class="app-shell">
  <aside class="sidebar" id="sidebar">
    <div class="brand-row">
      <div class="brand-badge" aria-hidden="true">
        <svg width="17" height="17" viewBox="0 0 24 24" fill="none">
          <path d="M4 17.5L9.5 12L13.5 15.5L20 7.5" stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
          <circle cx="20" cy="7.5" r="2.2" fill="#6EE7B7"/>
        </svg>
      </div>
      <div class="brand-title">用户转化预测与<br>智能运营决策系统</div>
    </div>
    <div class="brand-sub">增长漏斗 · 行为留存 · 倾向建模</div>

    <div class="nav-section-label">分析视图</div>
    <nav class="nav-list" id="navList">
      <button class="nav-btn active" data-view="overview" type="button">
        <span class="nav-index">1</span><span>项目总览与漏斗</span>
      </button>
      <button class="nav-btn" data-view="behavior" type="button">
        <span class="nav-index">2</span><span>行为趋势与留存</span>
      </button>
      <button class="nav-btn" data-view="modeling" type="button">
        <span class="nav-index">3</span><span>建模评估与统计解释</span>
      </button>
      <button class="nav-btn" data-view="operations" type="button">
        <span class="nav-index">4</span><span>运营分层与 A/B 规划</span>
      </button>
    </nav>

    <div class="sidebar-bottom">
      <div class="meta-panel" id="sidebarMeta"></div>
      <div class="sidebar-foot" id="sidebarFoot"></div>
    </div>
  </aside>

  <main class="main-wrap">
    <div class="main-inner">
      <div class="cdn-banner" id="cdnBanner">
        图表引擎 Apache ECharts 未能从 CDN 加载（已依次尝试 jsDelivr、unpkg、cdnjs）。请检查网络连接后刷新页面；下方统计表格与 KPI 仍可正常查阅。
      </div>

      <!-- VIEW 1: OVERVIEW -->
      <section class="view-section active" id="view-overview">
        <div class="hero-band">
          <div class="hero-title-wrap">
            <div class="hero-eyebrow">OVERVIEW · RECSYS 2025 GROWTH ANALYTICS</div>
            <h1 class="page-title">项目总览与顺序转化漏斗</h1>
            <div class="page-subtitle" id="overviewSubtitle"></div>
          </div>
          <div class="header-pills" id="overviewPills"></div>
        </div>

        <div class="kpi-grid-6" id="overviewKpis"></div>

        <div class="grid-2-wide-left">
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">PostgreSQL 顺序转化漏斗（浏览 → 加购 → 购买）</div>
                <div class="card-subtitle">严格按时间顺序完成前一环节后到达下一环节的独立用户数</div>
              </div>
              <span class="badge badge-purple" id="funnelEngineBadge">POSTGRESQL</span>
            </div>
            <div class="chart-box short" id="chartFunnel"></div>
            <div class="table-wrap" style="margin-top:8px;">
              <table class="data-table" id="tableFunnel"></table>
            </div>
          </div>

          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">RFM 用户分层分布</div>
                <div class="card-subtitle" id="rfmSubtitle"></div>
              </div>
              <span class="badge badge-emerald">最新打分切面</span>
            </div>
            <div class="chart-box" id="chartRfm"></div>
            <div class="card-caption">
              口径说明：日志无真实交易金额字段，以历史购买频次与价格分位桶作为分层代理；浅层浏览访客占主体，高意向加购待转化与复购客群为优先触达对象。
            </div>
          </div>
        </div>

        <div class="grid-1">
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">5 类行为独立 UV 对比</div>
                <div class="card-subtitle">全观测期内触发各行为类型的独立用户数（不限顺序）与对应事件总量</div>
              </div>
              <span class="badge badge-cyan">全量 5 类事件</span>
            </div>
            <div class="chart-box short" id="chartUv"></div>
            <div class="card-caption" id="uvCaption"></div>
          </div>
        </div>
      </section>

      <!-- VIEW 2: BEHAVIOR -->
      <section class="view-section" id="view-behavior">
        <div class="hero-band">
          <div class="hero-title-wrap">
            <div class="hero-eyebrow">BEHAVIOR &amp; RETENTION · COHORT &amp; JOURNEY</div>
            <h1 class="page-title">行为趋势、流转路径与留存分析</h1>
            <div class="page-subtitle">周度高意向 UV 与日度全量事件走势、活跃分层转化差异、有效会话流转及 D7 留存追踪</div>
          </div>
          <div class="header-pills">
            <span class="pill coral">19 完整自然周</span>
            <span class="pill cyan">140 天日度序列</span>
            <span class="pill green">D7 留存队列</span>
          </div>
        </div>

        <div class="grid-1">
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title" id="trendCardTitle">19 个完整自然周高意向行为 UV 趋势</div>
                <div class="card-subtitle" id="trendCardSub">按完整自然周聚合搜索、加购、购买独立用户数，剔除首尾不完整周</div>
              </div>
              <div class="seg-group" id="trendModeGroup">
                <button class="seg-btn active" data-mode="weekly" type="button">19 周高意向 UV</button>
                <button class="seg-btn" data-mode="daily" type="button">全量日趋势双轴</button>
              </div>
            </div>
            <div class="chart-box tall" id="chartTrend"></div>
            <div class="card-caption" id="trendCaption"></div>
          </div>
        </div>

        <div class="grid-2">
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">活跃层级购买率（含合并基线）</div>
                <div class="card-subtitle" id="activitySub"></div>
              </div>
              <span class="badge badge-coral">加购关联 χ² 验证</span>
            </div>
            <div class="chart-box" id="chartActivity"></div>
            <div class="callout-grid" id="cartAssocGrid"></div>
            <div class="card-caption" id="activityCaption"></div>
          </div>

          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">相邻行为流转 Top-10</div>
                <div class="card-subtitle">仅统计 0 &lt; Δt ≤ 24 小时内的有效相邻事件对</div>
              </div>
              <label class="checkbox-label">
                <input type="checkbox" id="chkExcludeSame" checked>
                <span>排除同类连续重复</span>
              </label>
            </div>
            <div class="chart-box" id="chartPaths"></div>
            <div class="card-caption" id="pathsCaption"></div>
          </div>
        </div>

        <div class="grid-1">
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">D7 活跃留存曲线</div>
                <div class="card-subtitle" id="retentionSub"></div>
              </div>
              <span class="badge badge-emerald" id="retentionBadge"></span>
            </div>
            <div class="chart-box" id="chartRetention"></div>
            <div class="card-caption" id="retentionCaption"></div>
          </div>
        </div>
      </section>

      <!-- VIEW 3: MODELING -->
      <section class="view-section" id="view-modeling">
        <div class="hero-band">
          <div class="hero-title-wrap">
            <div class="hero-eyebrow">MODELING &amp; INTERPRETABILITY · TIME-SPLIT VALIDATION</div>
            <h1 class="page-title">建模离线评估与统计可解释性</h1>
            <div class="page-subtitle">严格时间窗切分（间隔 7 天隔离标签泄漏）、概率校准、分窗稳定性及聚类稳健 Logit 归因</div>
          </div>
          <div class="header-pills">
            <span class="pill purple" id="modelingHeroPill">主选模型</span>
            <span class="pill green">7 天泄漏隔离带</span>
          </div>
        </div>

        <div class="kpi-grid-3" id="splitKpis"></div>

        <div class="grid-1">
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">模型离线评估明细表</div>
                <div class="card-subtitle" id="modelTableSub"></div>
              </div>
              <span class="badge badge-purple" id="selectedModelBadge"></span>
            </div>
            <div class="table-wrap">
              <table class="data-table" id="tableModelCompare"></table>
            </div>
            <div class="card-caption" id="earlyStopCaption"></div>
          </div>
        </div>

        <div class="grid-2">
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">逻辑回归 vs LightGBM 指标对比</div>
                <div class="card-subtitle" id="modelCompSub"></div>
              </div>
              <div class="seg-group" id="modelMetricGroup">
                <button class="seg-btn active" data-group="sparse" type="button">稀疏排序</button>
                <button class="seg-btn" data-group="global" type="button">全局区分</button>
              </div>
            </div>
            <div class="chart-box" id="chartModelCompare"></div>
          </div>

          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">测试集十分位校准曲线</div>
                <div class="card-subtitle">预测概率均值 vs 实际购买率（灰虚线为理想校准对角线 y = x）</div>
              </div>
            </div>
            <div class="chart-box" id="chartCalibration"></div>
          </div>
        </div>

        <div class="grid-1">
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">测试期分窗稳定性（3 个 7 天窗口）</div>
                <div class="card-subtitle">跨时间切面监控模型性能衰减风险，仅用于报告不参与选模</div>
              </div>
              <div class="seg-group" id="stabilityMetricGroup">
                <button class="seg-btn active" data-metric="pr_auc" type="button">PR-AUC</button>
                <button class="seg-btn" data-metric="roc_auc" type="button">ROC-AUC</button>
              </div>
            </div>
            <div class="chart-box compact" id="chartStability"></div>
          </div>
        </div>

        <div class="grid-2">
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title" id="impCardTitle">主模型特征重要性 Top-12</div>
                <div class="card-subtitle" id="impCardSub"></div>
              </div>
              <div class="seg-group" id="impModelGroup">
                <button class="seg-btn active" data-imp="primary" type="button">逻辑回归</button>
                <button class="seg-btn" data-imp="lgbm" type="button">LightGBM</button>
              </div>
            </div>
            <div class="chart-box xl" id="chartImportance"></div>
          </div>

          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">聚类稳健 Logit OR 与共线性诊断（VIF）</div>
                <div class="card-subtitle" id="logitSub"></div>
              </div>
            </div>
            <div class="table-toolbar">
              <input class="search-input" id="logitSearch" type="text" placeholder="按特征名称筛选…">
              <div class="seg-group" id="logitFilterGroup">
                <button class="seg-btn active" data-filter="all" type="button">全部</button>
                <button class="seg-btn" data-filter="sig" type="button">显著项</button>
                <button class="seg-btn" data-filter="vif5" type="button">VIF &gt; 5</button>
              </div>
            </div>
            <div class="table-scroll">
              <table class="data-table" id="tableLogit"></table>
            </div>
            <div class="card-caption" id="logitCaption"></div>
          </div>
        </div>
      </section>

      <!-- VIEW 4: OPERATIONS -->
      <section class="view-section" id="view-operations">
        <div class="hero-band">
          <div class="hero-title-wrap">
            <div class="hero-eyebrow">OPERATIONS &amp; EXPERIMENTATION · SEGMENTATION &amp; QA</div>
            <h1 class="page-title">运营分层策略、A/B 规划与数据质量审计</h1>
            <div class="page-subtitle">触达优先级与 RFM 交叉结构、上线前 A/B 样本量规划及数据清洗全流程审计</div>
          </div>
          <div class="header-pills">
            <span class="pill purple">聚合口径 · 无明文 ID</span>
            <span class="pill coral">上线前实验估算</span>
          </div>
        </div>

        <div class="kpi-grid-4" id="opsKpis"></div>

        <div class="grid-ops-split">
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">触达优先级 × RFM 交叉分布</div>
                <div class="card-subtitle" id="crosstabSub"></div>
              </div>
              <div class="seg-group" id="crosstabModeGroup">
                <button class="seg-btn active" data-mode="count" type="button">客户人数</button>
                <button class="seg-btn" data-mode="share" type="button">分层内占比</button>
              </div>
            </div>
            <div class="chart-box tall" id="chartCrosstab"></div>
          </div>

          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">RFM 分层运营汇总（聚合口径）</div>
                <div class="card-subtitle">仅展示群体级人数、均值倾向与主推策略，不含任何用户明文标识</div>
              </div>
            </div>
            <div class="table-wrap">
              <table class="data-table" id="tableCrosstab"></table>
            </div>
          </div>
        </div>

        <div class="grid-1">
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">A/B 上线实验样本量规划（待执行）</div>
                <div class="card-subtitle" id="abSub"></div>
              </div>
              <span class="badge badge-coral">离线规划估算 · 非线上结论</span>
            </div>
            <div class="kpi-grid-4" id="abKpis" style="margin-bottom:0;"></div>
            <div class="ab-spec-grid" id="abSpecs"></div>
            <div class="ab-warn" id="abWarn"></div>
          </div>
        </div>

        <div class="grid-1">
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">数据质量审计摘要</div>
                <div class="card-subtitle" id="dqSub"></div>
              </div>
              <span class="badge badge-emerald">清洗后重复 0 · 异常 0</span>
            </div>
            <div class="kpi-grid-4" id="dqKpis"></div>
            <div class="grid-2" style="margin-bottom:0;">
              <div class="table-wrap">
                <table class="data-table" id="tableDqEvents"></table>
              </div>
              <div class="table-wrap">
                <table class="data-table" id="tableDqMissing"></table>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  </main>
</div>

<script id="portal-data" type="application/json">__PORTAL_DATA__</script>
<script>
(function () {
  "use strict";

  var DATA = JSON.parse(document.getElementById("portal-data").textContent);

  var COLORS = {
    ink: "#18181B",
    inkSub: "#52525B",
    inkMuted: "#71717A",
    purple: "#6D28D9",
    purpleDeep: "#5B21B6",
    purpleMid: "#7C3AED",
    purpleSoft: "#8B5CF6",
    purpleLight: "#A78BFA",
    purplePale: "#C4B5FD",
    emerald: "#059669",
    emeraldMid: "#10B981",
    emeraldPale: "#6EE7B7",
    coral: "#F97316",
    coralDeep: "#EA580C",
    coralSoft: "#FB923C",
    cyan: "#0EA5E9",
    cyanDeep: "#0284C7",
    cyanSoft: "#38BDF8",
    cyanPale: "#7DD3FC",
    rose: "#E11D48",
    roseSoft: "#FB7185",
    slate: "#94A3B8",
    gridLine: "#EFEBF8",
    axisLine: "#DCD5EC"
  };

  var TOOLTIP_STYLE = {
    backgroundColor: "rgba(255, 255, 255, 0.98)",
    borderColor: "#E5DFF5",
    borderWidth: 1,
    padding: [10, 13],
    textStyle: { color: "#18181B", fontSize: 12 },
    extraCssText: "border-radius:10px;box-shadow:0 8px 24px -6px rgba(91,33,182,0.16);"
  };

  var charts = {};
  var renderedViews = {};
  var activeView = "overview";
  var echartsReady = false;

  var state = {
    trendMode: "weekly",
    excludeSamePath: true,
    modelMetricGroup: "sparse",
    stabilityMetric: "pr_auc",
    impMode: "primary",
    logitSearch: "",
    logitFilter: "all",
    logitSortKey: "odds_ratio",
    logitSortAsc: false,
    crosstabMode: "count"
  };

  function fmtInt(v) {
    if (v === null || v === undefined || isNaN(v)) return "—";
    return Math.round(Number(v)).toLocaleString("en-US");
  }

  function fmtPct(v, digits) {
    if (v === null || v === undefined || isNaN(v)) return "—";
    var d = digits === undefined ? 2 : digits;
    return (Number(v) * 100).toFixed(d) + "%";
  }

  function fmtNum(v, digits) {
    if (v === null || v === undefined || isNaN(v)) return "—";
    return Number(v).toFixed(digits === undefined ? 4 : digits);
  }

  function fmtCompact(v) {
    var n = Number(v);
    if (!isFinite(n)) return "";
    if (Math.abs(n) >= 1000000) return (n / 1000000).toFixed(1).replace(/\.0$/, "") + "M";
    if (Math.abs(n) >= 1000) return (n / 1000).toFixed(1).replace(/\.0$/, "") + "k";
    return String(n);
  }

  function escHtml(s) {
    return String(s === null || s === undefined ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function tooltipOpt(extra) {
    return Object.assign({}, TOOLTIP_STYLE, extra || {});
  }

  function getChart(id) {
    if (!echartsReady || !window.echarts) return null;
    var el = document.getElementById(id);
    if (!el) return null;
    if (!charts[id]) {
      charts[id] = window.echarts.init(el, null, { renderer: "canvas" });
    }
    return charts[id];
  }

  function resizeActiveCharts() {
    Object.keys(charts).forEach(function (id) {
      var el = document.getElementById(id);
      if (el && el.offsetParent !== null) {
        charts[id].resize();
      }
    });
  }

  function meanOf(arr) {
    if (!arr || !arr.length) return 0;
    var sum = 0;
    for (var i = 0; i < arr.length; i++) sum += Number(arr[i] || 0);
    return sum / arr.length;
  }

  /* ==================== SIDEBAR & STATIC DOM ==================== */
  function initChrome() {
    var ov = DATA.overview;
    var shortRange = ov.date_range[0] + " ~ " + (ov.date_range[1] ? ov.date_range[1].slice(5) : "");
    var fullRange = ov.date_range[0] + " ~ " + ov.date_range[1];
    var metaHtml = ""
      + "<div class='meta-heading'><span>数据集摘要</span><span class='meta-dot' title='离线真实产物'></span></div>"
      + "<div class='meta-row'><span>数据来源</span><span class='meta-val'>RecSys 2025</span></div>"
      + "<div class='meta-row' title='" + escHtml(fullRange) + "'><span>观测期</span><span class='meta-val'>" + escHtml(shortRange) + "</span></div>"
      + "<div class='meta-row'><span>清洗事件</span><span class='meta-val'>" + fmtInt(ov.rows) + "</span></div>"
      + "<div class='meta-row'><span>独立用户</span><span class='meta-val'>" + fmtInt(ov.users) + "</span></div>"
      + "<div class='meta-row'><span>主选模型</span><span class='meta-val' style='color:" + COLORS.purpleDeep + "'>" + escHtml(ov.selected_model_label) + "</span></div>"
      + "<div class='meta-row'><span>打分切面</span><span class='meta-val'>" + escHtml(ov.scoring_cutoff) + "</span></div>";
    document.getElementById("sidebarMeta").innerHTML = metaHtml;

    var lims = ov.limitations || [];
    var footHtml = "<div style='font-weight:600;color:#52525B;'>数据与口径提示</div><ul>"
      + lims.map(function (t) { return "<li>" + escHtml(t) + "</li>"; }).join("")
      + "</ul>";
    document.getElementById("sidebarFoot").innerHTML = footHtml;
  }

  /* ==================== VIEW 1: OVERVIEW ==================== */
  function populateOverviewDom() {
    var ov = DATA.overview;
    document.getElementById("overviewSubtitle").textContent =
      "数据源：" + ov.source + " · 观测周期 " + ov.date_range[0] + " 至 " + ov.date_range[1]
      + " · 未来 " + ov.prediction_days + " 天购买倾向预测（截至 " + ov.prediction_end + "）";

    document.getElementById("overviewPills").innerHTML = ""
      + "<span class='pill green'><span class='dot'></span>离线真实产物</span>"
      + "<span class='pill purple'>主选模型：" + escHtml(ov.selected_model_label) + "</span>"
      + "<span class='pill cyan'>特征快照 " + fmtInt(ov.snapshot_count) + " 条</span>";

    var prioShare = ov.priority_high_count / Math.max(ov.scoring_rows, 1);
    var kpis = [
      { label: "清洗后事件总量", val: fmtInt(ov.rows), note: ov.date_range[0] + " ~ " + ov.date_range[1], cls: "accent-ink", vcls: "", pct: 100 },
      { label: "覆盖独立用户数", val: fmtInt(ov.users), note: "特征快照 " + fmtInt(ov.snapshot_count) + " 条", cls: "accent-cyan", vcls: "cyan", pct: 86 },
      { label: "测试集 PR-AUC", val: fmtNum(ov.test_pr_auc, 4), note: "按验证 PR-AUC 选定" + ov.selected_model_label, cls: "accent-purple", vcls: "purple", pct: Math.min(100, (ov.test_pr_auc || 0) * 1000) },
      { label: "测试集 ROC-AUC", val: fmtNum(ov.test_roc_auc, 4), note: "Top-10% 召回率 " + fmtPct(ov.top_k_recall, 1), cls: "accent-purple", vcls: "", pct: (ov.test_roc_auc || 0) * 100 },
      { label: "Top-10% Lift", val: fmtNum(ov.lift_at_10, 2) + "×", note: "精确率 " + fmtPct(ov.top_k_precision, 2) + " vs 基线 " + fmtPct(ov.baseline_positive_rate, 2), cls: "accent-emerald", vcls: "emerald", pct: Math.min(100, (ov.lift_at_10 || 0) * 12) },
      { label: "待运营客户数", val: fmtInt(ov.scoring_rows), note: "优先触达 " + fmtInt(ov.priority_high_count) + " 人（" + fmtPct(prioShare, 1) + "）", cls: "accent-coral", vcls: "coral", pct: Math.max(12, prioShare * 100 * 3) }
    ];
    document.getElementById("overviewKpis").innerHTML = kpis.map(function (k) {
      return "<div class='kpi-card " + k.cls + "'>"
        + "<div class='kpi-label'><span class='kpi-dot'></span><span>" + escHtml(k.label) + "</span></div>"
        + "<div class='kpi-value " + k.vcls + "'>" + escHtml(k.val) + "</div>"
        + "<div class='kpi-note'>" + escHtml(k.note) + "</div>"
        + "<div class='kpi-progress'><span style='width:" + k.pct.toFixed(1) + "%'></span></div>"
        + "</div>";
    }).join("");

    document.getElementById("funnelEngineBadge").textContent = ov.sql_engine.toUpperCase();
    document.getElementById("rfmSubtitle").textContent = "待运营客户共计 " + fmtInt(ov.scoring_rows) + " 人（7 类 RFM 行为分层）";

    var fHead = "<thead><tr><th>漏斗阶段</th><th class='num'>到达用户数</th><th class='num'>阶段转化率</th><th class='num'>整体转化率</th></tr></thead>";
    var fBody = "<tbody>" + ov.funnel.map(function (r) {
      return "<tr>"
        + "<td><strong>" + escHtml(r.label) + "</strong></td>"
        + "<td class='num'>" + fmtInt(r.reached_users) + "</td>"
        + "<td class='num'><div class='bar-cell'><span>" + fmtPct(r.stage_rate, 2) + "</span><span class='mini-bar'><span class='mini-bar-fill' style='width:" + (r.stage_rate * 100).toFixed(1) + "%'></span></span></div></td>"
        + "<td class='num'><div class='bar-cell'><span>" + fmtPct(r.overall_rate, 2) + "</span><span class='mini-bar'><span class='mini-bar-fill emerald' style='width:" + (r.overall_rate * 100).toFixed(1) + "%'></span></span></div></td>"
        + "</tr>";
    }).join("") + "</tbody>";
    document.getElementById("tableFunnel").innerHTML = fHead + fBody;

    var purchaseUv = (ov.behavior_uv.find(function (x) { return x.event_type === "purchase"; }) || {}).unique_users || 0;
    var funnelPurchase = (ov.funnel.find(function (x) { return x.event_type === "purchase"; }) || {}).reached_users || 0;
    document.getElementById("uvCaption").textContent =
      "注：购买独立 UV 为 " + fmtInt(purchaseUv) + " 人，高于顺序漏斗购买人数（" + fmtInt(funnelPurchase)
      + " 人），差异源于部分复购或直接下单用户在当前观测窗口内未经历前置“浏览 → 加购”完整顺序。";
  }

  function renderOverviewCharts() {
    var ov = DATA.overview;

    // 1. Sequential Funnel Chart
    var chFunnel = getChart("chartFunnel");
    if (chFunnel) {
      var funnelColors = [COLORS.purpleSoft, COLORS.cyan, COLORS.emeraldMid];
      chFunnel.setOption({
        tooltip: tooltipOpt({
          trigger: "item",
          confine: true,
          formatter: function (p) {
            var d = p.data.raw;
            return "<strong style='color:" + COLORS.purpleDeep + "'>" + escHtml(d.label) + "</strong><br/>"
              + "到达用户数：" + fmtInt(d.reached_users) + "<br/>"
              + "阶段转化率：" + fmtPct(d.stage_rate, 2) + "<br/>"
              + "整体转化率：" + fmtPct(d.overall_rate, 2);
          }
        }),
        legend: {
          bottom: 4,
          left: "center",
          itemWidth: 11,
          itemHeight: 11,
          icon: "roundRect",
          itemGap: 18,
          textStyle: { color: COLORS.inkSub, fontSize: 12 }
        },
        series: [{
          name: "顺序漏斗",
          type: "funnel",
          left: "7%",
          right: "7%",
          top: 14,
          bottom: 42,
          minSize: "28%",
          maxSize: "92%",
          sort: "none",
          gap: 5,
          label: {
            show: true,
            position: "inside",
            color: "#FFFFFF",
            fontWeight: 600,
            fontSize: 12.5,
            formatter: function (p) {
              var d = p.data.raw;
              return d.label + "  " + fmtInt(d.reached_users) + " (" + fmtPct(d.overall_rate, 2) + ")";
            }
          },
          labelLayout: { hideOverlap: true },
          itemStyle: { borderColor: "#FFFFFF", borderWidth: 2, borderRadius: 6 },
          data: ov.funnel.map(function (r, idx) {
            return {
              name: r.label,
              value: [100, 62, 34][idx] || 34,
              raw: r,
              itemStyle: { color: funnelColors[idx % funnelColors.length] }
            };
          })
        }]
      }, true);
    }

    // 2. RFM Donut Chart
    var chRfm = getChart("chartRfm");
    if (chRfm) {
      var segPalette = {
        "浅层浏览访客": COLORS.purplePale,
        "高意向加购待转化": COLORS.emeraldMid,
        "沉睡客户": "#CBD5E1",
        "稳健回购": COLORS.purple,
        "待唤醒": COLORS.coral,
        "高频复购": COLORS.purpleDeep,
        "其他行为待转化": COLORS.cyan
      };
      var rfmData = ov.rfm_segments.map(function (s) {
        return {
          name: s.segment,
          value: s.count,
          share: s.share,
          itemStyle: { color: segPalette[s.segment] || COLORS.slate }
        };
      });
      chRfm.setOption({
        tooltip: tooltipOpt({
          trigger: "item",
          confine: true,
          formatter: function (p) {
            return "<strong>" + escHtml(p.name) + "</strong><br/>"
              + "客户人数：" + fmtInt(p.value) + "<br/>"
              + "占总客群：" + fmtPct(p.data.share, 2);
          }
        }),
        legend: {
          bottom: 0,
          left: "center",
          itemWidth: 9,
          itemHeight: 9,
          icon: "circle",
          itemGap: 10,
          textStyle: { color: COLORS.inkSub, fontSize: 11 }
        },
        title: {
          text: fmtInt(ov.scoring_rows),
          subtext: "待运营总客群",
          left: "center",
          top: "33%",
          textStyle: { fontSize: 19, fontWeight: 700, color: COLORS.ink },
          subtextStyle: { fontSize: 11, color: COLORS.inkMuted }
        },
        series: [{
          name: "RFM 分层",
          type: "pie",
          radius: ["44%", "65%"],
          center: ["50%", "40%"],
          avoidLabelOverlap: true,
          labelLayout: { hideOverlap: true },
          itemStyle: { borderColor: "#FFFFFF", borderWidth: 2.5, borderRadius: 5 },
          label: {
            show: true,
            fontSize: 11,
            lineHeight: 15,
            color: COLORS.inkSub,
            formatter: function (p) {
              return p.data.share >= 0.018 ? p.name + "\n" + fmtPct(p.data.share, 1) : "";
            }
          },
          labelLine: { show: true, length: 12, length2: 14, lineStyle: { color: "#D4CEE5" } },
          data: rfmData
        }]
      }, true);
    }

    // 3. 5 Behavior Unique UV Horizontal Bar
    var chUv = getChart("chartUv");
    if (chUv) {
      var uvs = ov.behavior_uv.slice().reverse();
      var uvColorMap = {
        view: COLORS.cyanSoft,
        add_to_cart: COLORS.coral,
        search: COLORS.purple,
        purchase: COLORS.emeraldMid,
        remove_from_cart: COLORS.rose
      };
      chUv.setOption({
        tooltip: tooltipOpt({
          trigger: "axis",
          axisPointer: { type: "shadow", shadowStyle: { color: "rgba(109,40,217,0.04)" } },
          confine: true,
          formatter: function (params) {
            var item = params[0];
            var raw = uvs[item.dataIndex];
            return "<strong>" + escHtml(raw.label) + "</strong><br/>"
              + "独立 UV：" + fmtInt(raw.unique_users) + " 人<br/>"
              + "占全量用户：" + fmtPct(raw.unique_users / Math.max(ov.users, 1), 2) + "<br/>"
              + "累计事件数：" + fmtInt(raw.event_count) + " 次";
          }
        }),
        grid: { top: 24, bottom: 52, left: 102, right: 92 },
        xAxis: {
          type: "value",
          name: "独立用户数 (UV)",
          nameLocation: "middle",
          nameGap: 30,
          nameTextStyle: { color: COLORS.inkMuted, fontSize: 11.5 },
          axisLabel: { color: COLORS.inkMuted, fontSize: 11.5, formatter: fmtCompact },
          splitLine: { lineStyle: { color: COLORS.gridLine, type: "dashed" } }
        },
        yAxis: {
          type: "category",
          data: uvs.map(function (r) { return r.label; }),
          axisLine: { lineStyle: { color: COLORS.axisLine } },
          axisTick: { show: false },
          axisLabel: { color: COLORS.ink, fontSize: 12.5, fontWeight: 500 }
        },
        series: [{
          name: "独立 UV",
          type: "bar",
          barWidth: 20,
          labelLayout: { hideOverlap: true },
          label: {
            show: true,
            position: "right",
            distance: 8,
            color: COLORS.inkSub,
            fontSize: 11.5,
            fontWeight: 600,
            formatter: function (p) { return fmtInt(p.value); }
          },
          data: uvs.map(function (r) {
            return {
              value: r.unique_users,
              itemStyle: { color: uvColorMap[r.event_type] || COLORS.purple, borderRadius: [0, 6, 6, 0] }
            };
          })
        }]
      }, true);
    }
  }

  /* ==================== VIEW 2: BEHAVIOR ==================== */
  function populateBehaviorDom() {
    var bh = DATA.behavior;
    var act = bh.activity_purchase;
    var ca = bh.cart_association;
    var ret = bh.retention;

    document.getElementById("activitySub").textContent =
      "虚线为按人数加权合并购买率 " + fmtPct(act.merged_rate, 2) + "；另 " + fmtInt(act.excluded_direct_only_users) + " 人仅直接购买未计入分母";

    var pText = (ca.p_value !== null && ca.p_value !== undefined) ? Number(ca.p_value).toExponential(2) : "—";
    document.getElementById("cartAssocGrid").innerHTML = ""
      + "<div class='callout-item'><div class='callout-k'>加购组购买率</div><div class='callout-v' style='color:" + COLORS.emerald + "'>" + fmtPct(ca.add_to_cart_rate, 2) + "</div></div>"
      + "<div class='callout-item'><div class='callout-k'>未加购组购买率</div><div class='callout-v'>" + fmtPct(ca.no_add_to_cart_rate, 2) + "</div></div>"
      + "<div class='callout-item'><div class='callout-k'>转化率差值 (95% CI)</div><div class='callout-v' style='color:" + COLORS.purpleDeep + "'>+" + fmtPct(ca.rate_difference, 2) + "</div></div>"
      + "<div class='callout-item'><div class='callout-k'>χ² 检验 / Cramér's V</div><div class='callout-v'>" + fmtNum(ca.chi2, 1) + " / " + fmtNum(ca.cramers_v, 3) + "</div></div>";

    document.getElementById("activityCaption").textContent =
      "加购关联验证（" + ca.scope + "，N = " + fmtInt(ca.n) + "）：率差 95% CI ["
      + fmtPct(ca.ci95[0], 2) + ", " + fmtPct(ca.ci95[1], 2) + "]，p = " + pText + "（" + ca.interpretation + "，不作因果推断）。";

    document.getElementById("pathsCaption").textContent =
      "口径：" + bh.transitions.rule + "。已排除同秒并发 " + fmtInt(bh.transitions.excluded_same_second_pairs)
      + " 对、超 24 小时跨会话间隔 " + fmtInt(bh.transitions.excluded_over_gap_pairs) + " 对。";

    document.getElementById("retentionSub").textContent =
      "共 " + fmtInt(ret.cohort_count) + " 个完整 D7 观察队列（" + ret.dates[0] + " ~ " + ret.dates[ret.dates.length - 1] + "）";
    document.getElementById("retentionBadge").textContent =
      "用户加权 " + fmtPct(ret.d7_weighted_rate, 2) + " · 日均 " + fmtPct(ret.d7_unweighted_daily_mean, 2);
    document.getElementById("retentionCaption").textContent =
      "虚线参考：用户加权 D7 留存率 " + fmtPct(ret.d7_weighted_rate, 2)
      + "（队列简单日均 " + fmtPct(ret.d7_unweighted_daily_mean, 2) + "）。末尾观察不满 7 天的队列已右删失剔除；" + ret.left_censoring_note;
  }

  function renderTrendChart() {
    var bh = DATA.behavior;
    var ch = getChart("chartTrend");
    if (!ch) return;

    if (state.trendMode === "weekly") {
      var wk = bh.weekly;
      var cartArr = wk.series["加购"] || [];
      var cartMean = Math.round(meanOf(cartArr));
      document.getElementById("trendCardTitle").textContent = wk.complete_week_count + " 个完整自然周高意向行为 UV 趋势";
      document.getElementById("trendCardSub").textContent = "追踪每周触发加购、搜索、购买与移出购物车的独立用户数变化（附 19 周加购均值基线）";
      document.getElementById("trendCaption").textContent =
        "口径：" + wk.rule + "；保留 " + wk.complete_week_count + " 个完整自然周（"
        + wk.weeks[0] + " ~ " + wk.weeks[wk.weeks.length - 1] + "），剔除首尾不完整周："
        + wk.excluded_incomplete_weeks.join("、") + "。点击底部图例可切换显示系列。";

      ch.setOption({
        tooltip: tooltipOpt({ trigger: "axis", confine: true }),
        legend: {
          bottom: 4,
          left: "center",
          icon: "circle",
          itemWidth: 9,
          itemHeight: 9,
          itemGap: 22,
          textStyle: { color: COLORS.inkSub, fontSize: 12 },
          selected: { "加购": true, "搜索": true, "购买": true, "移出购物车": true }
        },
        grid: { top: 44, bottom: 64, left: 66, right: 124 },
        xAxis: {
          type: "category",
          data: wk.weeks,
          boundaryGap: false,
          axisLine: { lineStyle: { color: COLORS.axisLine } },
          axisLabel: {
            color: COLORS.inkMuted,
            fontSize: 11.5,
            formatter: function (v) { return v.slice(5); }
          }
        },
        yAxis: {
          type: "value",
          name: "周活跃用户数 (UV)",
          nameLocation: "end",
          nameGap: 14,
          nameTextStyle: { color: COLORS.inkMuted, fontSize: 11.5, align: "left" },
          axisLabel: { color: COLORS.inkMuted, fontSize: 11.5, formatter: fmtInt },
          splitLine: { lineStyle: { color: COLORS.gridLine, type: "dashed" } }
        },
        series: [
          {
            name: "加购",
            type: "line",
            smooth: 0.22,
            symbol: "circle",
            symbolSize: 7,
            lineStyle: { width: 2.5, color: COLORS.coral },
            itemStyle: { color: COLORS.coral, borderColor: "#FFFFFF", borderWidth: 1.5 },
            areaStyle: {
              color: {
                type: "linear", x: 0, y: 0, x2: 0, y2: 1,
                colorStops: [
                  { offset: 0, color: "rgba(249, 115, 22, 0.14)" },
                  { offset: 1, color: "rgba(249, 115, 22, 0.01)" }
                ]
              }
            },
            markLine: {
              symbol: ["none", "none"],
              silent: true,
              lineStyle: { type: "dashed", color: COLORS.coralSoft, width: 1.5 },
              label: {
                position: "end",
                distance: 8,
                formatter: "加购均值 " + fmtInt(cartMean),
                color: COLORS.coralDeep,
                backgroundColor: "#FFFFFF",
                borderColor: "#FED7AA",
                borderWidth: 1,
                borderRadius: 999,
                padding: [3, 9],
                fontWeight: 600,
                fontSize: 11
              },
              data: [{ yAxis: cartMean }]
            },
            labelLayout: { hideOverlap: true },
            data: cartArr
          },
          {
            name: "搜索",
            type: "line",
            smooth: 0.22,
            symbol: "circle",
            symbolSize: 7,
            lineStyle: { width: 2.5, color: COLORS.purple },
            itemStyle: { color: COLORS.purple, borderColor: "#FFFFFF", borderWidth: 1.5 },
            labelLayout: { hideOverlap: true },
            data: wk.series["搜索"]
          },
          {
            name: "购买",
            type: "line",
            smooth: 0.22,
            symbol: "circle",
            symbolSize: 7,
            lineStyle: { width: 2.5, color: COLORS.emeraldMid },
            itemStyle: { color: COLORS.emeraldMid, borderColor: "#FFFFFF", borderWidth: 1.5 },
            labelLayout: { hideOverlap: true },
            data: wk.series["购买"]
          },
          {
            name: "移出购物车",
            type: "line",
            smooth: 0.22,
            symbol: "circle",
            symbolSize: 5.5,
            lineStyle: { width: 1.8, type: "dashed", color: COLORS.rose },
            itemStyle: { color: COLORS.rose, borderColor: "#FFFFFF", borderWidth: 1.2 },
            labelLayout: { hideOverlap: true },
            data: wk.series["移出购物车"]
          }
        ]
      }, true);
    } else {
      var dy = bh.daily;
      document.getElementById("trendCardTitle").textContent = "全量 5 类事件日趋势（双轴视图）";
      document.getElementById("trendCardSub").textContent = "左轴展示日浏览事件量，右轴展示搜索、加购、移出购物车与购买事件量（共 " + dy.dates.length + " 天）";
      document.getElementById("trendCaption").textContent =
        "注：浏览量级（约 4k–11k/日）远高于高意向行为（约 40–1,000/日），采用双 Y 轴分离量纲避免细粒度转化波动被压缩；支持滚轮缩放与悬停查看当日全量明细。";

      ch.setOption({
        tooltip: tooltipOpt({ trigger: "axis", confine: true }),
        legend: {
          bottom: 4,
          left: "center",
          icon: "circle",
          itemWidth: 9,
          itemHeight: 9,
          itemGap: 18,
          textStyle: { color: COLORS.inkSub, fontSize: 12 }
        },
        dataZoom: [{ type: "inside" }],
        grid: { top: 44, bottom: 64, left: 66, right: 64 },
        xAxis: {
          type: "category",
          data: dy.dates,
          boundaryGap: false,
          axisLine: { lineStyle: { color: COLORS.axisLine } },
          axisLabel: {
            color: COLORS.inkMuted,
            fontSize: 11.5,
            formatter: function (v) { return v.slice(5); }
          }
        },
        yAxis: [
          {
            type: "value",
            name: "浏览事件数",
            nameLocation: "end",
            nameGap: 14,
            nameTextStyle: { color: COLORS.cyanDeep, fontSize: 11.5 },
            axisLabel: { color: COLORS.inkMuted, fontSize: 11.5, formatter: fmtCompact },
            splitLine: { lineStyle: { color: COLORS.gridLine, type: "dashed" } }
          },
          {
            type: "value",
            name: "高意向事件数",
            nameLocation: "end",
            nameGap: 14,
            nameTextStyle: { color: COLORS.purpleDeep, fontSize: 11.5 },
            axisLabel: { color: COLORS.inkMuted, fontSize: 11.5, formatter: fmtCompact },
            splitLine: { show: false }
          }
        ],
        series: [
          {
            name: "浏览（左轴）",
            type: "line",
            yAxisIndex: 0,
            showSymbol: false,
            lineStyle: { width: 1.8, color: COLORS.cyanSoft },
            itemStyle: { color: COLORS.cyanSoft },
            areaStyle: {
              color: {
                type: "linear", x: 0, y: 0, x2: 0, y2: 1,
                colorStops: [
                  { offset: 0, color: "rgba(56, 189, 248, 0.16)" },
                  { offset: 1, color: "rgba(56, 189, 248, 0.01)" }
                ]
              }
            },
            labelLayout: { hideOverlap: true },
            data: dy.view
          },
          {
            name: "搜索（右轴）",
            type: "line",
            yAxisIndex: 1,
            showSymbol: false,
            lineStyle: { width: 2.0, color: COLORS.purple },
            itemStyle: { color: COLORS.purple },
            labelLayout: { hideOverlap: true },
            data: dy.search
          },
          {
            name: "加购（右轴）",
            type: "line",
            yAxisIndex: 1,
            showSymbol: false,
            lineStyle: { width: 2.1, color: COLORS.coral },
            itemStyle: { color: COLORS.coral },
            labelLayout: { hideOverlap: true },
            data: dy.add_to_cart
          },
          {
            name: "移出购物车（右轴）",
            type: "line",
            yAxisIndex: 1,
            showSymbol: false,
            lineStyle: { width: 1.5, type: "dashed", color: COLORS.rose },
            itemStyle: { color: COLORS.rose },
            labelLayout: { hideOverlap: true },
            data: dy.remove_from_cart
          },
          {
            name: "购买（右轴）",
            type: "line",
            yAxisIndex: 1,
            showSymbol: false,
            lineStyle: { width: 2.2, color: COLORS.emeraldMid },
            itemStyle: { color: COLORS.emeraldMid },
            labelLayout: { hideOverlap: true },
            data: dy.purchase
          }
        ]
      }, true);
    }
  }

  function renderPathsChart() {
    var bh = DATA.behavior;
    var ch = getChart("chartPaths");
    if (!ch) return;
    var rows = (state.excludeSamePath ? bh.transitions.cross_top10 : bh.transitions.all_top10).slice().reverse();
    var palette = [
      "#DDD6FE", "#DDD6FE", "#C4B5FD", "#C4B5FD", "#A78BFA",
      "#8B5CF6", "#7C3AED", "#7C3AED", "#6D28D9", "#5B21B6"
    ];

    ch.setOption({
      tooltip: tooltipOpt({
        trigger: "axis",
        axisPointer: { type: "shadow", shadowStyle: { color: "rgba(109,40,217,0.04)" } },
        confine: true,
        formatter: function (params) {
          var p = params[0];
          return "<strong>" + escHtml(p.name) + "</strong><br/>有效相邻流转：" + fmtInt(p.value) + " 次";
        }
      }),
      grid: { top: 24, bottom: 52, left: 152, right: 72 },
      xAxis: {
        type: "value",
        name: "流转次数",
        nameLocation: "middle",
        nameGap: 30,
        nameTextStyle: { color: COLORS.inkMuted, fontSize: 11.5 },
        axisLabel: { color: COLORS.inkMuted, fontSize: 11.5, formatter: fmtCompact },
        splitLine: { lineStyle: { color: COLORS.gridLine, type: "dashed" } }
      },
      yAxis: {
        type: "category",
        data: rows.map(function (r) { return r.path; }),
        axisLine: { lineStyle: { color: COLORS.axisLine } },
        axisTick: { show: false },
        axisLabel: { color: COLORS.ink, fontSize: 11.5 }
      },
      series: [{
        name: "流转次数",
        type: "bar",
        barWidth: 15,
        labelLayout: { hideOverlap: true },
        label: {
          show: true,
          position: "right",
          distance: 6,
          color: COLORS.inkSub,
          fontSize: 11,
          fontWeight: 500,
          formatter: function (p) { return fmtInt(p.value); }
        },
        data: rows.map(function (r, idx) {
          return {
            value: r.occurrences,
            itemStyle: { color: palette[idx % palette.length], borderRadius: [0, 6, 6, 0] }
          };
        })
      }]
    }, true);
  }

  function renderBehaviorCharts() {
    renderTrendChart();
    renderPathsChart();

    var bh = DATA.behavior;
    var act = bh.activity_purchase;
    var chAct = getChart("chartActivity");
    if (chAct) {
      var barColors = [COLORS.purplePale, COLORS.purple, COLORS.emeraldMid];
      chAct.setOption({
        tooltip: tooltipOpt({
          trigger: "axis",
          axisPointer: { type: "shadow", shadowStyle: { color: "rgba(109,40,217,0.04)" } },
          confine: true,
          formatter: function (params) {
            var p = params[0];
            var raw = act.tiers[p.dataIndex];
            return "<strong>" + escHtml(raw.label) + "</strong><br/>"
              + "购买率：" + fmtPct(raw.purchase_rate, 2) + "<br/>"
              + "购买人数：" + fmtInt(raw.buyers) + " / " + fmtInt(raw.users) + " 人";
          }
        }),
        grid: { top: 44, bottom: 48, left: 60, right: 32 },
        xAxis: {
          type: "category",
          data: act.tiers.map(function (t) { return t.label; }),
          axisLine: { lineStyle: { color: COLORS.axisLine } },
          axisTick: { show: false },
          axisLabel: { color: COLORS.ink, fontSize: 12.5, fontWeight: 500 }
        },
        yAxis: {
          type: "value",
          name: "购买率",
          nameLocation: "end",
          nameGap: 14,
          max: 0.13,
          nameTextStyle: { color: COLORS.inkMuted, fontSize: 11.5 },
          axisLabel: { color: COLORS.inkMuted, fontSize: 11.5, formatter: function (v) { return fmtPct(v, 0); } },
          splitLine: { lineStyle: { color: COLORS.gridLine, type: "dashed" } }
        },
        series: [{
          name: "购买率",
          type: "bar",
          barWidth: 48,
          labelLayout: { hideOverlap: true },
          label: {
            show: true,
            position: "top",
            distance: 7,
            color: COLORS.ink,
            fontWeight: 700,
            fontSize: 12,
            formatter: function (p) { return fmtPct(p.value, 2); }
          },
          markLine: {
            symbol: ["none", "none"],
            silent: true,
            lineStyle: { type: "dashed", color: COLORS.coral, width: 1.7 },
            label: {
              position: "insideStartTop",
              distance: [4, 6],
              formatter: "合并基线 " + fmtPct(act.merged_rate, 2),
              color: COLORS.coralDeep,
              backgroundColor: "#FFFFFF",
              borderColor: "#FED7AA",
              borderWidth: 1,
              borderRadius: 999,
              padding: [3, 9],
              fontWeight: 600,
              fontSize: 11
            },
            data: [{ yAxis: act.merged_rate }]
          },
          data: act.tiers.map(function (t, idx) {
            return {
              value: t.purchase_rate,
              itemStyle: { color: barColors[idx % barColors.length], borderRadius: [8, 8, 0, 0] }
            };
          })
        }]
      }, true);
    }

    var ret = bh.retention;
    var chRet = getChart("chartRetention");
    if (chRet) {
      chRet.setOption({
        tooltip: tooltipOpt({
          trigger: "axis",
          confine: true,
          formatter: function (params) {
            var p = params[0];
            var idx = p.dataIndex;
            return "<strong>队列日期：" + escHtml(ret.dates[idx]) + "</strong><br/>"
              + "D7 留存率：" + fmtPct(ret.rates[idx], 2) + "<br/>"
              + "D7 留存人数：" + fmtInt(ret.retained_users_7d[idx]) + " / " + fmtInt(ret.cohort_users[idx]) + " 人";
          }
        }),
        legend: {
          bottom: 4,
          left: "center",
          icon: "circle",
          itemWidth: 9,
          itemHeight: 9,
          textStyle: { color: COLORS.inkSub, fontSize: 12 }
        },
        dataZoom: [{ type: "inside" }],
        grid: { top: 44, bottom: 60, left: 66, right: 128 },
        xAxis: {
          type: "category",
          data: ret.dates,
          boundaryGap: false,
          axisLine: { lineStyle: { color: COLORS.axisLine } },
          axisLabel: {
            color: COLORS.inkMuted,
            fontSize: 11.5,
            formatter: function (v) { return v.slice(5); }
          }
        },
        yAxis: {
          type: "value",
          name: "D7 活跃留存率",
          nameLocation: "end",
          nameGap: 14,
          min: 0,
          nameTextStyle: { color: COLORS.inkMuted, fontSize: 11.5 },
          axisLabel: { color: COLORS.inkMuted, fontSize: 11.5, formatter: function (v) { return fmtPct(v, 1); } },
          splitLine: { lineStyle: { color: COLORS.gridLine, type: "dashed" } }
        },
        series: [{
          name: "日队列 D7 留存率",
          type: "line",
          showSymbol: false,
          smooth: 0.18,
          lineStyle: { width: 2.2, color: COLORS.emeraldMid },
          itemStyle: { color: COLORS.emeraldMid },
          areaStyle: {
            color: {
              type: "linear", x: 0, y: 0, x2: 0, y2: 1,
              colorStops: [
                { offset: 0, color: "rgba(16, 185, 129, 0.18)" },
                { offset: 1, color: "rgba(16, 185, 129, 0.01)" }
              ]
            }
          },
          labelLayout: { hideOverlap: true },
          markLine: {
            symbol: ["none", "none"],
            silent: true,
            lineStyle: { type: "dashed", color: COLORS.purple, width: 1.6 },
            label: {
              position: "end",
              distance: 8,
              formatter: "加权均值 " + fmtPct(ret.d7_weighted_rate, 2),
              color: COLORS.purpleDeep,
              backgroundColor: "#FFFFFF",
              borderColor: "#DDD6FE",
              borderWidth: 1,
              borderRadius: 999,
              padding: [3, 9],
              fontWeight: 600,
              fontSize: 11
            },
            data: [{ yAxis: ret.d7_weighted_rate }]
          },
          data: ret.rates
        }]
      }, true);
    }
  }

  /* ==================== VIEW 3: MODELING ==================== */
  function populateModelingDom() {
    var md = DATA.modeling;
    var sp = md.split;
    var es = md.early_stopping;
    var st = md.statistics;
    var totalSplit = Math.max(sp.train_rows + sp.valid_rows + sp.test_rows, 1);

    document.getElementById("modelingHeroPill").textContent = "主选：" + md.selected_model_label;

    var splitCards = [
      { label: "训练期快照", val: fmtInt(sp.train_rows), note: "截至 " + sp.train_end + " · " + md.feature_count + " 维特征", cls: "accent-purple", pct: (sp.train_rows / totalSplit) * 100 },
      { label: "验证期快照", val: fmtInt(sp.valid_rows), note: "起始 " + sp.valid_start + " · 与训练集隔离 7 天", cls: "accent-cyan", pct: (sp.valid_rows / totalSplit) * 100 },
      { label: "最终测试期快照", val: fmtInt(sp.test_rows), note: "起始 " + sp.test_start + " · 含 3 个 7 天测试窗", cls: "accent-emerald", pct: (sp.test_rows / totalSplit) * 100 }
    ];
    document.getElementById("splitKpis").innerHTML = splitCards.map(function (c) {
      return "<div class='kpi-card " + c.cls + "'>"
        + "<div class='kpi-label'><span class='kpi-dot'></span><span>" + escHtml(c.label) + "</span></div>"
        + "<div class='kpi-value'>" + escHtml(c.val) + "</div>"
        + "<div class='kpi-note'>" + escHtml(c.note) + "</div>"
        + "<div class='kpi-progress'><span style='width:" + Math.max(8, c.pct).toFixed(1) + "%'></span></div>"
        + "</div>";
    }).join("");

    document.getElementById("modelTableSub").textContent =
      "测试集 N = " + fmtInt(sp.test_rows) + " 条快照 · 基准未来 7 日购买率 " + fmtPct(DATA.overview.baseline_positive_rate, 3);
    document.getElementById("modelCompSub").textContent = md.selection_note + "当前主选：" + md.selected_model_label;
    document.getElementById("selectedModelBadge").textContent = "主选：" + md.selected_model_label;

    var head = "<thead><tr>"
      + "<th>模型</th><th class='num'>验证 PR-AUC</th><th class='num'>验证 ROC-AUC</th>"
      + "<th class='num'>测试 PR-AUC</th><th class='num'>测试 ROC-AUC</th>"
      + "<th class='num'>Prec@10%</th><th class='num'>Rec@10%</th>"
      + "<th class='num'>Lift@10%</th><th class='num'>Brier</th><th class='num'>LogLoss</th>"
      + "</tr></thead>";
    var body = "<tbody>" + md.comparison.map(function (m) {
      var tag = m.is_selected
        ? "<span class='badge badge-purple' style='margin-left:6px;'>主选</span>"
        : "<span class='badge badge-slate' style='margin-left:6px;'>备选</span>";
      return "<tr class='" + (m.is_selected ? "row-selected" : "") + "'>"
        + "<td><strong>" + escHtml(m.label) + "</strong>" + tag + "</td>"
        + "<td class='num'>" + fmtNum(m.val_pr_auc, 4) + "</td>"
        + "<td class='num'>" + fmtNum(m.val_roc_auc, 4) + "</td>"
        + "<td class='num' style='color:" + (m.is_selected ? COLORS.purpleDeep : COLORS.ink) + ";font-weight:700;'>" + fmtNum(m.test_pr_auc, 4) + "</td>"
        + "<td class='num'>" + fmtNum(m.test_roc_auc, 4) + "</td>"
        + "<td class='num'>" + fmtPct(m.test_precision_at_10, 2) + "</td>"
        + "<td class='num'><strong>" + fmtPct(m.test_recall_at_10, 2) + "</strong></td>"
        + "<td class='num' style='color:" + COLORS.emerald + ";font-weight:700;'>" + fmtNum(m.test_lift_at_10, 2) + "×</td>"
        + "<td class='num'>" + fmtNum(m.test_brier, 4) + "</td>"
        + "<td class='num'>" + fmtNum(m.test_log_loss, 4) + "</td>"
        + "</tr>";
    }).join("") + "</tbody>";
    document.getElementById("tableModelCompare").innerHTML = head + body;

    if (es.used) {
      document.getElementById("earlyStopCaption").textContent =
        "LightGBM 早停隔离：训练拟合 " + fmtInt(es.fit_rows) + " 条 / 早停验证子集 " + fmtInt(es.early_stop_rows)
        + " 条，最佳迭代轮次 " + fmtInt(es.best_iteration) + "，主验证集"
        + (es.valid_used_for_early_stopping ? "参与" : "未参与") + "早停。逻辑回归在验证集与测试集 PR-AUC 上更优，LightGBM 在 ROC-AUC 与 Top-10% 召回率略高。";
    }

    document.getElementById("logitSub").textContent =
      st.scope + " N = " + fmtInt(st.n) + "（按用户聚类 " + fmtInt(st.n_clusters) + " 簇，正例率 " + fmtPct(st.positive_rate, 3) + "）";

    var allFilterBtn = document.querySelector("#logitFilterGroup .seg-btn[data-filter='all']");
    if (allFilterBtn) allFilterBtn.textContent = "全部 (" + st.rows.length + ")";

    var dropNotes = [];
    if (st.dropped_collinear.length) dropNotes.push("已剔除完全共线项：" + st.dropped_collinear.join("、"));
    if (st.dropped_redundant.length) dropNotes.push("已剔除冗余项：" + st.dropped_redundant.join("、"));
    dropNotes.push(st.vif_note);
    dropNotes.push("口径限定：" + st.limitation + "（缺失值仅在训练快照范围内中位数插补）。");
    document.getElementById("logitCaption").textContent = dropNotes.join("；");

    renderLogitTable();
  }

  function renderLogitTable() {
    var rows = DATA.modeling.statistics.rows.slice();
    var q = state.logitSearch.trim().toLowerCase();
    if (q) {
      rows = rows.filter(function (r) {
        return r.label.toLowerCase().indexOf(q) !== -1 || r.feature.toLowerCase().indexOf(q) !== -1;
      });
    }
    if (state.logitFilter === "sig") {
      rows = rows.filter(function (r) { return r.significance !== "不显著"; });
    } else if (state.logitFilter === "vif5") {
      rows = rows.filter(function (r) { return r.vif !== null && r.vif > 5; });
    }

    var sortKey = state.logitSortKey;
    var asc = state.logitSortAsc;
    rows.sort(function (a, b) {
      var av = a[sortKey];
      var bv = b[sortKey];
      if (typeof av === "string") return asc ? av.localeCompare(bv) : bv.localeCompare(av);
      var an = av === null || av === undefined ? -Infinity : Number(av);
      var bn = bv === null || bv === undefined ? -Infinity : Number(bv);
      return asc ? an - bn : bn - an;
    });

    function sortMark(key) {
      if (state.logitSortKey !== key) return "";
      return state.logitSortAsc ? " ▲" : " ▼";
    }

    var head = "<thead><tr>"
      + "<th class='sortable' data-sort='label'>特征名称" + sortMark("label") + "</th>"
      + "<th class='num sortable' data-sort='odds_ratio'>OR" + sortMark("odds_ratio") + "</th>"
      + "<th class='num'>95% CI</th>"
      + "<th class='num sortable' data-sort='vif'>VIF" + sortMark("vif") + "</th>"
      + "<th>方向</th>"
      + "</tr></thead>";

    var body = "<tbody>" + (rows.length ? rows.map(function (r) {
      var vifBadge = r.vif === null ? "—"
        : (r.vif >= 10 ? "<span class='badge badge-rose'>" + fmtNum(r.vif, 2) + "</span>"
          : (r.vif > 5 ? "<span class='badge badge-coral'>" + fmtNum(r.vif, 2) + "</span>"
            : fmtNum(r.vif, 2)));
      var sigBadge = r.significance === "正向显著"
        ? "<span class='badge badge-emerald'>正向显著</span>"
        : (r.significance === "负向显著"
          ? "<span class='badge badge-rose'>负向显著</span>"
          : "<span class='badge badge-slate'>不显著</span>");
      return "<tr>"
        + "<td>" + escHtml(r.label) + "</td>"
        + "<td class='num'><strong>" + fmtNum(r.odds_ratio, 3) + "</strong></td>"
        + "<td class='num'>[" + fmtNum(r.ci_low, 3) + ", " + fmtNum(r.ci_high, 3) + "]</td>"
        + "<td class='num'>" + vifBadge + "</td>"
        + "<td>" + sigBadge + "</td>"
        + "</tr>";
    }).join("") : "<tr><td colspan='5' style='text-align:center;color:#71717A;padding:18px;'>无匹配特征</td></tr>") + "</tbody>";

    var tbl = document.getElementById("tableLogit");
    tbl.innerHTML = head + body;
    tbl.querySelectorAll("th.sortable").forEach(function (th) {
      th.addEventListener("click", function () {
        var key = th.getAttribute("data-sort");
        if (state.logitSortKey === key) {
          state.logitSortAsc = !state.logitSortAsc;
        } else {
          state.logitSortKey = key;
          state.logitSortAsc = false;
        }
        renderLogitTable();
      });
    });
  }

  function renderModelCompareChart() {
    var md = DATA.modeling;
    var ch = getChart("chartModelCompare");
    if (!ch) return;
    var logi = md.comparison.find(function (m) { return m.key === "logistic"; }) || {};
    var tree = md.comparison.find(function (m) { return m.key === "tree"; }) || {};

    var categories, logiVals, treeVals, yFmt, isPct;
    if (state.modelMetricGroup === "sparse") {
      categories = ["验证 PR-AUC", "测试 PR-AUC", "测试 Prec@10%"];
      logiVals = [logi.val_pr_auc, logi.test_pr_auc, logi.test_precision_at_10];
      treeVals = [tree.val_pr_auc, tree.test_pr_auc, tree.test_precision_at_10];
      isPct = false;
      yFmt = function (v) { return fmtNum(v, 3); };
    } else {
      categories = ["验证 ROC-AUC", "测试 ROC-AUC", "测试 Rec@10%"];
      logiVals = [logi.val_roc_auc, logi.test_roc_auc, logi.test_recall_at_10];
      treeVals = [tree.val_roc_auc, tree.test_roc_auc, tree.test_recall_at_10];
      isPct = true;
      yFmt = function (v) { return fmtPct(v, 0); };
    }

    ch.setOption({
      tooltip: tooltipOpt({
        trigger: "axis",
        axisPointer: { type: "shadow", shadowStyle: { color: "rgba(109,40,217,0.04)" } },
        confine: true,
        formatter: function (params) {
          var lines = ["<strong>" + escHtml(params[0].name) + "</strong>"];
          params.forEach(function (p) {
            var valStr = p.name.indexOf("%") !== -1 ? fmtPct(p.value, 2) : fmtNum(p.value, 4);
            lines.push(p.marker + escHtml(p.seriesName) + "：" + valStr);
          });
          return lines.join("<br/>");
        }
      }),
      legend: {
        bottom: 4,
        left: "center",
        icon: "roundRect",
        itemWidth: 11,
        itemHeight: 11,
        itemGap: 24,
        textStyle: { color: COLORS.inkSub, fontSize: 12 }
      },
      grid: { top: 44, bottom: 60, left: 60, right: 32 },
      xAxis: {
        type: "category",
        data: categories,
        axisLine: { lineStyle: { color: COLORS.axisLine } },
        axisTick: { show: false },
        axisLabel: { color: COLORS.ink, fontSize: 12, fontWeight: 500, interval: 0 }
      },
      yAxis: {
        type: "value",
        name: "指标值",
        nameLocation: "end",
        nameGap: 14,
        min: isPct ? 0.5 : 0,
        max: isPct ? 1.0 : 0.1,
        nameTextStyle: { color: COLORS.inkMuted, fontSize: 11.5 },
        axisLabel: { color: COLORS.inkMuted, fontSize: 11.5, formatter: yFmt },
        splitLine: { lineStyle: { color: COLORS.gridLine, type: "dashed" } }
      },
      series: [
        {
          name: "逻辑回归（主选）",
          type: "bar",
          barWidth: 32,
          barGap: "24%",
          itemStyle: { color: COLORS.purple, borderRadius: [7, 7, 0, 0] },
          labelLayout: { hideOverlap: true },
          label: {
            show: true,
            position: "top",
            distance: 6,
            color: COLORS.purpleDeep,
            fontSize: 11,
            fontWeight: 600,
            formatter: function (p) {
              return p.name.indexOf("%") !== -1 ? fmtPct(p.value, 2) : fmtNum(p.value, 4);
            }
          },
          data: logiVals
        },
        {
          name: "LightGBM（备选）",
          type: "bar",
          barWidth: 32,
          itemStyle: { color: COLORS.emeraldMid, borderRadius: [7, 7, 0, 0] },
          labelLayout: { hideOverlap: true },
          label: {
            show: true,
            position: "top",
            distance: 6,
            color: COLORS.emerald,
            fontSize: 11,
            fontWeight: 600,
            formatter: function (p) {
              return p.name.indexOf("%") !== -1 ? fmtPct(p.value, 2) : fmtNum(p.value, 4);
            }
          },
          data: treeVals
        }
      ]
    }, true);
  }

  function renderStabilityChart() {
    var md = DATA.modeling;
    var ch = getChart("chartStability");
    if (!ch) return;
    var metric = state.stabilityMetric;
    var metricLabel = metric === "pr_auc" ? "PR-AUC" : "ROC-AUC";
    var logiSegs = md.stability.logistic || [];
    var treeSegs = md.stability.tree || [];
    var windows = logiSegs.map(function (s) { return s.window; });
    var allVals = logiSegs.concat(treeSegs).map(function (s) { return Number(s[metric]); }).filter(function (v) { return isFinite(v); });
    var minV = allVals.length ? Math.min.apply(null, allVals) : 0;
    var maxV = allVals.length ? Math.max.apply(null, allVals) : 1;
    var span = Math.max(maxV - minV, 0.005);
    var yMin = Math.max(0, Math.floor((minV - span * 0.28) * 1000) / 1000);
    var yMax = Math.ceil((maxV + span * 0.24) * 1000) / 1000;

    ch.setOption({
      tooltip: tooltipOpt({
        trigger: "axis",
        confine: true,
        formatter: function (params) {
          var idx = params[0].dataIndex;
          var seg = logiSegs[idx] || {};
          var lines = [
            "<strong>测试窗：" + escHtml(params[0].axisValue) + "</strong>",
            "快照数：" + fmtInt(seg.n) + " · 正例率：" + fmtPct(seg.positive_rate, 3)
          ];
          params.forEach(function (p) {
            lines.push(p.marker + escHtml(p.seriesName) + " " + metricLabel + "：" + fmtNum(p.value, 4));
          });
          return lines.join("<br/>");
        }
      }),
      legend: {
        bottom: 4,
        left: "center",
        icon: "circle",
        itemWidth: 9,
        itemHeight: 9,
        itemGap: 26,
        textStyle: { color: COLORS.inkSub, fontSize: 12 }
      },
      grid: { top: 42, bottom: 56, left: 68, right: 56 },
      xAxis: {
        type: "category",
        data: windows,
        axisLine: { lineStyle: { color: COLORS.axisLine } },
        axisLabel: { color: COLORS.ink, fontSize: 12, fontWeight: 500, margin: 12 }
      },
      yAxis: {
        type: "value",
        name: metricLabel,
        nameLocation: "end",
        nameGap: 14,
        min: yMin,
        max: yMax,
        nameTextStyle: { color: COLORS.inkMuted, fontSize: 11.5 },
        axisLabel: { color: COLORS.inkMuted, fontSize: 11.5, formatter: function (v) { return fmtNum(v, 3); } },
        splitLine: { lineStyle: { color: COLORS.gridLine, type: "dashed" } }
      },
      series: [
        {
          name: "逻辑回归（主选）",
          type: "line",
          symbol: "circle",
          symbolSize: 9,
          lineStyle: { width: 2.6, color: COLORS.purple },
          itemStyle: { color: COLORS.purple, borderColor: "#FFFFFF", borderWidth: 2 },
          labelLayout: { hideOverlap: true },
          label: {
            show: true,
            fontSize: 11.5,
            fontWeight: 600,
            color: COLORS.purpleDeep,
            formatter: function (p) { return fmtNum(p.value, 4); }
          },
          data: logiSegs.map(function (s, i) {
            var tv = treeSegs[i] ? treeSegs[i][metric] : s[metric];
            var isTop = s[metric] >= tv;
            return {
              value: s[metric],
              label: {
                position: isTop ? "top" : "bottom",
                distance: 8,
                backgroundColor: "rgba(255,255,255,0.92)",
                padding: [1, 4],
                borderRadius: 4
              }
            };
          })
        },
        {
          name: "LightGBM（备选）",
          type: "line",
          symbol: "circle",
          symbolSize: 8.5,
          lineStyle: { width: 2.3, type: "dashed", color: COLORS.coral },
          itemStyle: { color: COLORS.coral, borderColor: "#FFFFFF", borderWidth: 2 },
          labelLayout: { hideOverlap: true },
          label: {
            show: true,
            fontSize: 11,
            fontWeight: 500,
            color: COLORS.coralDeep,
            formatter: function (p) { return fmtNum(p.value, 4); }
          },
          data: treeSegs.map(function (s, i) {
            var lv = logiSegs[i] ? logiSegs[i][metric] : s[metric];
            var isTop = s[metric] > lv;
            return {
              value: s[metric],
              label: {
                position: isTop ? "top" : "bottom",
                distance: 8,
                backgroundColor: "rgba(255,255,255,0.92)",
                padding: [1, 4],
                borderRadius: 4
              }
            };
          })
        }
      ]
    }, true);
  }

  function renderImportanceChart() {
    var md = DATA.modeling;
    var ch = getChart("chartImportance");
    if (!ch) return;
    var exp = state.impMode === "primary" ? md.importance_primary : md.importance_lgbm;
    document.getElementById("impCardTitle").textContent =
      (state.impMode === "primary" ? "逻辑回归" : "LightGBM") + "特征重要性 Top-12";
    document.getElementById("impCardSub").textContent = "口径：" + exp.method;

    var items = exp.items.slice().reverse();
    ch.setOption({
      tooltip: tooltipOpt({
        trigger: "axis",
        axisPointer: { type: "shadow", shadowStyle: { color: "rgba(109,40,217,0.04)" } },
        confine: true,
        formatter: function (params) {
          var p = params[0];
          return "<strong>" + escHtml(p.name) + "</strong><br/>重要性占比：" + fmtPct(p.value, 2);
        }
      }),
      grid: { top: 22, bottom: 52, left: 170, right: 60 },
      xAxis: {
        type: "value",
        name: "重要性占比",
        nameLocation: "middle",
        nameGap: 30,
        nameTextStyle: { color: COLORS.inkMuted, fontSize: 11.5 },
        axisLabel: { color: COLORS.inkMuted, fontSize: 11.5, formatter: function (v) { return fmtPct(v, 0); } },
        splitLine: { lineStyle: { color: COLORS.gridLine, type: "dashed" } }
      },
      yAxis: {
        type: "category",
        data: items.map(function (r) { return r.label; }),
        axisLine: { lineStyle: { color: COLORS.axisLine } },
        axisTick: { show: false },
        axisLabel: { color: COLORS.ink, fontSize: 11.5 }
      },
      series: [{
        name: "重要性占比",
        type: "bar",
        barWidth: 15,
        labelLayout: { hideOverlap: true },
        label: {
          show: true,
          position: "right",
          distance: 6,
          color: COLORS.inkSub,
          fontSize: 11,
          fontWeight: 500,
          formatter: function (p) { return fmtPct(p.value, 1); }
        },
        data: items.map(function (r, idx) {
          var ratio = (idx + 1) / Math.max(items.length, 1);
          var barCol = state.impMode === "primary"
            ? (ratio > 0.7 ? COLORS.purpleDeep : (ratio > 0.35 ? COLORS.purpleSoft : COLORS.purplePale))
            : (ratio > 0.7 ? COLORS.emerald : (ratio > 0.35 ? COLORS.emeraldMid : COLORS.emeraldPale));
          return { value: r.importance, itemStyle: { color: barCol, borderRadius: [0, 6, 6, 0] } };
        })
      }]
    }, true);
  }

  function renderModelingCharts() {
    renderModelCompareChart();
    renderStabilityChart();
    renderImportanceChart();

    var md = DATA.modeling;
    var chCal = getChart("chartCalibration");
    if (chCal) {
      var logiPts = (md.calibration.logistic || []).map(function (p) { return [p.pred, p.actual]; });
      var treePts = (md.calibration.tree || []).map(function (p) { return [p.pred, p.actual]; });
      var maxVal = 0.032;
      logiPts.concat(treePts).forEach(function (pt) {
        maxVal = Math.max(maxVal, pt[0], pt[1]);
      });
      var axisMax = Math.ceil(maxVal * 1000) / 1000 + 0.002;

      chCal.setOption({
        tooltip: tooltipOpt({
          trigger: "item",
          confine: true,
          formatter: function (p) {
            if (p.seriesName === "理想校准线") return "理想校准：预测概率 = 实际购买率";
            return "<strong>" + escHtml(p.seriesName) + "</strong><br/>"
              + "分箱平均预测概率：" + fmtPct(p.value[0], 3) + "<br/>"
              + "分箱实际购买率：" + fmtPct(p.value[1], 3);
          }
        }),
        legend: {
          bottom: 4,
          left: "center",
          icon: "circle",
          itemWidth: 9,
          itemHeight: 9,
          itemGap: 18,
          textStyle: { color: COLORS.inkSub, fontSize: 12 }
        },
        grid: { top: 44, bottom: 72, left: 60, right: 32 },
        xAxis: {
          type: "value",
          name: "平均预测概率",
          nameLocation: "middle",
          nameGap: 26,
          min: 0,
          max: axisMax,
          nameTextStyle: { color: COLORS.inkMuted, fontSize: 11.5 },
          axisLabel: { color: COLORS.inkMuted, fontSize: 11.5, formatter: function (v) { return fmtPct(v, 1); } },
          splitLine: { lineStyle: { color: COLORS.gridLine, type: "dashed" } }
        },
        yAxis: {
          type: "value",
          name: "实际购买率",
          nameLocation: "end",
          nameGap: 14,
          min: 0,
          max: axisMax,
          nameTextStyle: { color: COLORS.inkMuted, fontSize: 11.5 },
          axisLabel: { color: COLORS.inkMuted, fontSize: 11.5, formatter: function (v) { return fmtPct(v, 1); } },
          splitLine: { lineStyle: { color: COLORS.gridLine, type: "dashed" } }
        },
        series: [
          {
            name: "理想校准线",
            type: "line",
            symbol: "none",
            lineStyle: { type: "dashed", color: "#A1A1AA", width: 1.5 },
            labelLayout: { hideOverlap: true },
            data: [[0, 0], [axisMax, axisMax]]
          },
          {
            name: "逻辑回归（主选）",
            type: "line",
            symbol: "circle",
            symbolSize: 7.5,
            lineStyle: { width: 2.5, color: COLORS.purple },
            itemStyle: { color: COLORS.purple, borderColor: "#FFFFFF", borderWidth: 1.5 },
            labelLayout: { hideOverlap: true },
            data: logiPts
          },
          {
            name: "LightGBM（备选）",
            type: "line",
            symbol: "circle",
            symbolSize: 7,
            lineStyle: { width: 2.2, type: "dotted", color: COLORS.coral },
            itemStyle: { color: COLORS.coral, borderColor: "#FFFFFF", borderWidth: 1.5 },
            labelLayout: { hideOverlap: true },
            data: treePts
          }
        ]
      }, true);
    }
  }

  /* ==================== VIEW 4: OPERATIONS ==================== */
  function populateOperationsDom() {
    var ops = DATA.operations;
    var ab = ops.ab_plan;
    var dq = ops.data_quality;

    var pMap = {};
    ops.priority_summary.forEach(function (p) { pMap[p.priority] = p; });
    var top10Band = ops.propensity_bands[0] || { count: 0, share: 0 };

    var opsCards = [
      { label: "优先触达客户", val: fmtInt(pMap["优先触达"].count) + " 人", note: "占 " + fmtPct(pMap["优先触达"].share, 1) + " · 均值倾向 " + fmtPct(pMap["优先触达"].mean_prob, 2), cls: "accent-rose", vcls: "rose", pct: pMap["优先触达"].share * 100 },
      { label: "持续观察客户", val: fmtInt(pMap["持续观察"].count) + " 人", note: "占 " + fmtPct(pMap["持续观察"].share, 1) + " · 均值倾向 " + fmtPct(pMap["持续观察"].mean_prob, 2), cls: "accent-coral", vcls: "coral", pct: pMap["持续观察"].share * 100 },
      { label: "低频培育客户", val: fmtInt(pMap["低频培育"].count) + " 人", note: "占 " + fmtPct(pMap["低频培育"].share, 1) + " · 均值倾向 " + fmtPct(pMap["低频培育"].mean_prob, 2), cls: "accent-cyan", vcls: "cyan", pct: pMap["低频培育"].share * 100 },
      { label: "前 10% 倾向分位带", val: fmtInt(top10Band.count) + " 人", note: "总待运营客群 " + fmtInt(ops.total_customers) + " 人", cls: "accent-emerald", vcls: "emerald", pct: top10Band.share * 100 * 3 }
    ];
    document.getElementById("opsKpis").innerHTML = opsCards.map(function (c) {
      return "<div class='kpi-card " + c.cls + "'>"
        + "<div class='kpi-label'><span class='kpi-dot'></span><span>" + escHtml(c.label) + "</span></div>"
        + "<div class='kpi-value " + c.vcls + "'>" + escHtml(c.val) + "</div>"
        + "<div class='kpi-note'>" + escHtml(c.note) + "</div>"
        + "<div class='kpi-progress'><span style='width:" + Math.min(100, Math.max(8, c.pct)).toFixed(1) + "%'></span></div>"
        + "</div>";
    }).join("");

    document.getElementById("crosstabSub").textContent =
      "全量 " + fmtInt(ops.total_customers) + " 位待运营客户在 7 类 RFM 分层与 3 级触达优先级上的交叉分布";

    var ctHead = "<thead><tr>"
      + "<th>RFM 分层</th><th class='num'>总人数</th><th class='num'>优先触达</th>"
      + "<th class='num'>均值倾向</th><th>主推运营动作</th>"
      + "</tr></thead>";
    var ctBody = "<tbody>" + ops.crosstab.map(function (r) {
      return "<tr>"
        + "<td style='white-space:nowrap;'><strong>" + escHtml(r.segment) + "</strong></td>"
        + "<td class='num'>" + fmtInt(r.total) + "</td>"
        + "<td class='num' style='color:" + (r["优先触达"] > 0 ? COLORS.rose : COLORS.inkMuted) + ";font-weight:600;'>" + fmtInt(r["优先触达"]) + "</td>"
        + "<td class='num'>" + fmtPct(r.mean_prob, 2) + "</td>"
        + "<td style='white-space:nowrap;'>" + escHtml(r.primary_action) + "</td>"
        + "</tr>";
    }).join("") + "</tbody>";
    document.getElementById("tableCrosstab").innerHTML = ctHead + ctBody;

    // A/B Plan Card
    document.getElementById("abSub").textContent =
      "基于 " + ab.baseline_source + " 估算，双侧 α = " + ab.alpha + "，统计功效 " + fmtPct(ab.power, 0);

    var abCards = [
      { label: "每组估算样本量", val: fmtInt(ab.per_arm_sample_size) + " 人", note: "1:1 随机入组，单一客户不重复", cls: "accent-purple", vcls: "purple" },
      { label: "总需样本量", val: fmtInt(ab.total_sample_size) + " 人", note: "观察窗口：入组后 " + ab.prediction_days + " 天", cls: "accent-ink", vcls: "" },
      { label: "历史基准购买率", val: fmtPct(ab.baseline_rate, 3), note: "处理组假设 " + fmtPct(ab.treatment_rate_assumption, 3), cls: "accent-emerald", vcls: "emerald" },
      { label: "组级相对 MDE", val: fmtPct(ab.minimum_detectable_relative_lift, 0), note: "绝对提升 +" + fmtPct(ab.minimum_detectable_absolute_lift, 3), cls: "accent-coral", vcls: "coral" }
    ];
    document.getElementById("abKpis").innerHTML = abCards.map(function (c) {
      return "<div class='kpi-card " + c.cls + "'>"
        + "<div class='kpi-label'><span class='kpi-dot'></span><span>" + escHtml(c.label) + "</span></div>"
        + "<div class='kpi-value " + c.vcls + "'>" + escHtml(c.val) + "</div>"
        + "<div class='kpi-note'>" + escHtml(c.note) + "</div>"
        + "</div>";
    }).join("");

    var guardHtml = (ab.guardrail_metrics || []).map(function (g) {
      return "<span class='badge badge-slate'>" + escHtml(g) + "</span>";
    }).join("");
    document.getElementById("abSpecs").innerHTML = ""
      + "<div class='ab-spec'><strong>实验组策略（Treatment）</strong>" + escHtml(ab.treatment) + "</div>"
      + "<div class='ab-spec'><strong>对照组策略（Control）</strong>" + escHtml(ab.control) + "</div>"
      + "<div class='ab-spec'><strong>主指标与随机单位</strong>" + escHtml(ab.primary_metric) + "；" + escHtml(ab.randomization_unit) + "</div>"
      + "<div class='ab-spec'><strong>停表规则与护栏指标</strong>" + escHtml(ab.stop_rule) + "<div class='guardrail-list'>" + guardHtml + "</div></div>";
    document.getElementById("abWarn").innerHTML = "<strong>口径与上线前复核提示：</strong>" + escHtml(ab.sample_size_limitation);

    // Data Quality Audit
    document.getElementById("dqSub").textContent =
      "来源：" + dq.source + " · " + dq.sampling_method + "（模数 " + dq.sampling_modulus + "，原始总行 " + fmtInt(dq.input_rows) + "）";

    var dqCards = [
      { label: "原始全量日志", val: fmtInt(dq.input_rows), note: "固定哈希模数 " + dq.sampling_modulus + " 保留完整用户轨迹", cls: "accent-ink", vcls: "" },
      { label: "抽样清洗前后行数", val: fmtInt(dq.before_rows) + " → " + fmtInt(dq.after_rows), note: "观测期 " + dq.start + " ~ " + dq.end, cls: "accent-purple", vcls: "purple" },
      { label: "完全重复行剔除", val: fmtInt(dq.duplicate_rows_removed), note: "清洗前重复占比 " + fmtPct(dq.duplicate_rate_before, 2) + "，清洗后为 0", cls: "accent-coral", vcls: "coral" },
      { label: "覆盖用户 / 商品", val: fmtInt(dq.users) + " / " + fmtInt(dq.items), note: "未知事件 " + dq.unknown_event_rows + " · 时间异常 " + (dq.missing_timestamp_rows + dq.timestamp_anomaly_rows), cls: "accent-emerald", vcls: "emerald" }
    ];
    document.getElementById("dqKpis").innerHTML = dqCards.map(function (c) {
      return "<div class='kpi-card " + c.cls + "'>"
        + "<div class='kpi-label'><span class='kpi-dot'></span><span>" + escHtml(c.label) + "</span></div>"
        + "<div class='kpi-value " + c.vcls + "' style='font-size:18px;'>" + escHtml(c.val) + "</div>"
        + "<div class='kpi-note'>" + escHtml(c.note) + "</div>"
        + "</div>";
    }).join("");

    var evHead = "<thead><tr><th>行为类型</th><th class='num'>清洗前行数</th><th class='num'>清洗后行数</th><th class='num'>去重剔除</th><th class='num'>剔除率</th></tr></thead>";
    var evBody = "<tbody>" + dq.event_audit.map(function (e) {
      return "<tr>"
        + "<td><strong>" + escHtml(e.label) + "</strong></td>"
        + "<td class='num'>" + fmtInt(e.before) + "</td>"
        + "<td class='num'>" + fmtInt(e.after) + "</td>"
        + "<td class='num'>" + fmtInt(e.removed) + "</td>"
        + "<td class='num'>" + fmtPct(e.removed_rate, 2) + "</td>"
        + "</tr>";
    }).join("") + "</tbody>";
    document.getElementById("tableDqEvents").innerHTML = evHead + evBody;

    var fieldNotes = {
      user_id: "主键完整无缺失",
      timestamp: "UTC 时间戳无缺失/异常",
      event_type: "标准化 5 类事件无未知值",
      event_type_raw: "原始事件字段完整",
      item_id: "浏览/搜索页无单品 ID 属业务正常现象",
      session_id: "源日志未提供会话字段，已用 24h 间隔重构"
    };
    var msHead = "<thead><tr><th>审计字段</th><th class='num'>清洗后缺失率</th><th>审计说明</th></tr></thead>";
    var msBody = "<tbody>" + dq.missing_audit.map(function (m) {
      var badge = m.missing_rate === 0
        ? "<span class='badge badge-emerald'>0.00%</span>"
        : "<span class='badge badge-coral'>" + fmtPct(m.missing_rate, 2) + "</span>";
      return "<tr>"
        + "<td><code>" + escHtml(m.field) + "</code></td>"
        + "<td class='num'>" + badge + "</td>"
        + "<td>" + escHtml(fieldNotes[m.field] || "—") + "</td>"
        + "</tr>";
    }).join("") + "</tbody>";
    document.getElementById("tableDqMissing").innerHTML = msHead + msBody;
  }

  function renderCrosstabChart() {
    var ops = DATA.operations;
    var ch = getChart("chartCrosstab");
    if (!ch) return;
    var rows = ops.crosstab.slice().reverse();
    var isShare = state.crosstabMode === "share";

    ch.setOption({
      tooltip: tooltipOpt({
        trigger: "axis",
        axisPointer: { type: "shadow", shadowStyle: { color: "rgba(109,40,217,0.04)" } },
        confine: true,
        formatter: function (params) {
          var raw = rows[params[0].dataIndex];
          var lines = [
            "<strong>" + escHtml(raw.segment) + "</strong>（共 " + fmtInt(raw.total) + " 人）"
          ];
          ["优先触达", "持续观察", "低频培育"].forEach(function (prio) {
            lines.push(prio + "：" + fmtInt(raw[prio]) + " 人（" + fmtPct(raw[prio + "_share"], 1) + "）");
          });
          lines.push("7 日平均购买倾向：" + fmtPct(raw.mean_prob, 2));
          return lines.join("<br/>");
        }
      }),
      legend: {
        bottom: 4,
        left: "center",
        icon: "roundRect",
        itemWidth: 11,
        itemHeight: 11,
        itemGap: 20,
        textStyle: { color: COLORS.inkSub, fontSize: 12 }
      },
      grid: { top: 24, bottom: 72, left: 132, right: 38 },
      xAxis: {
        type: "value",
        name: isShare ? "分层内占比" : "客户人数",
        nameLocation: "middle",
        nameGap: 26,
        max: isShare ? 1 : null,
        nameTextStyle: { color: COLORS.inkMuted, fontSize: 11.5 },
        axisLabel: {
          color: COLORS.inkMuted,
          fontSize: 11.5,
          formatter: function (v) { return isShare ? fmtPct(v, 0) : fmtCompact(v); }
        },
        splitLine: { lineStyle: { color: COLORS.gridLine, type: "dashed" } }
      },
      yAxis: {
        type: "category",
        data: rows.map(function (r) { return r.segment; }),
        axisLine: { lineStyle: { color: COLORS.axisLine } },
        axisTick: { show: false },
        axisLabel: { color: COLORS.ink, fontSize: 12 }
      },
      series: [
        {
          name: "优先触达",
          type: "bar",
          stack: "prio",
          barWidth: 20,
          itemStyle: { color: COLORS.rose },
          labelLayout: { hideOverlap: true },
          data: rows.map(function (r) { return isShare ? r["优先触达_share"] : r["优先触达"]; })
        },
        {
          name: "持续观察",
          type: "bar",
          stack: "prio",
          barWidth: 20,
          itemStyle: { color: COLORS.coralSoft },
          labelLayout: { hideOverlap: true },
          data: rows.map(function (r) { return isShare ? r["持续观察_share"] : r["持续观察"]; })
        },
        {
          name: "低频培育",
          type: "bar",
          stack: "prio",
          barWidth: 20,
          itemStyle: { color: COLORS.cyanPale, borderRadius: [0, 6, 6, 0] },
          labelLayout: { hideOverlap: true },
          data: rows.map(function (r) { return isShare ? r["低频培育_share"] : r["低频培育"]; })
        }
      ]
    }, true);
  }

  /* ==================== VIEW SWITCHING & EVENTS ==================== */
  function renderViewCharts(viewId) {
    if (!echartsReady) return;
    if (viewId === "overview") renderOverviewCharts();
    else if (viewId === "behavior") renderBehaviorCharts();
    else if (viewId === "modeling") renderModelingCharts();
    else if (viewId === "operations") renderCrosstabChart();
    renderedViews[viewId] = true;
  }

  function switchView(viewId) {
    activeView = viewId;
    document.querySelectorAll(".view-section").forEach(function (sec) {
      sec.classList.toggle("active", sec.id === "view-" + viewId);
    });
    document.querySelectorAll(".nav-btn").forEach(function (btn) {
      btn.classList.toggle("active", btn.getAttribute("data-view") === viewId);
    });
    closeMobileSidebar();
    if (!renderedViews[viewId]) {
      renderViewCharts(viewId);
    }
    requestAnimationFrame(resizeActiveCharts);
  }

  function closeMobileSidebar() {
    document.getElementById("sidebar").classList.remove("open");
    document.getElementById("sidebarBackdrop").classList.remove("show");
  }

  function bindEvents() {
    document.querySelectorAll(".nav-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        switchView(btn.getAttribute("data-view"));
      });
    });

    document.getElementById("mobileMenuBtn").addEventListener("click", function () {
      document.getElementById("sidebar").classList.toggle("open");
      document.getElementById("sidebarBackdrop").classList.toggle("show");
    });
    document.getElementById("sidebarBackdrop").addEventListener("click", closeMobileSidebar);

    document.querySelectorAll("#trendModeGroup .seg-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        document.querySelectorAll("#trendModeGroup .seg-btn").forEach(function (b) { b.classList.remove("active"); });
        btn.classList.add("active");
        state.trendMode = btn.getAttribute("data-mode");
        renderTrendChart();
      });
    });

    document.getElementById("chkExcludeSame").addEventListener("change", function (e) {
      state.excludeSamePath = e.target.checked;
      renderPathsChart();
    });

    document.querySelectorAll("#modelMetricGroup .seg-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        document.querySelectorAll("#modelMetricGroup .seg-btn").forEach(function (b) { b.classList.remove("active"); });
        btn.classList.add("active");
        state.modelMetricGroup = btn.getAttribute("data-group");
        renderModelCompareChart();
      });
    });

    document.querySelectorAll("#stabilityMetricGroup .seg-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        document.querySelectorAll("#stabilityMetricGroup .seg-btn").forEach(function (b) { b.classList.remove("active"); });
        btn.classList.add("active");
        state.stabilityMetric = btn.getAttribute("data-metric");
        renderStabilityChart();
      });
    });

    document.querySelectorAll("#impModelGroup .seg-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        document.querySelectorAll("#impModelGroup .seg-btn").forEach(function (b) { b.classList.remove("active"); });
        btn.classList.add("active");
        state.impMode = btn.getAttribute("data-imp");
        renderImportanceChart();
      });
    });

    document.getElementById("logitSearch").addEventListener("input", function (e) {
      state.logitSearch = e.target.value;
      renderLogitTable();
    });
    document.querySelectorAll("#logitFilterGroup .seg-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        document.querySelectorAll("#logitFilterGroup .seg-btn").forEach(function (b) { b.classList.remove("active"); });
        btn.classList.add("active");
        state.logitFilter = btn.getAttribute("data-filter");
        renderLogitTable();
      });
    });

    document.querySelectorAll("#crosstabModeGroup .seg-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        document.querySelectorAll("#crosstabModeGroup .seg-btn").forEach(function (b) { b.classList.remove("active"); });
        btn.classList.add("active");
        state.crosstabMode = btn.getAttribute("data-mode");
        renderCrosstabChart();
      });
    });

    var resizeTimer = null;
    window.addEventListener("resize", function () {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(resizeActiveCharts, 120);
    });
  }

  /* ==================== 3-TIER ECHARTS CDN FALLBACK ==================== */
  function loadECharts(onSuccess, onFail) {
    if (window.echarts) {
      onSuccess();
      return;
    }
    var urls = [
      "https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js",
      "https://unpkg.com/echarts@5.5.1/dist/echarts.min.js",
      "https://cdnjs.cloudflare.com/ajax/libs/echarts/5.5.1/echarts.min.js"
    ];
    var idx = 0;
    function tryNext() {
      if (idx >= urls.length) {
        onFail();
        return;
      }
      var s = document.createElement("script");
      s.src = urls[idx++];
      s.async = true;
      s.onload = function () {
        if (window.echarts) onSuccess();
        else tryNext();
      };
      s.onerror = tryNext;
      document.head.appendChild(s);
    }
    tryNext();
  }

  // Bootstrap DOM immediately (KPIs & tables work even before ECharts loads)
  initChrome();
  populateOverviewDom();
  populateBehaviorDom();
  populateModelingDom();
  populateOperationsDom();
  bindEvents();

  loadECharts(
    function () {
      echartsReady = true;
      renderViewCharts(activeView);
    },
    function () {
      document.getElementById("cdnBanner").style.display = "block";
    }
  );
})();
</script>
</body>
</html>
"""


def build_portal() -> Path:
    payload = build_payload()
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html_text = HTML_TEMPLATE.replace("__PORTAL_DATA__", serialized)
    PORTAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    PORTAL_PATH.write_text(html_text, encoding="utf-8")
    return PORTAL_PATH


def main() -> None:
    out = build_portal()
    size_kb = out.stat().st_size / 1024.0
    print(f"Generated {out.relative_to(ROOT).as_posix()} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
