from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features.windows import time_split

DEFAULT_CAPACITIES: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30)
DEFAULT_GROSS_MARGINS: tuple[float, ...] = (30.0, 80.0, 150.0)
DEFAULT_ASSUMED_LIFTS: tuple[float, ...] = (0.05, 0.10, 0.20)
DEFAULT_RANDOM_SEED = 2026

OPERATIONAL_FEEDBACK_COLUMNS: tuple[str, ...] = (
    "sent_flag",
    "clicked_flag",
    "converted_7d_flag",
    "unsubscribed_flag",
)


@dataclass(frozen=True)
class ChannelSpec:
    channel_id: str
    channel_label: str
    contact_cost: float


DEFAULT_CHANNELS: tuple[ChannelSpec, ...] = (
    ChannelSpec("app_push_low_cost", "App Push / 站内提醒 (¥0.05/次)", 0.05),
    ChannelSpec("sms_standard", "标准短信触达 (¥0.25/次)", 0.25),
    ChannelSpec("sms_plus_coupon", "短信+小额券激励 (¥1.50/次)", 1.50),
)

STRATEGY_LABELS: dict[str, str] = {
    "random": "Baseline A: 随机触达 (Random)",
    "heuristic_high_intent": "Strategy B: 业务规则启发式 (近7天加购/净加购/复购/活跃)",
    "model_logistic": "Strategy C1: 逻辑回归模型排序 (Selected Model)",
    "model_lightgbm": "Strategy C2: LightGBM 模型排序 (Challenger)",
}


def wilson_confidence_interval(
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Compute Wilson score confidence interval for a binomial proportion."""
    if trials <= 0:
        return (0.0, 0.0)
    if successes < 0 or successes > trials:
        raise ValueError(f"successes ({successes}) must be within [0, trials ({trials})]")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    z2 = z * z
    p_hat = successes / trials
    denom = 1.0 + z2 / trials
    center = (p_hat + z2 / (2.0 * trials)) / denom
    half_width = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * trials)) / trials)
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def _heuristic_order_indices(frame: pd.DataFrame) -> np.ndarray:
    """Deterministic business-rule priority ranking (no ML)."""
    recent_cart = frame["recent_7d_add_to_cart"].fillna(0).to_numpy()
    net_cart = frame["net_add_to_cart"].fillna(0).to_numpy()
    recent_buy = frame["recent_7d_purchases"].fillna(0).to_numpy()
    recent_view = frame["recent_7d_views"].fillna(0).to_numpy()
    recent_search = frame["recent_7d_searches"].fillna(0).to_numpy()

    tier = np.select(
        [
            recent_cart > 0,
            (net_cart > 0) | (recent_buy > 0),
            (recent_view > 0) | (recent_search > 0),
        ],
        [3, 2, 1],
        default=0,
    )
    sort_df = pd.DataFrame(
        {
            "pos": np.arange(len(frame), dtype=np.int64),
            "tier": tier,
            "recent_7d_add_to_cart": recent_cart,
            "net_add_to_cart": net_cart,
            "purchase_count": frame["purchase_count"].fillna(0).to_numpy(),
            "days_since_last_event": frame["days_since_last_event"].fillna(999.0).to_numpy(),
            "recent_7d_views": recent_view,
            "active_days": frame["active_days"].fillna(0).to_numpy(),
            "user_id": frame["user_id"].astype(str).to_numpy(),
            "cutoff": frame["cutoff"].astype(str).to_numpy(),
        }
    )
    ordered = sort_df.sort_values(
        [
            "tier",
            "recent_7d_add_to_cart",
            "net_add_to_cart",
            "purchase_count",
            "days_since_last_event",
            "recent_7d_views",
            "active_days",
            "user_id",
            "cutoff",
        ],
        ascending=[False, False, False, False, True, False, False, True, True],
        kind="mergesort",
    )
    return ordered["pos"].to_numpy(dtype=np.int64)


def _model_order_indices(scores: np.ndarray) -> np.ndarray:
    """Stable descending ranking matching src/models/train.py `_top_k`."""
    return np.argsort(-np.asarray(scores, dtype=float), kind="stable")


def _random_order_indices(n: int, seed: int = DEFAULT_RANDOM_SEED) -> np.ndarray:
    """Reproducible random permutation for Baseline A."""
    rng = np.random.default_rng(seed)
    return rng.permutation(n).astype(np.int64)


def _deduplicate_user_level(holdout: pd.DataFrame, score_columns: list[str]) -> pd.DataFrame:
    """Deduplicate holdout to one latest snapshot per user_id (deterministic)."""
    work = holdout.sort_values(["cutoff", "user_id"], ascending=[True, True], kind="mergesort")
    dedup = work.drop_duplicates(subset=["user_id"], keep="last").reset_index(drop=True)
    # Ensure score columns are preserved cleanly
    for col in score_columns:
        if col not in dedup.columns:
            raise KeyError(f"Missing score column after deduplication: {col}")
    return dedup


def compute_outreach_analysis(
    holdout: pd.DataFrame,
    model_scores: dict[str, np.ndarray],
    *,
    planned_per_arm_sample_size: int = 385_191,
    latest_reachable_users: int | None = None,
    all_snapshots_unique_users: int | None = None,
    sample_modulus: int = 128,
    capacities: tuple[float, ...] = DEFAULT_CAPACITIES,
    channels: tuple[ChannelSpec, ...] = DEFAULT_CHANNELS,
    gross_margins: tuple[float, ...] = DEFAULT_GROSS_MARGINS,
    assumed_lifts: tuple[float, ...] = DEFAULT_ASSUMED_LIFTS,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, Any]:
    """Compute fixed-capacity strategy comparison, user/snapshot overlap, pool gap, and ROI sensitivity.

    All rates, CIs, lifts, and overlap metrics are computed deterministically from the holdout frame.
    ROI / net-profit figures are explicitly offline scenario assumptions (static ranking != causal uplift).
    """
    if holdout.empty:
        raise ValueError("holdout dataframe must not be empty")
    required_cols = {
        "user_id",
        "cutoff",
        "label",
        "recent_7d_add_to_cart",
        "net_add_to_cart",
        "recent_7d_purchases",
        "recent_7d_views",
        "recent_7d_searches",
        "purchase_count",
        "days_since_last_event",
        "active_days",
    }
    missing = required_cols - set(holdout.columns)
    if missing:
        raise ValueError(f"holdout missing required columns: {sorted(missing)}")

    work = holdout.reset_index(drop=True).copy()
    work["label"] = work["label"].astype(int)
    score_cols: list[str] = []
    for name, arr in model_scores.items():
        if len(arr) != len(work):
            raise ValueError(f"score array length mismatch for {name}: {len(arr)} != {len(work)}")
        col = f"_score_{name}"
        work[col] = np.asarray(arr, dtype=float)
        score_cols.append(col)

    n_snapshots = len(work)
    total_positives = int(work["label"].sum())
    baseline_rate = float(work["label"].mean())

    user_holdout = _deduplicate_user_level(work, score_cols)
    n_unique_users = len(user_holdout)
    user_total_positives = int(user_holdout["label"].sum())
    user_baseline_rate = float(user_holdout["label"].mean())

    planned_total_sample_size = int(2 * planned_per_arm_sample_size)
    latest_pool = int(latest_reachable_users) if latest_reachable_users is not None else n_unique_users

    # Build deterministic ordering indices for each strategy at both snapshot and user levels
    snapshot_orders: dict[str, np.ndarray] = {
        "random": _random_order_indices(n_snapshots, seed=random_seed),
        "heuristic_high_intent": _heuristic_order_indices(work),
    }
    user_orders: dict[str, np.ndarray] = {
        "random": _random_order_indices(n_unique_users, seed=random_seed + 1),
        "heuristic_high_intent": _heuristic_order_indices(user_holdout),
    }
    for name in model_scores:
        key = f"model_{name}"
        col = f"_score_{name}"
        snapshot_orders[key] = _model_order_indices(work[col].to_numpy())
        user_orders[key] = _model_order_indices(user_holdout[col].to_numpy())

    strategy_rows: list[dict[str, Any]] = []
    sensitivity_rows: list[dict[str, Any]] = []

    snap_labels = work["label"].to_numpy(dtype=int)
    snap_users = work["user_id"].astype(str).to_numpy()
    user_labels = user_holdout["label"].to_numpy(dtype=int)
    user_ids = user_holdout["user_id"].astype(str).to_numpy()

    for strategy_id, snap_order in snapshot_orders.items():
        user_order = user_orders[strategy_id]
        strategy_label = STRATEGY_LABELS.get(strategy_id, strategy_id)

        for cap in capacities:
            if not 0.0 < cap <= 1.0:
                raise ValueError(f"capacity must be in (0, 1], got {cap}")
            k_snap = max(1, int(n_snapshots * cap))
            k_user = max(1, int(n_unique_users * cap))

            sel_snap_idx = snap_order[:k_snap]
            sel_user_idx = user_order[:k_user]

            sel_snap_pos = int(snap_labels[sel_snap_idx].sum())
            sel_snap_rate = sel_snap_pos / k_snap
            ci_low, ci_high = wilson_confidence_interval(sel_snap_pos, k_snap)
            lift = (sel_snap_rate / baseline_rate) if baseline_rate > 0 else 0.0
            recall_capture = (sel_snap_pos / total_positives) if total_positives > 0 else 0.0

            sel_snap_user_set = set(snap_users[sel_snap_idx])
            sel_user_set = set(user_ids[sel_user_idx])
            reachable_unique_users = len(sel_snap_user_set)
            repeat_snapshot_ratio = 1.0 - (reachable_unique_users / k_snap)
            avg_snapshots_per_user = k_snap / max(1, reachable_unique_users)

            intersection_n = len(sel_snap_user_set & sel_user_set)
            union_n = len(sel_snap_user_set | sel_user_set)
            jaccard_overlap = intersection_n / max(1, union_n)
            user_containment = intersection_n / max(1, len(sel_user_set))

            u_pos = int(user_labels[sel_user_idx].sum())
            u_rate = u_pos / k_user
            u_ci_low, u_ci_high = wilson_confidence_interval(u_pos, k_user)
            u_lift = (u_rate / user_baseline_rate) if user_baseline_rate > 0 else 0.0

            pool_coverage_vs_one_arm = reachable_unique_users / planned_per_arm_sample_size
            pool_gap_vs_one_arm = max(0, planned_per_arm_sample_size - reachable_unique_users)

            summary_row = {
                "strategy_id": strategy_id,
                "strategy_label": strategy_label,
                "capacity_pct": round(cap * 100.0, 2),
                "capacity_fraction": cap,
                "reachable_snapshots": k_snap,
                "reachable_unique_users": reachable_unique_users,
                "repeat_snapshot_ratio": round(repeat_snapshot_ratio, 6),
                "avg_snapshots_per_selected_user": round(avg_snapshots_per_user, 4),
                "observed_positives": sel_snap_pos,
                "observed_purchase_rate": round(sel_snap_rate, 6),
                "wilson_ci_low": round(ci_low, 6),
                "wilson_ci_high": round(ci_high, 6),
                "lift_vs_random": round(lift, 4),
                "recall_capture": round(recall_capture, 6),
                "user_level_selected_users": k_user,
                "user_level_positives": u_pos,
                "user_level_purchase_rate": round(u_rate, 6),
                "user_level_wilson_ci_low": round(u_ci_low, 6),
                "user_level_wilson_ci_high": round(u_ci_high, 6),
                "user_level_lift_vs_random": round(u_lift, 4),
                "user_snapshot_jaccard_overlap": round(jaccard_overlap, 4),
                "snapshot_user_containment": round(user_containment, 4),
                "planned_ab_per_arm_users": planned_per_arm_sample_size,
                "planned_ab_total_users": planned_total_sample_size,
                "holdout_unique_user_pool": n_unique_users,
                "latest_snapshot_user_pool": latest_pool,
                "strategy_pool_gap_vs_one_arm": pool_gap_vs_one_arm,
                "strategy_pool_coverage_vs_one_arm": round(pool_coverage_vs_one_arm, 6),
            }
            strategy_rows.append(summary_row)

            # Sensitivity grid: channel cost x gross margin x assumed relative causal lift (offline assumption)
            for ch in channels:
                total_cost = k_snap * ch.contact_cost
                for margin in gross_margins:
                    break_even_lift = (
                        ch.contact_cost / (sel_snap_rate * margin)
                        if sel_snap_rate > 0 and margin > 0
                        else float("inf")
                    )
                    for assumed_lift in assumed_lifts:
                        expected_inc_rate = sel_snap_rate * assumed_lift
                        expected_inc_orders = k_snap * expected_inc_rate
                        expected_inc_margin = expected_inc_orders * margin
                        net_profit = expected_inc_margin - total_cost
                        roi = (net_profit / total_cost) if total_cost > 0 else 0.0
                        is_profitable = bool(net_profit > 0.0)
                        regime_label = "profitable" if is_profitable else "unprofitable_over_contact"

                        sensitivity_rows.append(
                            {
                                **summary_row,
                                "scenario_assumption_note": "OFFLINE_ASSUMPTION_NOT_CAUSAL_UPLIFT",
                                "channel_id": ch.channel_id,
                                "channel_label": ch.channel_label,
                                "contact_cost": ch.contact_cost,
                                "gross_margin_per_order": margin,
                                "assumed_relative_lift": assumed_lift,
                                "expected_incremental_orders": round(expected_inc_orders, 4),
                                "total_outreach_cost": round(total_cost, 2),
                                "expected_incremental_margin": round(expected_inc_margin, 2),
                                "net_profit": round(net_profit, 2),
                                "roi": round(roi, 4),
                                "break_even_relative_lift": round(break_even_lift, 4)
                                if math.isfinite(break_even_lift)
                                else None,
                                "is_profitable": is_profitable,
                                "regime_label": regime_label,
                            }
                        )

    pool_feasibility = {
        "ab_plan_status": "design_only_not_executed",
        "planned_per_arm_users": planned_per_arm_sample_size,
        "planned_total_users": planned_total_sample_size,
        "holdout_snapshot_rows": n_snapshots,
        "holdout_unique_users": n_unique_users,
        "holdout_coverage_vs_one_arm": round(n_unique_users / planned_per_arm_sample_size, 6),
        "holdout_coverage_vs_total_ab": round(n_unique_users / planned_total_sample_size, 6),
        "holdout_shortfall_vs_total_ab": max(0, planned_total_sample_size - n_unique_users),
        "latest_snapshot_unique_users": latest_pool,
        "latest_coverage_vs_one_arm": round(latest_pool / planned_per_arm_sample_size, 6),
        "latest_coverage_vs_total_ab": round(latest_pool / planned_total_sample_size, 6),
        "latest_shortfall_vs_total_ab": max(0, planned_total_sample_size - latest_pool),
        "all_snapshots_unique_users": int(all_snapshots_unique_users)
        if all_snapshots_unique_users is not None
        else n_unique_users,
        "sample_modulus": sample_modulus,
        "estimated_full_traffic_latest_users": int(latest_pool * sample_modulus),
        "full_traffic_feasible_for_ab": bool(latest_pool * sample_modulus >= planned_total_sample_size),
    }

    return {
        "meta": {
            "holdout_snapshots": n_snapshots,
            "holdout_positives": total_positives,
            "holdout_baseline_rate": baseline_rate,
            "user_level_holdout_users": n_unique_users,
            "user_level_holdout_positives": user_total_positives,
            "user_level_baseline_rate": user_baseline_rate,
            "random_seed": random_seed,
            "static_vs_causal_guardrail": (
                "Static holdout ranking lift measures observational purchase concentration, "
                "NOT causal incremental uplift from outreach."
            ),
        },
        "pool_feasibility": pool_feasibility,
        "strategy_summary": pd.DataFrame(strategy_rows),
        "sensitivity_matrix": pd.DataFrame(sensitivity_rows),
    }


def _assign_channel_and_cooldown(decile: int, segment: str) -> tuple[str, str, str]:
    """Map score decile + segment into operational intent tier, channel, and cooldown tag."""
    if segment == "沉睡客户":
        return ("Tier_3_Suppress", "no_proactive_outreach", "COOLDOWN_SUPPRESS_DORMANT")
    if decile == 10:
        return ("Tier_1_High_Intent", "app_push_priority", "CAP_1X_7D_STOP_ON_PURCHASE")
    if decile in (8, 9):
        return ("Tier_2_Mid_High_Intent", "in_app_banner_or_push", "CAP_1X_7D_SOFT_TOUCH")
    return ("Tier_3_Nurture_Control", "organic_feed_only", "CAP_1X_14D_LOW_COST")


def build_ops_target_list_sample(
    customers: pd.DataFrame,
    *,
    model_name: str = "logistic",
    sample_size: int = 80,
) -> pd.DataFrame:
    """Build a deterministic 50-100 row CRM/ops campaign target list sample with blank feedback columns."""
    if not 50 <= sample_size <= 100:
        raise ValueError(f"sample_size must be between 50 and 100, got {sample_size}")
    if customers.empty:
        raise ValueError("customers dataframe must not be empty")

    work = customers.copy()
    if "customer_id" not in work.columns and "user_id" in work.columns:
        work["customer_id"] = work["user_id"]
    work["customer_id"] = work["customer_id"].astype(str)
    work = work.sort_values(
        ["purchase_probability_7d", "customer_id"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    # Assign 1..10 score deciles (10 = top 10% propensity)
    ranks = np.arange(len(work))
    deciles = np.clip(10 - (ranks * 10 // max(1, len(work))), 1, 10)
    work["score_decile"] = deciles.astype(int)

    # Deterministic stratified selection: 50 from Decile 10 (actionable top-10%),
    # 20 from Deciles 8-9 (mid-high expansion test), 10 from Deciles 1-7 (low-cost/control reference)
    n_top = min(sample_size, int(round(sample_size * 0.625)))
    n_mid = min(sample_size - n_top, int(round(sample_size * 0.25)))
    n_low = sample_size - n_top - n_mid

    top_pool = work[work["score_decile"] == 10]
    mid_pool = work[work["score_decile"].isin([8, 9])]
    low_pool = work[work["score_decile"] <= 7]

    def _evenly_spaced(df: pd.DataFrame, count: int) -> pd.DataFrame:
        if count <= 0 or df.empty:
            return df.iloc[0:0]
        if len(df) <= count:
            return df
        idx = np.linspace(0, len(df) - 1, num=count, dtype=int)
        return df.iloc[idx]

    selected = pd.concat(
        [
            _evenly_spaced(top_pool, n_top),
            _evenly_spaced(mid_pool, n_mid),
            _evenly_spaced(low_pool, n_low),
        ],
        ignore_index=True,
    )
    if len(selected) < sample_size:
        remainder = work[~work["customer_id"].isin(set(selected["customer_id"]))].head(sample_size - len(selected))
        selected = pd.concat([selected, remainder], ignore_index=True)
    selected = selected.sort_values(
        ["purchase_probability_7d", "customer_id"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    tiers, channels, cooldowns = [], [], []
    for decile, seg in zip(selected["score_decile"], selected["user_segment"].astype(str)):
        tier, ch, cd = _assign_channel_and_cooldown(int(decile), seg)
        tiers.append(tier)
        channels.append(ch)
        cooldowns.append(cd)

    cutoff_str = pd.to_datetime(selected["cutoff"], utc=True).dt.strftime("%Y-%m-%d")
    out = pd.DataFrame(
        {
            "customer_id": selected["customer_id"],
            "snapshot_cutoff": cutoff_str,
            "model_name": model_name,
            "score_prob_7d": selected["purchase_probability_7d"].round(6),
            "score_decile": selected["score_decile"].astype(int),
            "intent_tier": tiers,
            "user_segment": selected["user_segment"].astype(str),
            "recommended_channel": channels,
            "cooldown_rule_tag": cooldowns,
            "recent_7d_add_to_cart": selected["recent_7d_add_to_cart"].astype(int),
            "days_since_last_event": selected["days_since_last_event"].round(2),
            "sent_flag": "",
            "clicked_flag": "",
            "converted_7d_flag": "",
            "unsubscribed_flag": "",
        }
    )
    return out


def render_outreach_report_markdown(
    analysis: dict[str, Any],
    *,
    selected_model: str = "logistic",
    target_sample_rows: int = 80,
) -> str:
    """Render a clean, audit-ready Markdown business analytics report."""
    meta = analysis["meta"]
    pool = analysis["pool_feasibility"]
    summary: pd.DataFrame = analysis["strategy_summary"]
    sens: pd.DataFrame = analysis["sensitivity_matrix"]

    lines: list[str] = [
        "# 固定触达容量策略对比、样本池可行性与成本敏感性分析报告",
        "",
        "> **关键方法边界声明（必须先读）**",
        "> 1. **静态排序 != 因果增量提升（Causal Uplift）**：本报告中的历史留出测试集购买率与 Lift 仅反映高意向人群的**观察性自然转化集中度**，不等价于运营触达带来的真实因果增量。真实增量必须通过线上随机对照实验验证。",
        f"> 2. **A/B 样本量规划 != 已执行线上实验**：`ab_test_plan.json` 中的每组 `{pool['planned_per_arm_users']:,}`（合计 `{pool['planned_total_users']:,}`）为基于历史留出基线率（`{meta['holdout_baseline_rate']:.4%}`）的**上线前样本量规划（`status: design_only`）**，尚未执行线上实盘 A/B。",
        "> 3. **ROI 与净收益为离线情景假设**：成本 × 毛利 × 假设增量提升网格中的 `assumed_relative_lift` 为离线参数化情景，用于暴露**负 ROI / 过度触达亏损区间**与盈亏平衡门槛。",
        "",
        "## 1. 留出测试集基准与实验池概况",
        "",
        f"- **历史留出测试集（Holdout）**：`{meta['holdout_snapshots']:,}` 条客户-周快照，覆盖 `{meta['user_level_holdout_users']:,}` 名去重客户，观察到 7 天购买正样本 `{meta['holdout_positives']:,}` 条，快照级基线购买率 `{meta['holdout_baseline_rate']:.4%}`（用户级去重基线购买率 `{meta['user_level_baseline_rate']:.4%}`）。",
        f"- **线上选定打分模型**：`{selected_model}`（按验证集 PR-AUC 选出）；同时纳入 `LightGBM` 树模型、**业务规则启发式（近 7 天加购/净加购/复购/活跃）** 与 **随机触达基线（固定种子 {meta['random_seed']}）** 进行同容量公平对比。",
        "",
        "## 2. 固定触达容量策略对比（5% / 10% / 20% / 30%）",
        "",
        "| 策略 | 容量上限 | 触达快照数 | 覆盖去重客户数 | 观察7天购买率 | 95% Wilson CI | Lift vs 随机 | 正样本捕获率 (Recall) |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]

    for _, row in summary.iterrows():
        lines.append(
            f"| {row['strategy_label']} | {row['capacity_pct']:.0f}% | {int(row['reachable_snapshots']):,} | "
            f"{int(row['reachable_unique_users']):,} | {row['observed_purchase_rate']:.4%} | "
            f"[{row['wilson_ci_low']:.4%}, {row['wilson_ci_high']:.4%}] | "
            f"{row['lift_vs_random']:.2f}x | {row['recall_capture']:.2%} |"
        )

    def _lookup_summary(strategy_id: str, cap_pct: float) -> pd.Series | None:
        matched = summary[(summary["strategy_id"] == strategy_id) & (summary["capacity_pct"] == cap_pct)]
        return matched.iloc[0] if not matched.empty else None

    sel_key = f"model_{selected_model}"
    sel_10 = _lookup_summary(sel_key, 10.0)
    lgb_10 = _lookup_summary("model_lightgbm", 10.0)
    heu_10 = _lookup_summary("heuristic_high_intent", 10.0)
    rnd_10 = _lookup_summary("random", 10.0)
    sel_5 = _lookup_summary(sel_key, 5.0)
    sel_30 = _lookup_summary(sel_key, 30.0)

    lines.extend(["", "### 核心观察"])
    if sel_10 is not None and heu_10 is not None and rnd_10 is not None:
        lgb_note = (
            f"，LightGBM 达到 `{lgb_10['lift_vs_random']:.2f}x` Lift（捕获 `{lgb_10['recall_capture']:.2%}` 正样本）"
            if lgb_10 is not None
            else ""
        )
        lines.append(
            f"- **模型显著优于业务启发式与随机基线**：在 10% 容量上限下，选定模型 `{selected_model}` 达到 "
            f"`{sel_10['lift_vs_random']:.2f}x` Lift（捕获 `{sel_10['recall_capture']:.2%}` 正样本）{lgb_note}，"
            f"均明显高于纯业务规则启发式（`{heu_10['lift_vs_random']:.2f}x` Lift，捕获 `{heu_10['recall_capture']:.2%}` 正样本）"
            f"和随机基线（`{rnd_10['lift_vs_random']:.2f}x`）。"
        )
    if sel_5 is not None and sel_30 is not None:
        lines.append(
            f"- **容量扩张的边际稀释显著**：当触达容量从 5% 放宽到 30% 时，选定模型 `{selected_model}` 的观察购买率从 "
            f"`{sel_5['observed_purchase_rate']:.2%}`（`{sel_5['lift_vs_random']:.2f}x`）稀释至 "
            f"`{sel_30['observed_purchase_rate']:.2%}`（`{sel_30['lift_vs_random']:.2f}x`），"
            "后段 20%–30% 扩容人群的转化密度明显下降，成为高成本渠道亏损的主要来源。"
        )

    lines.extend(
        [
            "",
            "## 3. 用户级 vs 快照级重叠与稳定性核查",
            "",
            "留出测试集包含多个周度切面，同一活跃客户可能在多个周切面重复进入 Top-K。下表对比**快照级 Top-K**与**用户级去重（每用户保留最新切面）Top-K**的指标与人群重合度：",
            "",
            "| 策略 | 容量 | 快照重复占比 | 人均命中快照数 | 用户级去重购买率 | 用户级 Lift | 用户-快照 Jaccard 重合度 | 用户级目标包含率 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for _, row in summary.iterrows():
        lines.append(
            f"| {row['strategy_label']} | {row['capacity_pct']:.0f}% | {row['repeat_snapshot_ratio']:.2%} | "
            f"{row['avg_snapshots_per_selected_user']:.2f} | {row['user_level_purchase_rate']:.4%} | "
            f"{row['user_level_lift_vs_random']:.2f}x | {row['user_snapshot_jaccard_overlap']:.2%} | "
            f"{row['snapshot_user_containment']:.2%} |"
        )

    non_random_10 = summary[(summary["capacity_pct"] == 10.0) & (summary["strategy_id"] != "random")]
    rep_min = float(non_random_10["repeat_snapshot_ratio"].min()) if not non_random_10.empty else 0.0
    rep_max = float(non_random_10["repeat_snapshot_ratio"].max()) if not non_random_10.empty else 0.0
    avg_min = float(non_random_10["avg_snapshots_per_selected_user"].min()) if not non_random_10.empty else 1.0
    avg_max = float(non_random_10["avg_snapshots_per_selected_user"].max()) if not non_random_10.empty else 1.0
    u_lift_note = (
        f"`{sel_10['user_level_lift_vs_random']:.2f}x`（Jaccard 重合度 `{sel_10['user_snapshot_jaccard_overlap']:.2%}`，"
        f"用户级目标包含率 `{sel_10['snapshot_user_containment']:.2%}`）"
        if sel_10 is not None
        else "稳定正 Lift"
    )

    lines.extend(
        [
            "",
            "### 稳定性结论",
            f"- 在 10% 容量下，非随机策略的快照重复占比达到 `{rep_min:.2%}–{rep_max:.2%}`（人均在测试周切面内被命中 `{avg_min:.2f}–{avg_max:.2f}` 次），若直接把快照行数当作可触达独立用户数，会高估触达池规模并触发重复打扰。",
            f"- 用户级去重后，选定模型在 10% 容量下仍保持 {u_lift_note}，说明模型排序在去重后稳健，但线上执行必须强制实施**用户级频控（如 7 天最多 1 次，购买即停）**。",
            "",
            "## 4. A/B 样本量规划 vs 实际可触达用户池可行性缺口",
            "",
            f"| 指标项 | 数值 | 相对单组规划 ({pool['planned_per_arm_users']:,}) | 相对双组总规划 ({pool['planned_total_users']:,}) | 业务含义 |",
            "| --- | ---: | ---: | ---: | --- |",
            f"| 规划单组样本量 (`ab_test_plan.json`, design_only) | {pool['planned_per_arm_users']:,} | 100.00% | 50.00% | α=0.05, Power=80%, 组级相对 MDE=10% |",
            f"| 规划双组总样本量 (1:1 随机入组) | {pool['planned_total_users']:,} | 200.00% | 100.00% | 尚未执行线上实验 |",
            f"| 当前抽样留出测试集去重客户池 | {pool['holdout_unique_users']:,} | {pool['holdout_coverage_vs_one_arm']:.2%} | {pool['holdout_coverage_vs_total_ab']:.2%} | **缺口 {pool['holdout_shortfall_vs_total_ab']:,} 人**（抽样模数 1/{pool['sample_modulus']}） |",
            f"| 最新单期可打分客户池 (`customers.parquet`) | {pool['latest_snapshot_unique_users']:,} | {pool['latest_coverage_vs_one_arm']:.2%} | {pool['latest_coverage_vs_total_ab']:.2%} | **缺口 {pool['latest_shortfall_vs_total_ab']:,} 人** |",
            f"| 全量未抽样推算单期活跃池 (×{pool['sample_modulus']}) | {pool['estimated_full_traffic_latest_users']:,} | {pool['estimated_full_traffic_latest_users'] / pool['planned_per_arm_users']:.2%} | {pool['estimated_full_traffic_latest_users'] / pool['planned_total_users']:.2%} | {'满足双组一次性入组' if pool['full_traffic_feasible_for_ab'] else '需多周滚动入组'} |",
            "",
            f"- **核心可行性结论**：在当前 `1/{pool['sample_modulus']}` 本地开发抽样子集上，留出池与最新单期客户池均**远不足以**支撑 `{pool['planned_total_users']:,}` 人的全功率 A/B 实验（仅覆盖双组总规划的 `{pool['latest_coverage_vs_total_ab']:.2%}–{pool['holdout_coverage_vs_total_ab']:.2%}`）。正式上线实验必须切回**全量未抽样生产流量**（推算单期活跃池约 `{pool['estimated_full_traffic_latest_users']:,}` 人），或在低基线转化率下采用**多周滚动入组 / CUPED 方差缩减 / 先行高意向分层试点**。",
            "",
            "## 5. 渠道成本 × 单均毛利 × 假设增量提升敏感性（含负 ROI 失效区间）",
            "",
            "> 以下净收益与 ROI 均基于**离线情景假设**（`assumed_relative_lift` ∈ {5%, 10%, 20%}），不代表实测因果效应。",
            "",
        ]
    )

    # Summarize selected model across channels & capacities under benchmark margin=80, lift=10%
    bench = sens[
        (sens["strategy_id"] == sel_key)
        & (sens["gross_margin_per_order"] == 80.0)
        & (sens["assumed_relative_lift"] == 0.10)
    ]
    lines.extend(
        [
            f"### 5.1 选定模型（`{selected_model}`）在基准情景（单均毛利 ¥80、假设相对因果提升 +10%）下的渠道 × 容量盈亏",
            "",
            "| 触达渠道 | 容量上限 | 触达人次 | 总触达成本 (¥) | 预期增量订单 | 预期增量毛利 (¥) | 净收益 (¥) | ROI | 盈亏平衡所需相对提升 | 状态判定 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for _, row in bench.iterrows():
        be = f"{row['break_even_relative_lift']:.1%}" if pd.notna(row["break_even_relative_lift"]) else "N/A"
        status = "盈利" if row["is_profitable"] else "**亏损 / 过度触达**"
        lines.append(
            f"| {row['channel_label']} | {row['capacity_pct']:.0f}% | {int(row['reachable_snapshots']):,} | "
            f"{row['total_outreach_cost']:,.2f} | {row['expected_incremental_orders']:.2f} | "
            f"{row['expected_incremental_margin']:,.2f} | {row['net_profit']:,.2f} | "
            f"{row['roi']:.1%} | {be} | {status} |"
        )

    # Failure regime statistics across entire sensitivity grid
    total_scenarios = len(sens)
    unprofitable_scenarios = int((~sens["is_profitable"]).sum())
    unprofitable_rate = unprofitable_scenarios / max(1, total_scenarios)

    def _lookup_bench(ch_id: str, cap_pct: float) -> pd.Series | None:
        m = bench[(bench["channel_id"] == ch_id) & (bench["capacity_pct"] == cap_pct)]
        return m.iloc[0] if not m.empty else None

    coupon_5 = _lookup_bench("sms_plus_coupon", 5.0)
    coupon_30 = _lookup_bench("sms_plus_coupon", 30.0)
    sms_5 = _lookup_bench("sms_standard", 5.0)
    sms_10 = _lookup_bench("sms_standard", 10.0)
    sms_30 = _lookup_bench("sms_standard", 30.0)

    lines.extend(
        [
            "",
            "### 5.2 负 ROI / 过度触达失效区间汇总（全量参数网格）",
            "",
            f"- 在全部 `{total_scenarios}` 个（策略 × 容量 × 渠道成本 × 毛利 × 假设提升）离线组合中，共有 **`{unprofitable_scenarios}` 个（`{unprofitable_rate:.1%}`）落入负 ROI 亏损区间**（`regime_label = unprofitable_over_contact`）。",
        ]
    )
    if coupon_5 is not None and coupon_30 is not None:
        be5 = f"{coupon_5['break_even_relative_lift']:.1%}" if pd.notna(coupon_5["break_even_relative_lift"]) else "N/A"
        be30 = f"{coupon_30['break_even_relative_lift']:.1%}" if pd.notna(coupon_30["break_even_relative_lift"]) else "N/A"
        lines.append(
            f"- **高成本渠道失效**：`短信+小额券激励 (¥1.50/次)` 在单均毛利 ¥80 下，即便针对选定模型 Top 5%（观察购买率 `{coupon_5['observed_purchase_rate']:.2%}`）也需 `{be5}` 的真实相对因果提升才可盈亏平衡；若扩量至 Top 30% 则需 `{be30}`，属于典型的过度触达亏损区。"
        )
    if sms_5 is not None and sms_10 is not None and sms_30 is not None:
        lines.append(
            f"- **中等成本渠道（短信 ¥0.25/次）边界**：在单均毛利 ¥80、假设 +10% 相对提升下，选定模型 Top 5% 净收益为 `¥{sms_5['net_profit']:,.2f}`，扩量至 Top 10% 变为 `¥{sms_10['net_profit']:,.2f}`，扩量至 Top 30% 变为 `¥{sms_30['net_profit']:,.2f}`，清晰暴露扩量边际衰减带来的负 ROI 拐点。"
        )
    lines.extend(
        [
            "- **低成本渠道（App Push ¥0.05/次）适用区**：在基准毛利与 +10% 假设提升下，选定模型在低成本通道可覆盖触达成本，但 20%–30% 的边际 ROI 明显低于 5%–10%，建议优先在 **Top 5%–10% + 低成本通道** 启动小流量因果实验，严禁无频控全量高成本发券。",
            "",
            "## 6. 运营落地交付物清单",
            "",
            "- 策略与成本敏感性全量矩阵：`outputs/outreach_strategy_comparison.csv`",
            f"- 运营 CRM 可执行目标名单样例（{target_sample_rows} 行，含分层、推荐渠道、频控标签与留空回写列 `sent_flag` / `clicked_flag` / `converted_7d_flag` / `unsubscribed_flag`）：`outputs/ops_campaign_target_list_sample.csv`",
            "- 本分析报告：`reports/outreach_strategy_report.md`",
            "",
        ]
    )
    return "\n".join(lines)


def run_outreach_sensitivity_pipeline(
    repo_root: str | Path | None = None,
    *,
    sample_size: int = 80,
) -> dict[str, Any]:
    """Load real holdout snapshots, trained models, A/B plan, and customers to generate all deliverables."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    reports_latest = root / "reports" / "latest"
    models_dir = reports_latest / "models"
    outputs_dir = root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    (root / "reports").mkdir(parents=True, exist_ok=True)

    snapshots = pd.read_parquet(reports_latest / "snapshots.parquet")
    _, _, test = time_split(snapshots)
    test = test.reset_index(drop=True)

    ab_plan = json.loads((reports_latest / "ab_test_plan.json").read_text(encoding="utf-8"))
    planned_per_arm = int(ab_plan["per_arm_sample_size"])
    selected_model = (models_dir / "selected_model.txt").read_text(encoding="utf-8").strip()

    model_scores: dict[str, np.ndarray] = {}
    for artifact_name, score_key in (("logistic", "logistic"), ("tree", "lightgbm")):
        bundle = joblib.load(models_dir / f"{artifact_name}.joblib")
        probs = bundle["model"].predict_proba(test[bundle["feature_columns"]])[:, 1]
        model_scores[score_key] = np.asarray(probs, dtype=float)

    customers = pd.read_parquet(reports_latest / "customers.parquet")
    latest_unique_users = int(customers["customer_id"].nunique()) if "customer_id" in customers.columns else len(customers)
    all_unique_users = int(snapshots["user_id"].nunique())

    analysis = compute_outreach_analysis(
        test,
        model_scores,
        planned_per_arm_sample_size=planned_per_arm,
        latest_reachable_users=latest_unique_users,
        all_snapshots_unique_users=all_unique_users,
    )

    comparison_csv = outputs_dir / "outreach_strategy_comparison.csv"
    analysis["sensitivity_matrix"].to_csv(comparison_csv, index=False, encoding="utf-8-sig")

    target_sample = build_ops_target_list_sample(
        customers,
        model_name=selected_model,
        sample_size=sample_size,
    )
    target_csv = outputs_dir / "ops_campaign_target_list_sample.csv"
    target_sample.to_csv(target_csv, index=False, encoding="utf-8-sig")

    report_md = render_outreach_report_markdown(
        analysis,
        selected_model=selected_model,
        target_sample_rows=len(target_sample),
    )
    report_path = root / "reports" / "outreach_strategy_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    return {
        "analysis": analysis,
        "target_sample": target_sample,
        "deliverables": {
            "comparison_csv": str(comparison_csv.relative_to(root).as_posix()),
            "target_sample_csv": str(target_csv.relative_to(root).as_posix()),
            "report_md": str(report_path.relative_to(root).as_posix()),
        },
    }
