from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.data.pipeline import RECSYS_EVENT_FILES, deduplicate_events, normalize_events, quality_report
from src.experiments import build_ab_test_plan
from src.features.windows import build_scoring_snapshot, build_snapshot_dataset, time_split
from src.models.train import train_models
from src.sql_analysis import run_sql_analysis
from src.statistics.analysis import behavior_summary, compare_add_to_cart, logistic_association

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "recsys_2025"
OUTPUT_DIR = ROOT / "reports" / "latest"
SAMPLE_MODULUS = 128
SOURCE = "Synerise RecSys Challenge 2025"
TRANSITION_MAX_GAP_SECONDS = 24 * 60 * 60
EVENT_LABELS = {
    "view": "浏览", "search": "搜索", "add_to_cart": "加购",
    "purchase": "购买", "remove_from_cart": "移出购物车",
}

# 每个 RFM 分层依次对应前 10%、其后 40%、剩余 50% 的触达动作。
LOW_FREQUENCY = ("低频培育", "自然推荐与内容培育", "每周至多 1 次站内展示")
STRATEGY_MATRIX = {
    "高频复购": (
        ("优先触达", "补货提醒或会员权益", "7 天内最多 1 次主动提醒"),
        ("持续观察", "推送同类商品补货信息", "7 天内最多 1 次站内提醒"), LOW_FREQUENCY,
    ),
    "稳健回购": (
        ("优先触达", "推荐常购类目与复购权益", "7 天内最多 1 次主动提醒"),
        ("持续观察", "展示与历史订单相关的搭配", "每周至多 1 次站内展示"), LOW_FREQUENCY,
    ),
    "待唤醒": (
        ("优先触达", "小范围回流权益试验", "14 天内最多 1 次主动触达"),
        ("持续观察", "展示常购类目新品", "14 天内最多 1 次站内提醒"), LOW_FREQUENCY,
    ),
    "沉睡客户": (
        ("持续观察", "观察回访后再试点唤醒", "当前不主动触达"),
        ("低频培育", "保留自然回流入口", "当前不主动触达"),
        ("低频培育", "暂停唤醒活动露出", "当前不主动触达"),
    ),
    "高意向加购待转化": (
        ("优先触达", "购物车提醒并补充商品信息", "7 天内最多 1 次，购买后停止"),
        ("持续观察", "回访时展示购物车入口", "每周至多 1 次站内展示"), LOW_FREQUENCY,
    ),
    "浅层浏览访客": (
        ("持续观察", "推荐浏览过的类目或商品", "每周至多 1 次站内展示"),
        ("持续观察", "回访时补充类目推荐", "每周至多 1 次站内展示"), LOW_FREQUENCY,
    ),
    "其他行为待转化": (
        ("持续观察", "按近期交互补充推荐", "每周至多 1 次站内展示"),
        LOW_FREQUENCY, LOW_FREQUENCY,
    ),
}


def load_growth_events(
    data_dir: str | Path = DATA_DIR, sample_modulus: int = SAMPLE_MODULUS,
) -> tuple[pd.DataFrame, dict]:
    if sample_modulus < 1:
        raise ValueError("抽样模数必须为正整数")
    frames = []
    input_rows = 0
    for filename, event_type in RECSYS_EVENT_FILES.items():
        path = Path(data_dir) / "input" / filename
        if not path.is_file():
            raise FileNotFoundError(f"缺少 RecSys 行为文件：{path}")
        parquet = pq.ParquetFile(path)
        input_rows += parquet.metadata.num_rows
        columns = ["client_id", "timestamp"] + (["sku"] if "sku" in parquet.schema.names else [])
        for batch in parquet.iter_batches(columns=columns, batch_size=250_000):
            frame = batch.to_pandas()
            sampled = frame.loc[pd.util.hash_pandas_object(frame.client_id, index=False) % sample_modulus == 0]
            if not sampled.empty:
                frames.append(normalize_events(sampled.assign(event_type=event_type)))
    if not frames:
        raise ValueError("抽样后无行为事件，请减小抽样模数")
    normalized = pd.concat(frames, ignore_index=True)
    before = quality_report(normalized, SOURCE)
    valid = normalized.dropna(subset=["user_id", "timestamp"])
    valid = valid.loc[valid.event_type.ne("unknown")]
    clean = deduplicate_events(valid)
    if clean.empty:
        raise ValueError("归一化后无合格行为事件")
    audit = quality_report(clean, SOURCE)
    audit.update(
        sampling={"method": "按 client_id 固定哈希取模，保留抽中用户的全部行为", "modulus": sample_modulus,
                  "input_rows": input_rows},
        columns=list(clean.columns),
        before_cleaning=before,
        invalid_rows_removed=len(normalized) - len(valid),
        duplicate_rows_removed=len(valid) - len(clean),
    )
    return clean, audit


def _add_rfm(
    snapshots: pd.DataFrame, events: pd.DataFrame, catalog: pd.DataFrame, observation_days: int = 30,
) -> pd.DataFrame:
    purchases = events.loc[events.event_type.eq("purchase"), ["user_id", "timestamp", "item_id"]].copy()
    prices = catalog.dropna(subset=["sku"]).assign(sku=lambda data: data.sku.astype("string")).set_index("sku").price
    purchases["price"] = purchases.item_id.map(prices)
    frames = []
    for cutoff, frame in snapshots.groupby("cutoff", sort=False):
        past = purchases.loc[purchases.timestamp.le(cutoff)]
        history = past.groupby("user_id").timestamp.agg(first_purchase="min", last_purchase="max")
        recent = past.loc[past.timestamp.gt(cutoff - pd.Timedelta(days=observation_days))]
        window = recent.groupby("user_id").agg(
            last_purchase_window=("timestamp", "max"), rfm_frequency=("timestamp", "size"),
            price_bucket_preference=("price", "median"),
        )
        current = frame.join(history, on="user_id").join(window, on="user_id")
        current["ever_purchase"] = current.last_purchase.notna()
        current["days_since_last_purchase_all"] = (cutoff - current.last_purchase).dt.total_seconds() / 86400
        current["days_since_last_purchase_30d"] = (cutoff - current.last_purchase_window).dt.total_seconds() / 86400
        current["rfm_frequency"] = current.rfm_frequency.fillna(0).astype(int)
        frames.append(current.drop(columns=["last_purchase", "last_purchase_window"]))
    return pd.concat(frames, ignore_index=True)


def _segment_latest(train: pd.DataFrame, latest: pd.DataFrame) -> pd.DataFrame:
    features = ["days_since_last_purchase_30d", "rfm_frequency", "price_bucket_preference"]
    current = latest.copy()
    current["user_segment"] = np.where(current.ever_purchase, "沉睡客户", "其他行为待转化")
    current.loc[~current.ever_purchase & current.view_count.gt(0), "user_segment"] = "浅层浏览访客"
    current.loc[current.add_to_cart_count.gt(0), "user_segment"] = "高意向加购待转化"
    # A previously purchasing customer with fresh cart intent is a reactivation target.
    current.loc[current.ever_purchase & current.rfm_frequency.eq(0) & current.add_to_cart_count.gt(0), "user_segment"] = "高意向加购待转化"
    eligible = current.rfm_frequency.gt(0)
    current.loc[eligible, "user_segment"] = "稳健回购"
    # Fit on one latest purchased snapshot per customer to avoid repeated-window weighting.
    train_columns = [column for column in ["user_id", "cutoff", *features] if column in train.columns]
    purchased = train.loc[train.rfm_frequency.gt(0), train_columns].copy()
    if {"user_id", "cutoff"}.issubset(purchased.columns):
        purchased = (purchased.sort_values(["user_id", "cutoff"], kind="stable")
                     .drop_duplicates("user_id", keep="last")
                     .drop(columns=["user_id", "cutoff"]))
    else:
        purchased = purchased[features]
    if len(purchased) < 6 or not eligible.any():
        return current
    frequency_cap = float(purchased["rfm_frequency"].quantile(0.99))
    frequency_cap = max(frequency_cap, 1.0)
    purchased["rfm_frequency"] = np.log1p(purchased["rfm_frequency"].clip(upper=frequency_cap))
    medians = purchased.median().fillna(0)
    purchased = purchased.fillna(medians)
    if len(purchased.drop_duplicates()) < 3:
        return current
    scaler = StandardScaler().fit(purchased)
    cluster = KMeans(n_clusters=3, random_state=2026, n_init=10).fit(scaler.transform(purchased))
    profile = purchased.assign(cluster=cluster.labels_).groupby("cluster")[features].mean()
    ranked = profile.sort_values(["rfm_frequency", "days_since_last_purchase_30d"], ascending=[False, True]).index
    names = dict(zip(ranked, ["高频复购", "稳健回购", "待唤醒"]))
    scoring = current.loc[eligible, features].copy()
    scoring["rfm_frequency"] = np.log1p(scoring["rfm_frequency"].clip(upper=frequency_cap))
    labels = cluster.predict(scaler.transform(scoring.fillna(medians)))
    current.loc[eligible, "user_segment"] = pd.Series(labels, index=current.index[eligible]).map(names)
    return current


def _assign_contact_strategy(customers: pd.DataFrame) -> pd.DataFrame:
    result = customers.sort_values(["purchase_probability_7d", "customer_id"], ascending=[False, True]).copy()
    result["propensity_band"] = np.select(
        [np.arange(len(result)) < int(len(result) * 0.1), np.arange(len(result)) < int(len(result) * 0.5)],
        ["前 10%", "其后 40%"], default="剩余 50%",
    )
    band_offsets = {"前 10%": 0, "其后 40%": 1, "剩余 50%": 2}
    for (segment, band), indexes in result.groupby(["user_segment", "propensity_band"]).groups.items():
        priority, action, frequency = STRATEGY_MATRIX[segment][band_offsets[band]]
        result.loc[indexes, "recommendation_priority"] = priority
        result.loc[indexes, "recommended_action"] = action
        result.loc[indexes, "frequency_cap_note"] = frequency
    return result


def _build_behavior_cache(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    behavior = events[["user_id", "timestamp", "event_type"]].copy()
    timestamps = behavior["timestamp"].dt.tz_localize(None)
    behavior["week"] = timestamps.dt.to_period("W").dt.start_time
    behavior["event_name"] = behavior.event_type.map(EVENT_LABELS)
    # Keep only natural weeks with all seven calendar days observed. This removes the
    # truncated first and last weeks from trend interpretation.
    observed_days = behavior.assign(day=timestamps.dt.normalize()).groupby("week")["day"].nunique()
    complete_weeks = observed_days.index[observed_days.eq(7)]
    trend_behavior = behavior.loc[behavior.week.isin(complete_weeks)]
    trend = trend_behavior.groupby(["week", "event_name"]).user_id.nunique().rename("customers").reset_index()
    trend.attrs["weekly_trend_rule"] = "仅保留覆盖自然周完整 7 个日历日的周，首尾不完整周剔除"
    trend.attrs["excluded_incomplete_weeks"] = [str(value.date()) for value in observed_days.index[~observed_days.index.isin(complete_weeks)]]
    trend.attrs["complete_week_count"] = int(len(complete_weeks))
    transitions = behavior.sort_values(["user_id", "timestamp"], kind="stable")
    transitions["next_event"] = transitions.groupby("user_id").event_name.shift(-1)
    transitions["next_timestamp"] = transitions.groupby("user_id").timestamp.shift(-1)
    transitions["delta_seconds"] = (transitions["next_timestamp"] - transitions["timestamp"]).dt.total_seconds()
    transitions = transitions.dropna(subset=["next_event"]).copy()
    transitions.attrs["excluded_same_second_pairs"] = int((transitions["delta_seconds"] <= 0).sum())
    transitions.attrs["excluded_over_gap_pairs"] = int((transitions["delta_seconds"] > TRANSITION_MAX_GAP_SECONDS).sum())
    transitions = transitions.loc[transitions["delta_seconds"].gt(0) & transitions["delta_seconds"].le(TRANSITION_MAX_GAP_SECONDS)].copy()
    transitions["path"] = transitions.event_name + " → " + transitions.next_event
    transitions["is_same_event"] = transitions.event_name.eq(transitions.next_event)
    paths = (transitions.groupby(["path", "is_same_event"]).size().rename("occurrences").reset_index()
             .sort_values(["occurrences", "path"], ascending=[False, True]).reset_index(drop=True))
    paths.attrs["transition_rule"] = (f"按用户时间升序，仅统计 0 < delta_seconds <= {TRANSITION_MAX_GAP_SECONDS} 的相邻事件；同秒并发事件与超过会话间隔的事件对排除")
    paths.attrs["excluded_same_second_pairs"] = transitions.attrs["excluded_same_second_pairs"]
    paths.attrs["excluded_over_gap_pairs"] = transitions.attrs["excluded_over_gap_pairs"]
    return trend, paths


def _retention_7d(events: pd.DataFrame) -> pd.DataFrame:
    activity = events.assign(cohort_date=events.timestamp.dt.floor("D"))[["user_id", "cohort_date"]].drop_duplicates()
    activity["first_day"] = activity.groupby("user_id").cohort_date.transform("min")
    horizon = pd.Timedelta(days=7)
    last_eligible = activity.cohort_date.max() - horizon
    eligible = activity.loc[activity.first_day.le(last_eligible)].copy()
    eligible["retained_7d"] = eligible.cohort_date.eq(eligible.first_day + horizon)
    return (eligible.groupby("first_day")
            .agg(cohort_users=("user_id", "nunique"), retained_users_7d=("retained_7d", "sum"))
            .assign(retention_rate_7d=lambda frame: frame.retained_users_7d / frame.cohort_users)
            .rename_axis("cohort_date").reset_index())


def _write_json(output: Path, name: str, payload: dict) -> None:
    (output / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str, allow_nan=False),
                               encoding="utf-8")


def build_growth_report(
    data_dir: str | Path = DATA_DIR,
    output_dir: str | Path = OUTPUT_DIR,
    progress_callback: Callable[[int, int, str], None] | None = None,
    *,
    sample_modulus: int = SAMPLE_MODULUS,
    experiment_relative_lift: float = 0.10,
) -> dict:
    def progress(step: int, label: str) -> None:
        if progress_callback is not None:
            progress_callback(step, 5, label)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    progress(0, "加载 RecSys 行为与商品数据")
    events, audit = load_growth_events(data_dir, sample_modulus)
    catalog = pd.read_parquet(Path(data_dir) / "product_properties.parquet", columns=["sku", "category", "price"])
    progress(1, "构造历史滑窗与最新时点待打分快照")
    snapshots = _add_rfm(build_snapshot_dataset(events, catalog=catalog), events, catalog)
    train, valid, test = time_split(snapshots)
    latest = _add_rfm(build_scoring_snapshot(events, catalog=catalog), events, catalog)
    latest = _segment_latest(train, latest)
    latest["customer_id"] = latest.user_id.map(
        lambda value: hashlib.blake2s(value.encode(), digest_size=8).hexdigest().upper(),
    )

    progress(2, "训练模型并为最新时点客户打分")
    metrics = train_models((train, valid, test), output / "models")
    bundle = joblib.load(output / "models" / f"{metrics['selected_model']}.joblib")
    latest["purchase_probability_7d"] = bundle["model"].predict_proba(latest[bundle["feature_columns"]])[:, 1]
    latest = _assign_contact_strategy(latest).drop(columns="user_id")
    selected_test = metrics["models"][metrics["selected_model"]]["test"]
    baseline_rate = selected_test["positive_rate"]
    top_precision = selected_test["precision_at_10"]
    lift_at_10 = top_precision / baseline_rate if top_precision is not None and baseline_rate else None
    experiment = build_ab_test_plan(baseline_rate, test_rows=len(test), relative_lift=experiment_relative_lift)

    progress(3, "计算留存、关联统计与 SQL 指标")
    retention = _retention_7d(events)
    trend, paths = _build_behavior_cache(events)
    behavior = behavior_summary(events)
    behavior["transition_rule"] = paths.attrs.get("transition_rule")
    behavior["excluded_same_second_pairs"] = paths.attrs.get("excluded_same_second_pairs", 0)
    behavior["excluded_over_gap_pairs"] = paths.attrs.get("excluded_over_gap_pairs", 0)
    behavior["top_transitions"] = paths.loc[~paths["is_same_event"]].head(10).to_dict("records")
    behavior["weekly_trend_rule"] = trend.attrs.get("weekly_trend_rule")
    behavior["excluded_incomplete_weeks"] = trend.attrs.get("excluded_incomplete_weeks", [])
    behavior["complete_week_count"] = trend.attrs.get("complete_week_count", 0)
    sql_summary = run_sql_analysis(events)
    regression = logistic_association(train)
    cart_stats = compare_add_to_cart(train)
    report = {
        "source": SOURCE,
        "event_range": [events.timestamp.min().isoformat(), events.timestamp.max().isoformat()],
        "rows": len(events),
        "users": int(events.user_id.nunique()),
        "event_counts": audit["event_counts"],
        "snapshot_count": len(snapshots),
        "train_cutoff_end": train.cutoff.max().isoformat(),
        "validation_cutoff_start": valid.cutoff.min().isoformat(),
        "test_cutoff_start": test.cutoff.min().isoformat(),
        "business_summary": {
            "test_rows": len(test), "baseline_positive_rate": baseline_rate,
            "top_k_fraction": selected_test["top_k_fraction"], "top_k_precision": top_precision,
            "top_k_recall": selected_test["recall_at_10"], "lift_at_10": lift_at_10,
        },
        "scoring": {"cutoff": latest.cutoff.iloc[0].isoformat(), "rows": len(latest), "prediction_days": 7,
                    "prediction_end": (latest.cutoff.iloc[0] + pd.Timedelta(days=7)).isoformat()},
        "segment_counts": latest.user_segment.value_counts().to_dict(),
        "priority_counts": latest.recommendation_priority.value_counts().to_dict(),
        "retention_summary": {
            "d7_weighted_rate": float(retention.retained_users_7d.sum() / retention.cohort_users.sum()) if not retention.empty and retention.cohort_users.sum() else None,
            "d7_unweighted_daily_mean": float(retention.retention_rate_7d.mean()) if not retention.empty else None,
            "cohort_count": int(len(retention)),
            "left_censoring_note": "首日队列受观测窗起点左删失影响，D7 口径仅纳入可完整观测 7 天的队列。",
        },
        "behavior": behavior, "sql": sql_summary, "statistics": regression,
        "model": metrics,
        "limitations": ["数据为 2022 年历史行为。", "商品价格为匿名分位桶。", "模型输出是离线预测结果。"],
    }

    progress(4, "写入分析产物与脱敏触达名单")
    for name, frame in {
        "events": events, "snapshots": snapshots, "customers": latest, "retention": retention,
        "behavior_trend": trend, "behavior_paths": paths,
    }.items():
        frame.to_parquet(output / f"{name}.parquet", index=False)
    for name, payload in {
        "data_quality": audit, "ab_test_plan": experiment, "behavior_summary": behavior,
        "sql_analysis": sql_summary, "cart_association": cart_stats, "growth_metrics": report,
    }.items():
        _write_json(output, f"{name}.json", payload)
    progress(5, "分析完成")
    return report
