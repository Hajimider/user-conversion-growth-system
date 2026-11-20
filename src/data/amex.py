from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

AMEX_FEATURE_COLUMNS = [f"var_{index}" for index in range(1, 51)]
AMEX_FEATURE_VERSION = "amex_offer_click_features_v1"
AMEX_SOURCE = "kaggle:pratsharma7/the-american-express-campus-challenge-dataset"


def _binary_series(values: pd.Series) -> pd.Series:
    normalized = values.astype("string").str.strip().str.lower()
    mapped = normalized.map({"true": 1, "false": 0, "1": 1, "0": 0})
    return pd.to_numeric(mapped.fillna(normalized), errors="coerce")


def deduplicate_amex_events(frame: pd.DataFrame) -> pd.DataFrame:
    metadata = dict(frame.attrs.get("amex_metadata", {}))
    duplicate_key = ["user_id", "timestamp", "item_id", "label"]
    before = len(frame)
    duplicate_rows = int(frame.duplicated(duplicate_key).sum())
    cleaned = frame.drop_duplicates(duplicate_key, keep="first").reset_index(drop=True)
    metadata.update({
        "rows_before_dedup": before,
        "sampled_rows": len(cleaned),
        "duplicate_rows_detected": duplicate_rows,
        "duplicate_rows_removed": duplicate_rows,
    })
    cleaned.attrs["amex_metadata"] = metadata
    return cleaned


def load_amex_dataset(
    path: str | Path,
    row_limit: int = 300_000,
    sample_seed: int = 2025,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Load a deterministic, stratified-by-chunk Amex offer-click sample."""
    path = Path(path)
    columns = ["customer_id", "offer_id", "event_ts", "event_dt", "offer_action", *AMEX_FEATURE_COLUMNS]
    sampled: list[pd.DataFrame] = []
    raw_rows = 0
    invalid_event_ts_rows = 0
    invalid_event_dt_rows = 0
    for chunk_index, chunk in enumerate(pd.read_csv(path, usecols=columns, chunksize=200_000)):
        raw_rows += len(chunk)
        event_ts = pd.to_datetime(chunk["event_ts"], errors="coerce", utc=True, format="mixed")
        event_dt = pd.to_datetime(chunk["event_dt"], errors="coerce", utc=True, format="mixed")
        invalid_event_ts_rows += int(event_ts.isna().sum())
        invalid_event_dt_rows += int(event_dt.isna().sum())
        chunk["timestamp"] = event_ts.fillna(event_dt)
        chunk["label"] = _binary_series(chunk["offer_action"])
        for feature in AMEX_FEATURE_COLUMNS:
            chunk[feature] = _binary_series(chunk[feature]) if chunk[feature].dtype == "object" else pd.to_numeric(chunk[feature], errors="coerce")
        chunk = chunk.dropna(subset=["customer_id", "offer_id", "timestamp", "label"])
        if not chunk.empty:
            sampled.append(chunk.sample(frac=0.2, random_state=sample_seed + chunk_index))
    if not sampled:
        raise ValueError(f"no valid Amex rows found in {path}")
    frame = pd.concat(sampled, ignore_index=True)
    if len(frame) > row_limit:
        frame = frame.sample(row_limit, random_state=sample_seed)
    frame["user_id"] = frame["customer_id"].astype(str)
    frame["item_id"] = frame["offer_id"].astype(str)
    frame["cutoff"] = frame["timestamp"]
    frame["event_type"] = "offer_view"
    frame = frame[["user_id", "timestamp", "cutoff", "event_type", "item_id", "label", *AMEX_FEATURE_COLUMNS]].sort_values("timestamp").reset_index(drop=True)
    frame.attrs["amex_metadata"] = {
        "raw_rows": raw_rows,
        "sampled_rows": len(frame),
        "rows_before_dedup": len(frame),
        "row_limit": row_limit,
        "sample_seed": sample_seed,
        "sampling_rule": "每个 CSV 分块固定比例抽样后，再固定种子抽取上限",
        "invalid_event_ts_rows": invalid_event_ts_rows,
        "invalid_event_dt_rows": invalid_event_dt_rows,
        "duplicate_rows_detected": int(frame.duplicated(["user_id", "timestamp", "item_id", "label"]).sum()),
        "duplicate_rows_removed": 0,
        "source": AMEX_SOURCE,
    }
    return deduplicate_amex_events(frame) if deduplicate else frame


def amex_quality_report(frame: pd.DataFrame) -> dict:
    metadata = frame.attrs.get("amex_metadata", {})
    labels = frame["label"].astype(int)
    rows_before_dedup = int(metadata.get("rows_before_dedup", len(frame)))
    duplicate_rows = int(metadata.get("duplicate_rows_detected", metadata.get("duplicate_rows_removed", 0)))
    removed_rows = int(metadata.get("duplicate_rows_removed", 0))
    return {
        "source": AMEX_SOURCE,
        "profile": "amex_offer_click",
        "synthetic_demo": False,
        "rows": int(len(frame)),
        "rows_before_dedup": rows_before_dedup,
        "duplicate_rows": duplicate_rows,
        "duplicate_rate": float(duplicate_rows / rows_before_dedup) if rows_before_dedup else 0.0,
        "input_duplicate_rows": duplicate_rows,
        "input_duplicate_rate": float(duplicate_rows / rows_before_dedup) if rows_before_dedup else 0.0,
        "source_rows": int(metadata.get("raw_rows", len(frame))),
        "users": int(frame["user_id"].nunique()),
        "items": int(frame["item_id"].nunique()),
        "event_counts": {"offer_view": int(len(frame)), "offer_click": int(labels.sum())},
        "target_label": "offer_action：是否点击优惠",
        "positive_rows": int(labels.sum()),
        "positive_rate": float(labels.mean()),
        "start": frame["timestamp"].min().isoformat() if not frame.empty else None,
        "end": frame["timestamp"].max().isoformat() if not frame.empty else None,
        "invalid_event_ts_rows": int(metadata.get("invalid_event_ts_rows", 0)),
        "invalid_event_dt_rows": int(metadata.get("invalid_event_dt_rows", 0)),
        "rows_removed_by_dedup": removed_rows,
        "sampling": {key: metadata[key] for key in ["row_limit", "sample_seed", "sampling_rule"] if key in metadata},
        "license_note": "Kaggle 数据集元数据显示 MIT；使用时仍需遵守 American Express Campus Challenge 数据页面和竞赛条款。",
    }


def amex_behavior_summary(frame: pd.DataFrame) -> dict:
    daily = frame.assign(date=frame["timestamp"].dt.floor("D")).groupby("date").agg(offer_view=("label", "size"), offer_click=("label", "sum")).reset_index()
    customers = frame.groupby("user_id").agg(events=("label", "size"), clicked=("label", "sum"))
    group_count = min(3, len(customers))
    customers["activity_group"] = pd.qcut(customers["events"].rank(method="first"), q=group_count, labels=["low", "medium", "high"][:group_count])
    customers["clicked_customer"] = (customers["clicked"] > 0).astype(int)
    groups = customers.groupby("activity_group", observed=True).agg(
        count=("clicked_customer", "size"),
        sum=("clicked", "sum"),
        clickers=("clicked_customer", "sum"),
        mean=("clicked_customer", "mean"),
    ).reset_index()
    groups["click_rate"] = groups["mean"]
    return {
        "funnel": {"offer_view": int(len(frame)), "offer_click": int(frame["label"].sum())},
        "daily_trend": daily.to_dict(orient="records"),
        "activity_purchase": groups.to_dict(orient="records"),
    }


def amex_statistics(frame: pd.DataFrame) -> dict:
    engaged = frame["var_39"].fillna(0) > 0
    rates = frame.groupby(engaged)["label"].mean().reindex([False, True])
    difference = float(rates.loc[True] - rates.loc[False]) if rates.notna().all() else None
    return {
        "method": "过去 30 天滚动点击用户与优惠点击率的观察关联",
        "engaged_click_rate": float(rates.loc[True]) if pd.notna(rates.loc[True]) else None,
        "not_engaged_click_rate": float(rates.loc[False]) if pd.notna(rates.loc[False]) else None,
        "rate_difference": difference,
        "ci95": [None, None],
        "p_value": None,
        "interpretation": "关联结果不代表因果增量",
    }
