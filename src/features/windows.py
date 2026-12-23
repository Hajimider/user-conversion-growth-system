from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_FEATURES = ["view", "search", "add_to_cart", "remove_from_cart", "purchase"]
FEATURE_COLUMNS = [
    *(f"{e}_count" for e in EVENT_FEATURES),
    "active_days", "unique_items", "days_since_last_event",
    "recent_7d_views", "recent_7d_searches", "recent_7d_add_to_cart", "recent_7d_remove_from_cart", "recent_7d_purchases",
    "recent_7d_activity_ratio", "cart_to_view_ratio", "purchase_to_view_ratio", "net_add_to_cart",
    "mean_price_bucket_30d", "max_price_bucket_30d", "unique_categories_30d",
]
FEATURE_VERSION = "conversion_features_v3"


def _prepare_events(events: pd.DataFrame, catalog: pd.DataFrame | None) -> pd.DataFrame:
    clean = events.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable").copy()
    if clean.empty:
        raise ValueError("events contain no valid timestamps")
    if catalog is None:
        return clean.assign(price=np.nan, category=np.nan)
    products = catalog.dropna(subset=["sku"]).assign(sku=lambda data: data.sku.astype("string")).set_index("sku")
    return clean.join(products[["price", "category"]], on="item_id", validate="m:1")


def _window_features(before: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    recent = before[before.timestamp.gt(cutoff - pd.Timedelta(days=7))]
    frame = pd.DataFrame(index=pd.Index(before.user_id.unique(), name="user_id"))
    counts = (before.groupby(["user_id", "event_type"]).size()
              .unstack(fill_value=0)
              .reindex(index=frame.index, columns=EVENT_FEATURES, fill_value=0))
    recent_counts = (recent.groupby(["user_id", "event_type"]).size()
                     .unstack(fill_value=0)
                     .reindex(index=frame.index, columns=EVENT_FEATURES, fill_value=0))
    for event in EVENT_FEATURES:
        frame[f"{event}_count"] = counts[event].astype(int)
    frame["recent_7d_views"] = recent_counts["view"].astype(int)
    frame["recent_7d_searches"] = recent_counts["search"].astype(int)
    frame["recent_7d_add_to_cart"] = recent_counts["add_to_cart"].astype(int)
    frame["recent_7d_remove_from_cart"] = recent_counts["remove_from_cart"].astype(int)
    frame["recent_7d_purchases"] = recent_counts["purchase"].astype(int)
    frame["active_days"] = before.assign(day=before["timestamp"].dt.floor("D")).groupby("user_id")["day"].nunique()
    frame["unique_items"] = before.groupby("user_id")["item_id"].nunique(dropna=True)
    last_event = before.groupby("user_id")["timestamp"].max()
    frame["days_since_last_event"] = (cutoff - last_event).dt.total_seconds() / 86400
    total_activity = frame[[f"{event}_count" for event in EVENT_FEATURES]].sum(axis=1)
    recent_activity = frame[["recent_7d_views", "recent_7d_searches", "recent_7d_add_to_cart",
                             "recent_7d_remove_from_cart", "recent_7d_purchases"]].sum(axis=1)
    frame["recent_7d_activity_ratio"] = recent_activity.div(total_activity.replace(0, np.nan)).fillna(0.0)
    frame["cart_to_view_ratio"] = frame["add_to_cart_count"].div(frame["view_count"].replace(0, np.nan)).fillna(0.0)
    frame["purchase_to_view_ratio"] = frame["purchase_count"].div(frame["view_count"].replace(0, np.nan)).fillna(0.0)
    frame["net_add_to_cart"] = frame["add_to_cart_count"] - frame["remove_from_cart_count"]
    products = before.groupby("user_id").agg(
        mean_price_bucket_30d=("price", "mean"),
        max_price_bucket_30d=("price", "max"),
        unique_categories_30d=("category", "nunique"),
    )
    frame = frame.join(products)
    frame["cutoff"] = cutoff
    return frame.reset_index()


def _observed(clean: pd.DataFrame, cutoff: pd.Timestamp, observation_days: int) -> pd.DataFrame:
    times = clean.timestamp
    start = times.searchsorted(cutoff - pd.Timedelta(days=observation_days), side="right")
    end = times.searchsorted(cutoff, side="right")
    return clean.iloc[start:end]


def build_snapshot_dataset(
    events: pd.DataFrame, observation_days: int = 30, prediction_days: int = 7, step_days: int = 7,
    *, catalog: pd.DataFrame | None = None,
) -> pd.DataFrame:
    clean = _prepare_events(events, catalog)
    start, end = clean.timestamp.iloc[[0, -1]]
    horizon = pd.Timedelta(days=prediction_days)
    cutoffs = pd.date_range(start + pd.Timedelta(days=observation_days), end - horizon, freq=f"{step_days}D")
    buys = clean.loc[clean.event_type.eq("purchase"), ["user_id", "timestamp"]]
    frames = []
    for cutoff in cutoffs:
        before = _observed(clean, cutoff, observation_days)
        if before.empty:
            continue
        frame = _window_features(before, cutoff)
        label_end = cutoff + horizon
        future = _observed(buys, label_end, prediction_days)
        frame["label"] = frame.user_id.isin(future.user_id).astype("int8")
        frame["label_end"] = label_end
        frames.append(frame)
    if not frames:
        raise ValueError("not enough calendar coverage for the requested windows")
    return pd.concat(frames, ignore_index=True)


def build_scoring_snapshot(
    events: pd.DataFrame, cutoff: pd.Timestamp | None = None, observation_days: int = 30,
    *, catalog: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """在可观测截止时点构造待打分客户特征，不生成标签。"""
    clean = _prepare_events(events, catalog)
    cutoff = clean.timestamp.iloc[-1] if cutoff is None else pd.Timestamp(cutoff)
    if clean.timestamp.dt.tz is not None:
        cutoff = cutoff.tz_localize(clean.timestamp.dt.tz) if cutoff.tz is None else cutoff
    before = _observed(clean, cutoff, observation_days)
    if before.empty:
        raise ValueError("no events in the scoring observation window")
    return _window_features(before, cutoff)


def time_split(dataset: pd.DataFrame, train_ratio: float = 0.6, valid_ratio: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not (0 < train_ratio and 0 < valid_ratio and train_ratio + valid_ratio < 1):
        raise ValueError("train and validation ratios must be positive and sum to less than 1")
    ordered = dataset.sort_values("cutoff").reset_index(drop=True)
    # Non-windowed inputs use the event cutoff itself.
    label_end = ordered["label_end"] if "label_end" in ordered else ordered["cutoff"]
    if ordered["cutoff"].isna().any() or label_end.isna().any() or label_end.lt(ordered["cutoff"]).any():
        raise ValueError("cutoff and label_end must be valid, with label_end >= cutoff")
    latest_labels = label_end.groupby(ordered["cutoff"], sort=True).max()
    dates = latest_labels.index
    if len(dates) < 3:
        raise ValueError("at least three cutoff dates are required for a time split")
    valid_offset = min(max(1, int(len(dates) * train_ratio)), len(dates) - 2)
    test_offset = min(max(valid_offset + 1, int(len(dates) * (train_ratio + valid_ratio))), len(dates) - 1)
    test_start = dates[test_offset]
    eligible = latest_labels.loc[(dates < test_start) & latest_labels.lt(test_start)]
    valid_dates = eligible.index[eligible.index >= dates[valid_offset]]
    if valid_dates.empty:
        # A short validation span can be entirely embargoed; try the last safe earlier cutoff.
        valid_dates = eligible.index[-1:]
    if valid_dates.empty:
        raise ValueError("not enough cutoff dates after isolating prediction windows")
    valid_start = valid_dates[0]
    train_dates = dates[(dates < valid_start) & latest_labels.lt(valid_start)]
    if train_dates.empty:
        raise ValueError("not enough cutoff dates after isolating prediction windows")
    return (ordered[ordered["cutoff"].isin(train_dates)], ordered[ordered["cutoff"].isin(valid_dates)],
            ordered[ordered["cutoff"].ge(test_start)])
