from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_FEATURES = ["view", "search", "add_to_cart", "remove_from_cart", "purchase"]
FEATURE_COLUMNS = [
    *(f"{e}_count" for e in EVENT_FEATURES),
    "active_days", "unique_items", "days_since_last_event",
    "recent_7d_views", "recent_7d_searches", "recent_7d_add_to_cart", "recent_7d_remove_from_cart", "recent_7d_purchases",
    "recent_7d_activity_ratio", "cart_to_view_ratio", "purchase_to_view_ratio", "net_add_to_cart",
]
FEATURE_VERSION = "conversion_features_v2"


def build_snapshot_dataset(events: pd.DataFrame, observation_days: int = 30, prediction_days: int = 7, step_days: int = 7) -> pd.DataFrame:
    clean = events.dropna(subset=["timestamp"]).copy()
    if clean.empty:
        raise ValueError("events contain no valid timestamps")
    start, end = clean["timestamp"].min(), clean["timestamp"].max()
    horizon = pd.Timedelta(days=prediction_days)
    cutoffs = pd.date_range(start + pd.Timedelta(days=observation_days), end - horizon, freq=f"{step_days}D", tz="UTC")
    rows: list[dict[str, object]] = []
    for cutoff in cutoffs:
        before = clean[(clean["timestamp"] > cutoff - pd.Timedelta(days=observation_days)) & (clean["timestamp"] <= cutoff)]
        label_end = cutoff + horizon
        after = clean[(clean["timestamp"] > cutoff) & (clean["timestamp"] <= label_end)]
        recent = before[before["timestamp"] > cutoff - pd.Timedelta(days=7)]
        if before.empty:
            continue
        users = before["user_id"].drop_duplicates().rename("user_id")
        frame = pd.DataFrame({"user_id": users.to_numpy()}).set_index("user_id")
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
        purchased = set(after.loc[after["event_type"] == "purchase", "user_id"])
        frame["label"] = frame.index.to_series().isin(purchased).astype(int)
        frame["cutoff"] = cutoff
        frame["label_end"] = label_end
        rows.extend(frame.reset_index().to_dict(orient="records"))
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("not enough calendar coverage for the requested windows")
    return result


def time_split(dataset: pd.DataFrame, train_ratio: float = 0.6, valid_ratio: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not (0 < train_ratio and 0 < valid_ratio and train_ratio + valid_ratio < 1):
        raise ValueError("train and validation ratios must be positive and sum to less than 1")
    ordered = dataset.sort_values("cutoff").reset_index(drop=True)
    # Non-windowed inputs (e.g. Amex click labels) use the event cutoff itself.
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
