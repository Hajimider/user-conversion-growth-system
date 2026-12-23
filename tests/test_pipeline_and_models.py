import numpy as np
import pandas as pd

from src.features.windows import FEATURE_COLUMNS, build_scoring_snapshot
from src.growth import _assign_contact_strategy, _build_behavior_cache, _segment_latest
from src.models.train import train_models


def _model_frame(seed=2026):
    rng = np.random.default_rng(seed)
    rows = []
    for cutoff_index in range(6):
        cutoff = pd.Timestamp("2022-01-01", tz="UTC") + pd.Timedelta(days=7 * cutoff_index)
        for user_index in range(24):
            row = {feature: float(abs(rng.normal())) for feature in FEATURE_COLUMNS}
            row.update({
                "user_id": f"u{user_index}",
                "cutoff": cutoff,
                "label_end": cutoff + pd.Timedelta(days=7),
                "label": int((user_index + cutoff_index) % 5 == 0),
            })
            row["mean_price_bucket_30d"] = np.nan if user_index % 4 == 0 else float(user_index % 4)
            row["max_price_bucket_30d"] = np.nan if user_index % 4 == 0 else float(user_index % 4)
            rows.append(row)
    return pd.DataFrame(rows)


def test_price_bucket_keeps_true_zero_and_missing_nan():
    events = pd.DataFrame({
        "user_id": ["u0", "u1"],
        "timestamp": pd.to_datetime(["2022-01-30", "2022-01-30"], utc=True),
        "event_type": ["view", "view"],
        "item_id": ["sku-zero", "missing"],
    })
    catalog = pd.DataFrame({"sku": ["sku-zero"], "price": [0.0], "category": ["a"]})
    result = build_scoring_snapshot(events, cutoff=pd.Timestamp("2022-01-31", tz="UTC"), catalog=catalog)
    values = result.set_index("user_id")
    assert values.loc["u0", "mean_price_bucket_30d"] == 0.0
    assert pd.isna(values.loc["u1", "mean_price_bucket_30d"])


def test_train_models_uses_training_tail_for_early_stopping(tmp_path):
    frame = _model_frame()
    cutoffs = sorted(frame.cutoff.unique())
    train = frame[frame.cutoff.isin(cutoffs[:4])].copy()
    valid = frame[frame.cutoff.eq(cutoffs[4])].copy()
    test = frame[frame.cutoff.eq(cutoffs[5])].copy()
    result = train_models((train, valid, test), tmp_path)
    assert result["early_stopping"]["used"] is True
    assert result["early_stopping"]["valid_used_for_early_stopping"] is False
    assert result["early_stopping"]["fit_rows"] + result["early_stopping"]["early_stop_rows"] == len(train)
    assert result["split"]["valid_rows"] == len(valid)
    assert train["mean_price_bucket_30d"].isna().sum() > 0


def test_weekly_behavior_trend_excludes_partial_calendar_weeks():
    dates = pd.date_range("2022-06-23", "2022-07-10", freq="D", tz="UTC")
    events = pd.DataFrame({"user_id": ["u"] * len(dates), "timestamp": dates, "event_type": ["add_to_cart"] * len(dates)})
    trend, _ = _build_behavior_cache(events)
    assert trend["week"].nunique() == 2
    assert trend.attrs["complete_week_count"] == 2
    assert len(trend.attrs["excluded_incomplete_weeks"]) == 1


def test_rfm_intent_layer_and_contact_strategy_are_consistent():
    train = pd.DataFrame({"user_id": ["u0"] * 2, "cutoff": pd.to_datetime(["2022-01-01", "2022-01-08"], utc=True),
                          "days_since_last_purchase_30d": [2, 2], "rfm_frequency": [5, 5], "price_bucket_preference": [1, 1]})
    latest = pd.DataFrame({"user_id": ["u0", "u1"], "ever_purchase": [True, False], "view_count": [3, 3],
                           "add_to_cart_count": [1, 1], "rfm_frequency": [0, 0],
                           "days_since_last_purchase_30d": [20.0, np.nan], "price_bucket_preference": [1.0, np.nan],
                           "purchase_probability_7d": [0.8, 0.2], "customer_id": ["A", "B"]})
    segmented = _segment_latest(train, latest)
    assert segmented.loc[segmented.user_id.eq("u0"), "user_segment"].item() == "高意向加购待转化"
    strategy = _assign_contact_strategy(segmented)
    assert strategy["recommended_action"].notna().all()
    assert strategy["frequency_cap_note"].notna().all()
    assert strategy.iloc[0]["propensity_band"] == "其后 40%"

