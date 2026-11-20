from __future__ import annotations

import pandas as pd
import pytest
from fastapi import HTTPException

import app.api as api
from app.api import UserFeatures, load_bundle, predict
from src.ai.assistant import render_report, validate_report
from src.data.pipeline import build_recsys_manifest, deduplicate_events, generate_synthetic_events, load_recsys_directory, normalize_events, parse_time_bound, quality_report
from src.features.windows import FEATURE_COLUMNS, FEATURE_VERSION, build_snapshot_dataset, time_split
from src.models.train import _top_k, train_models
from src.statistics.analysis import compare_add_to_cart, logistic_association


def test_normalize_and_quality_contract():
    raw = pd.DataFrame({"client_id": ["u1"], "timestamp": ["2025-01-01"], "event": ["product_buy"]})
    out = normalize_events(raw)
    assert list(out["event_type"]) == ["purchase"]
    report = quality_report(out, "unit", False)
    assert report["rows"] == 1
    assert report["duplicate_rate"] == 0
    assert "timestamp" in report["missing_rates"]


def test_bad_timestamp_is_rejected():
    raw = pd.DataFrame({"client_id": ["u1"], "timestamp": ["not-a-date"], "event": ["page_visit"]})
    with pytest.raises(ValueError, match="unparseable timestamps"):
        normalize_events(raw)


def test_recsys_directory_mapping(tmp_path):
    pd.DataFrame({"client_id": [1], "timestamp": ["2025-01-01 00:00:00"], "sku": [10]}).to_parquet(tmp_path / "product_buy.parquet")
    pd.DataFrame({"client_id": [1], "timestamp": ["2025-01-01 00:01:00"], "url": [20]}).to_parquet(tmp_path / "page_visit.parquet")
    events = load_recsys_directory(tmp_path)
    assert set(events["event_type"]) == {"purchase", "view"}
    assert events.loc[events["event_type"] == "view", "item_id"].isna().all()


def test_recsys_manifest_records_hash_and_schema(tmp_path):
    pd.DataFrame({"client_id": [1], "timestamp": ["2025-01-01"], "sku": [10]}).to_parquet(tmp_path / "product_buy.parquet")
    manifest = build_recsys_manifest(tmp_path)
    assert manifest["files"][0]["sha256"]
    assert manifest["files"][0]["rows"] == 1
    assert "client_id" in manifest["files"][0]["columns"]


def test_recsys_user_sampling_preserves_event_types(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    for name, frame in {
        "product_buy.parquet": pd.DataFrame({"client_id": [1, 2], "timestamp": ["2025-01-01", "2025-01-02"], "sku": [10, 20]}),
        "page_visit.parquet": pd.DataFrame({"client_id": [1, 2], "timestamp": ["2025-01-01", "2025-01-02"], "url": ["a", "b"]}),
        "search_query.parquet": pd.DataFrame({"client_id": [1, 2], "timestamp": ["2025-01-01", "2025-01-02"], "query": ["a", "b"]}),
    }.items():
        frame.to_parquet(root / name)
    events = load_recsys_directory(tmp_path, user_limit=1)
    assert {"purchase", "view", "search"}.issubset(set(events["event_type"]))
    assert events.attrs["recsys_sampling"]["candidate_users"] == 2
    assert events.attrs["recsys_sampling"]["sampling_seed"] == 2026


def test_recsys_sampling_uses_all_event_users(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    pd.DataFrame({"client_id": [1], "timestamp": ["2025-01-01"], "sku": [10]}).to_parquet(root / "product_buy.parquet")
    pd.DataFrame({"client_id": [2, 3], "timestamp": ["2025-01-01", "2025-01-01"], "url": ["a", "b"]}).to_parquet(root / "page_visit.parquet")
    events = load_recsys_directory(tmp_path, user_limit=2)
    assert events.attrs["recsys_sampling"]["candidate_users"] == 3
    assert events.attrs["recsys_sampling"]["selected_users"] == 2


def test_date_only_end_bound_includes_full_day(tmp_path):
    pd.DataFrame({"client_id": [1], "timestamp": ["2022-11-09 23:59:59"], "sku": [10]}).to_parquet(tmp_path / "product_buy.parquet")
    events = load_recsys_directory(tmp_path, start_time="2022-11-09", end_time="2022-11-09")
    assert len(events) == 1
    assert parse_time_bound("2022-11-09", end_inclusive=True) == pd.Timestamp("2022-11-09 23:59:59.999999")


def test_recsys_string_timestamp_filter_with_user_sampling(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    pd.DataFrame({"client_id": [1], "timestamp": ["2022-11-09 23:59:59"], "sku": [10]}).to_parquet(root / "product_buy.parquet")
    events = load_recsys_directory(tmp_path, user_limit=1, start_time="2022-11-09", end_time="2022-11-09")
    assert len(events) == 1


def test_deduplicate_events_tracks_exact_canonical_duplicates():
    events = normalize_events(pd.DataFrame({"client_id": [1, 1], "timestamp": ["2025-01-01", "2025-01-01"], "event": ["page_visit", "page_visit"]}))
    clean = deduplicate_events(events)
    assert len(events) == 2
    assert len(clean) == 1


def test_snapshot_windows_do_not_use_future_events():
    events = generate_synthetic_events(users=30, days=70)
    snapshots = build_snapshot_dataset(events)
    assert set(FEATURE_COLUMNS).issubset(snapshots.columns)
    assert snapshots[FEATURE_COLUMNS].notna().all().all()
    assert snapshots["cutoff"].min() >= events["timestamp"].min() + pd.Timedelta(days=30)
    assert snapshots["label_end"].max() <= events["timestamp"].max()
    train, valid, test = time_split(snapshots)
    assert train.cutoff.max() <= train.label_end.max() < valid.cutoff.min()
    assert valid.cutoff.max() <= valid.label_end.max() < test.cutoff.min()


def test_v2_features_use_only_events_at_or_before_cutoff():
    cutoff = pd.Timestamp('2022-01-31', tz='UTC')
    events = pd.DataFrame({
        'user_id': ['u1'] * 6,
        'timestamp': pd.to_datetime([
            '2022-01-01', '2022-01-25', '2022-01-30', '2022-01-31', '2022-02-01', '2022-02-07',
        ], utc=True),
        'event_type': ['remove_from_cart', 'view', 'add_to_cart', 'search', 'add_to_cart', 'purchase'],
        'item_id': [None, '2', '2', None, '3', '3'],
    })

    snapshot = build_snapshot_dataset(events).iloc[0]

    assert snapshot.cutoff == cutoff
    assert snapshot.view_count == 1
    assert snapshot.add_to_cart_count == 1
    assert snapshot.recent_7d_views == 1
    assert snapshot.recent_7d_add_to_cart == 1
    assert snapshot.recent_7d_remove_from_cart == 0
    assert snapshot.purchase_count == 0
    assert snapshot.label == 1
    assert FEATURE_VERSION == 'conversion_features_v2'


def test_time_split_excludes_label_end_equal_to_next_cutoff():
    dates = pd.date_range("2022-01-01", periods=10, freq="D", tz="UTC")
    snapshots = pd.DataFrame({"cutoff": dates, "label_end": dates + pd.Timedelta(days=1)})
    train, valid, test = time_split(snapshots)
    assert train.cutoff.tolist() == list(dates[:5])
    assert valid.cutoff.tolist() == [dates[6]]
    assert test.cutoff.tolist() == list(dates[8:])
    assert train.label_end.max() < valid.cutoff.min()
    assert valid.label_end.max() < test.cutoff.min()


def test_time_split_rejects_insufficient_isolated_windows():
    dates = pd.date_range("2022-01-01", periods=4, freq="D", tz="UTC")
    snapshots = pd.DataFrame({"cutoff": dates, "label_end": dates + pd.Timedelta(days=1)})
    with pytest.raises(ValueError, match="isolating prediction windows"):
        time_split(snapshots)


def test_statistics_return_auditable_values():
    snapshots = build_snapshot_dataset(generate_synthetic_events(users=40, days=80))
    association = compare_add_to_cart(snapshots)
    regression = logistic_association(snapshots)
    assert 0 <= association["p_value"] <= 1
    assert len(regression["features"]) == len(FEATURE_COLUMNS)
    assert all(len(row["ci95_or"]) == 2 for row in regression["features"])


def test_training_writes_models_and_metrics(tmp_path):
    snapshots = build_snapshot_dataset(generate_synthetic_events(users=50, days=120))
    result = train_models(snapshots, tmp_path / "models")
    assert result["selected_model"] in {"logistic", "tree"}
    assert (tmp_path / "models" / "metrics.json").exists()
    assert (tmp_path / "models" / f"{result['selected_model']}.joblib").exists()
    metrics = result["models"][result["selected_model"]]["test"]
    assert metrics["calibration_curve"]
    assert metrics["time_segments"]
    assert result["feature_version"] == "conversion_features_v2"
    assert result["artifacts"][result["selected_model"]]["model_fingerprint"]
    rolling = result["rolling_validation"]
    assert rolling["status"] == "completed"
    assert len(rolling["windows"]) == 3
    train_sizes = [window["training_rows"] for window in rolling["windows"]]
    assert train_sizes == sorted(train_sizes) and train_sizes[0] > 0
    for window in rolling["windows"]:
        assert window["evaluation_rows"] > 0
        assert pd.to_datetime(window["train_end"], utc=True) + pd.Timedelta(days=7) < pd.to_datetime(window["evaluation_start"], utc=True)
    assert pd.to_datetime(rolling["windows"][-1]["evaluation_end"], utc=True) < pd.to_datetime(result["split"]["test_start"], utc=True)
    assert "calibration" in logistic_association(snapshots)
    assert "vif" in logistic_association(snapshots)


def test_top_k_marks_no_positive_as_unavailable():
    assert _top_k(pd.Series([0, 0]), pd.Series([0.9, 0.1]).to_numpy()) == (None, None)


def test_api_feature_validation_and_input_bounds():
    with pytest.raises(Exception):
        UserFeatures(view_count=-1, search_count=0, add_to_cart_count=0, remove_from_cart_count=0, purchase_count=0, active_days=0, unique_items=0, days_since_last_event=0)


def test_api_missing_model_returns_503(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "MODEL_DIR", tmp_path)
    api.load_bundle.cache_clear()
    with pytest.raises(HTTPException) as error:
        predict(UserFeatures(view_count=0, search_count=0, add_to_cart_count=0, remove_from_cart_count=0, purchase_count=0, active_days=0, unique_items=0, days_since_last_event=0))
    assert error.value.status_code == 503
    api.load_bundle.cache_clear()


def test_api_rejects_feature_version_mismatch(monkeypatch):
    monkeypatch.setattr(api, "load_bundle", lambda: {"feature_columns": api.FEATURE_COLUMNS, "feature_version": "old", "model_name": "logistic"})
    with pytest.raises(HTTPException) as error:
        predict(UserFeatures(view_count=0, search_count=0, add_to_cart_count=0, remove_from_cart_count=0, purchase_count=0, active_days=0, unique_items=0, days_since_last_event=0))
    assert error.value.status_code == 500


def test_evidence_report_numbers_are_checked():
    evidence = {"data": {"rows": 1, "users": 1, "start": "a", "end": "b"}, "behavior": {"funnel": {"view": 1, "add_to_cart": 1, "purchase": 1}, "activity_purchase": []}, "statistics": {"rate_difference": 0.1, "ci95": [0.0, 0.2], "p_value": 0.5}, "model": {"selected_model": "tree", "models": {"tree": {"test": {"pr_auc": 0.2, "recall_at_10": 0.3, "brier": 0.1}}}}, "explanation": {"global_importance": [{"feature": "view_count", "importance": 1}]}}
    report = render_report(evidence)
    check = validate_report(report, evidence)
    assert check["all_present"] and check["causal_warning_present"]


def test_evidence_report_checks_source_and_date_range():
    evidence = {
        "data": {"source": "unit-source", "rows": 12, "users": 4, "start": "2025-01-01", "end": "2025-01-07"},
        "behavior": {"funnel": {"view": 10, "add_to_cart": 4, "purchase": 2}, "activity_purchase": []},
        "statistics": {"rate_difference": 0.1, "ci95": [0.0, 0.2], "p_value": 0.5},
        "model": {"selected_model": "tree", "models": {"tree": {"test": {"positive_rate": 0.2, "pr_auc": 0.2, "precision_at_10": 0.3, "recall_at_10": 0.3, "brier": 0.1, "log_loss": 0.4}}}},
        "explanation": {"global_importance": [{"feature": "view_count", "importance": 1}]},
    }
    check = validate_report(render_report(evidence), evidence)
    assert check["all_present"]
    assert check["source_present"] and check["date_range_present"]
