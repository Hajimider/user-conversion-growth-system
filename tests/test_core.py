from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dashboard import funnel_frame, segment_baseline
from src.ai.assistant import (
    _chat_payload,
    ai_available,
    interpret_customer_profile,
    interpret_report,
    static_summary,
)
from src.ai.config import AIConfig, load_ai_config
from src.features.windows import FEATURE_COLUMNS, build_scoring_snapshot, build_snapshot_dataset, time_split
from src.data.pipeline import normalize_events, quality_report
from src.experiments import build_ab_test_plan, two_proportion_sample_size
from src.growth import _retention_7d, _segment_latest
from src.models.train import explain_model
from src.sql_analysis import run_sql_analysis
from src.statistics.analysis import _vif_summary


def test_time_split_keeps_training_label_windows_before_validation():
    cutoffs = pd.date_range("2022-01-01", periods=10, freq="7D", tz="UTC")
    frame = pd.DataFrame({"cutoff": cutoffs, "label_end": cutoffs + pd.Timedelta(days=7), "label": 0})
    train, valid, test = time_split(frame)
    assert train.label_end.max() < valid.cutoff.min()
    assert valid.label_end.max() < test.cutoff.min()


def test_sql_analysis_returns_real_funnel_and_activity_rows():
    events = pd.DataFrame({
        "user_id": ["a", "a", "a", "a", "b", "b"],
        "timestamp": pd.to_datetime(["2022-01-01"] * 6, utc=True),
        "event_type": ["view", "search", "add_to_cart", "purchase", "view", "purchase"],
    })
    result = run_sql_analysis(events)
    assert result["engine"] == "sqlite3"
    assert [row["reached_users"] for row in result["funnel"]] == [2, 1, 1]
    assert result["activity_purchase"]


def test_vif_uses_intercept_and_omits_constant_from_features():
    x = np.linspace(-2, 2, 50)
    design = pd.DataFrame({"const": 1.0, "x": x, "z": np.sin(x)})
    result = _vif_summary(design)
    assert result["available"]
    assert {row["feature"] for row in result["features"]} == {"x", "z"}
    assert all(row["vif"] is not None and row["vif"] >= 1 for row in result["features"])


def test_rfm_segmenting_and_prediction_fields_are_supported():
    train = pd.DataFrame({"days_since_last_purchase_30d": [1, 2, 15, 20, 5, 8],
                          "rfm_frequency": [4, 3, 1, 1, 2, 2],
                          "price_bucket_preference": [1, 2, 2, 3, 1, 3]})
    latest = pd.DataFrame({"ever_purchase": [True, False], "view_count": [2, 3], "add_to_cart_count": [1, 0],
                           "rfm_frequency": [2, 0], "days_since_last_purchase_30d": [5.0, np.nan],
                           "price_bucket_preference": [2.0, np.nan], "purchase_probability_7d": [.8, .2]})
    result = _segment_latest(train, latest)
    assert result.user_segment.notna().all()
    assert result.purchase_probability_7d.tolist() == [.8, .2]


def test_ai_without_key_returns_static_metrics(monkeypatch):
    monkeypatch.setattr(
        "src.ai.assistant.load_ai_config",
        lambda: AIConfig(False, "openai_compatible", "", "https://example.test/v1", "", 30, 1600),
    )
    report = {"users": 5, "rows": 20, "business_summary": {"baseline_positive_rate": .1,
              "top_k_precision": .3, "lift_at_10": 3.0}, "model": {"selected_model": "logistic",
              "models": {"logistic": {"test": {"pr_auc": .2}}}}}
    assert not ai_available()
    assert "本地结构化摘要" in interpret_report(report)
    answer = interpret_report(report)
    assert 280 <= len(answer) <= 400
    assert not any(term in answer for term in ("【核心结论】", "【关键数据依据】", "抓手", "闭环", "赋能", "痛点", "值得注意的是", "综上所述", "总而言之"))
    assert "5 位用户" in static_summary(report)
    assert "30.00%" in static_summary(report)


def test_ai_preset_callbacks_select_without_requesting_generation(monkeypatch):
    import dashboard

    class SessionState(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

        def __setattr__(self, name, value):
            self[name] = value

    session_state = SessionState()
    monkeypatch.setattr(dashboard.st, "session_state", session_state)
    dashboard._request_ai_answer("漏斗哪里流失最多？")
    assert session_state.selected_ai_prompt == "漏斗哪里流失最多？"
    assert session_state.custom_ai_question == "漏斗哪里流失最多？"
    assert "ai_answer_request" not in session_state

    dashboard._request_customer_prompt("该客户为什么被归入当前触达优先级？", 0)
    assert session_state.selected_customer_prompt == "该客户为什么被归入当前触达优先级？"
    assert session_state.custom_customer_question_input_0 == "该客户为什么被归入当前触达优先级？"
    assert "ai_answer_request" not in session_state


def test_customer_question_is_forwarded_and_offline_answer_is_natural(monkeypatch):
    monkeypatch.setattr(
        "src.ai.assistant.load_ai_config",
        lambda: AIConfig(False, "openai_compatible", "", "https://example.test/v1", "", 30, 1600),
    )
    profile = {
        "user_segment": "高意向加购待转化", "recommendation_priority": "优先触达",
        "purchase_probability_7d": 0.72, "segment_baseline": 0.24,
        "view_count": 9, "add_to_cart_count": 3, "rfm_frequency": 1,
        "active_days": 5, "days_since_last_event": 1.5,
        "recent_7d_views": 4, "recent_7d_add_to_cart": 2,
    }
    answer = interpret_customer_profile(profile, "结合近期浏览与加购行为，下一步建议怎么触达？")
    assert "近期浏览与加购" in answer
    assert 280 <= len(answer) <= 400
    assert not any(term in answer for term in ("【核心结论】", "【关键数据依据】", "抓手", "闭环", "赋能", "痛点", "值得注意的是", "综上所述", "总而言之"))


def test_ai_payload_uses_requested_generation_settings():
    config = AIConfig(True, "openai_compatible", "key", "https://example.test/v1", "model", 30, 1600)
    payload = _chat_payload([], config)
    assert payload["temperature"] == 0.35
    assert payload["max_tokens"] == config.max_tokens
    thinking_config = AIConfig(True, "openai_compatible", "key", "https://dashscope.test/v1", "qwen-test", 30, 900, True)
    thinking_payload = _chat_payload([], thinking_config)
    assert thinking_payload["max_tokens"] == 900
    assert thinking_payload["enable_thinking"] is True


def test_time_window_feature_list_contains_recent_cart_signal():
    assert "recent_7d_add_to_cart" in FEATURE_COLUMNS
    assert "recent_7d_views" in FEATURE_COLUMNS


@pytest.mark.parametrize(
    ("gain", "split", "expected_calls", "expected_method", "expected_shares"),
    [([1, 3], [3, 1], ["gain"], "分裂增益占比", [0.75, 0.25]),
     ([0, 0], [1, 3], ["gain", "split"], "分裂次数占比", [0.75, 0.25]),
     ([0, 0], [0, 0], ["gain", "split"], "分裂次数占比", [0.0, 0.0])],
)
def test_explain_model_uses_lightgbm_native_importance(monkeypatch, gain, split, expected_calls, expected_method, expected_shares):
    monkeypatch.setitem(sys.modules, "shap", None)
    calls = []

    def feature_importance(*, importance_type):
        calls.append(importance_type)
        return {"gain": gain, "split": split}[importance_type]

    model = SimpleNamespace(booster_=SimpleNamespace(feature_importance=feature_importance))
    result = explain_model(model, ["特征甲", "特征乙"], "测试版本", "tree", "指纹")
    assert calls == expected_calls
    feature_order = ["特征乙", "特征甲"] if expected_shares[0] else ["特征甲", "特征乙"]
    assert result == {
        "method": f"LightGBM 特征重要性（{expected_method}）", "feature_version": "测试版本",
        "model_name": "tree", "model_fingerprint": "指纹",
        "global_importance": [{"feature": feature, "importance": share} for feature, share in zip(feature_order, expected_shares)],
    }


def test_explain_model_normalizes_absolute_standardized_logistic_coefficients():
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.steps[-1][1].coef_ = np.array([[-3.0, 1.0]])
    result = explain_model(model, ["特征甲", "特征乙"])
    assert result["method"] == "逻辑回归标准化系数绝对值占比"
    assert result["global_importance"] == [{"feature": "特征甲", "importance": 0.75}, {"feature": "特征乙", "importance": 0.25}]


def test_explain_model_supports_tree_feature_importances_and_histogram_split_gains():
    features = ["特征甲", "特征乙"]
    native = explain_model(SimpleNamespace(feature_importances_=[2.0, 3.0]), features)
    assert native["global_importance"] == [{"feature": "特征乙", "importance": 0.6}, {"feature": "特征甲", "importance": 0.4}]

    frame = pd.DataFrame({"特征甲": np.zeros(20), "特征乙": np.arange(20)})
    hist = HistGradientBoostingClassifier(max_iter=2, min_samples_leaf=2).fit(frame, frame["特征乙"] >= 10)
    result = explain_model(hist, features)
    assert result["method"] == "直方图梯度提升树特征重要性（分裂增益占比）"
    assert result["global_importance"] == [{"feature": "特征乙", "importance": 1.0}, {"feature": "特征甲", "importance": 0.0}]


def test_seven_day_retention_uses_same_user_activity_on_day_seven():
    events = pd.DataFrame({
        "user_id": ["a", "a", "b", "b", "c"],
        "timestamp": pd.to_datetime(["2022-01-01", "2022-01-08", "2022-01-01", "2022-01-09", "2022-01-02"], utc=True),
    })
    result = _retention_7d(events).set_index("cohort_date")
    assert result.loc[pd.Timestamp("2022-01-01", tz="UTC"), "cohort_users"] == 2
    assert result.loc[pd.Timestamp("2022-01-01", tz="UTC"), "retained_users_7d"] == 1
    assert result.loc[pd.Timestamp("2022-01-02", tz="UTC"), "retention_rate_7d"] == 0


def test_ai_config_supports_both_prefixes_and_environment_precedence(tmp_path, monkeypatch):
    for key in (
        "AI_API_KEY", "AI_BASE_URL", "AI_MODEL", "AI_ENABLED", "AI_PROVIDER",
        "AI_TIMEOUT_SECONDS", "AI_MAX_TOKENS", "AI_ENABLE_THINKING",
        "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("AI_ENABLED=true\nAI_API_KEY=file-secret\nAI_BASE_URL=https://example.test/v1\nAI_MODEL=qwen-test\n", encoding="utf-8")
    monkeypatch.setenv("AI_API_KEY", "environment-secret")
    monkeypatch.delenv("AI_ENABLED", raising=False)
    config = load_ai_config(env_file)
    assert config.ready
    assert config.api_key == "environment-secret"
    assert config.enable_thinking is False

    env_file.write_text("OPENAI_API_KEY=fallback-secret\nOPENAI_BASE_URL=https://example.test/v1\n", encoding="utf-8")
    monkeypatch.delenv("AI_API_KEY", raising=False)
    monkeypatch.delenv("AI_ENABLED", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = load_ai_config(env_file)
    assert config.ready
    assert config.model == "gpt-4o-mini"

    env_file.write_text("AI_ENABLED=false\nAI_API_KEY=not-used\n", encoding="utf-8")
    assert not load_ai_config(env_file).ready


def test_dashboard_app_pages_render_and_funnel_order_is_chinese():
    from streamlit.testing.v1 import AppTest

    app_path = str(__import__("pathlib").Path(__file__).parents[1] / "dashboard.py")
    app = AppTest.from_file(app_path, default_timeout=30).run()
    assert not app.exception
    for page in ["行为与留存", "建模与解释", "用户运营与 AI", "项目总览"]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
    report = __import__("json").loads((__import__("pathlib").Path(__file__).parents[1] / "reports" / "latest" / "growth_metrics.json").read_text(encoding="utf-8"))
    assert funnel_frame(report)["阶段"].astype(str).tolist() == ["浏览", "加购", "购买"]


def test_snapshot_dataset_and_future_scoring_contract():
    timestamps = pd.date_range("2022-01-01", periods=45, freq="D", tz="UTC")
    events = pd.DataFrame({
        "user_id": ["a", "b"] * len(timestamps),
        "timestamp": timestamps.repeat(2),
        "event_type": ["view", "add_to_cart"] * len(timestamps),
        "item_id": ["1", "2"] * len(timestamps),
    })
    catalog = pd.DataFrame({"sku": ["1", "2"], "price": [3, 9], "category": [10, 20]})
    snapshots = build_snapshot_dataset(events, catalog=catalog)
    scoring = build_scoring_snapshot(events, catalog=catalog)
    assert {"label", "unique_categories_30d", "mean_price_bucket_30d"}.issubset(snapshots)
    assert "label" not in scoring
    assert scoring.cutoff.max() == timestamps.max()
    assert scoring.unique_categories_30d.eq(1).all()


def test_pipeline_quality_contract_reports_normalized_events():
    raw = pd.DataFrame({
        "client_id": [1, 1, 2],
        "timestamp": ["2022-01-01", "2022-01-01", "2022-01-02"],
        "event_type": ["page_visit", "page_visit", "product_buy"],
        "sku": [10, 10, 20],
    })
    normalized = normalize_events(raw)
    report = quality_report(normalized, "test")
    assert normalized.event_type.tolist() == ["view", "view", "purchase"]
    assert report["duplicate_rows"] == 1
    assert report["unknown_event_rows"] == 0


def test_cluster_robust_logit_drops_exact_linear_collinearity():
    from src.statistics.analysis import logistic_association

    rng = np.random.default_rng(2026)
    users = np.repeat(np.arange(120), 3)
    frame = pd.DataFrame({name: rng.normal(size=len(users)) for name in FEATURE_COLUMNS})
    frame["net_add_to_cart"] = frame["add_to_cart_count"] - frame["remove_from_cart_count"]
    probability = 1 / (1 + np.exp(-(-2 + frame["add_to_cart_count"] * 0.3)))
    frame["label"] = rng.binomial(1, probability)
    frame["user_id"] = users
    frame["cutoff"] = pd.Timestamp("2022-01-01", tz="UTC")
    result = logistic_association(frame)
    assert result["cov_type"] == "cluster"
    assert result["n_clusters"] == 120
    assert result["dropped_collinear"] == ["net_add_to_cart"]
    assert all(item["feature"] != "net_add_to_cart" for item in result["features"])
    assert all(item["vif"] is not None for item in result["vif"]["features"])


def test_ab_plan_uses_observed_seven_day_baseline():
    sample = two_proportion_sample_size(0.02, 0.10)
    plan = build_ab_test_plan(0.02, test_rows=900, relative_lift=0.10)
    assert sample > 0
    assert plan["baseline_rate"] == 0.02
    assert plan["test_snapshot_count"] == 900
    assert plan["primary_metric"].startswith("意向处理")


def test_segment_baseline_uses_complete_customer_population():
    customers = pd.DataFrame({
        "user_segment": ["甲", "甲", "甲", "乙"],
        "purchase_probability_7d": [0.1, 0.3, 0.9, 0.2],
    })
    visible_preview = customers.iloc[:2]
    assert segment_baseline(customers, "甲") == pytest.approx(0.4333333333)
    assert segment_baseline(visible_preview, "甲") != segment_baseline(customers, "甲")
