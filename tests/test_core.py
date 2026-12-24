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

from dashboard import (
    _cart_association,
    funnel_frame,
    merged_activity_purchase_rate,
    rfm_summary,
    segment_baseline,
)
from src.ai.assistant import (
    _chat_payload,
    _global_evidence,
    ai_available,
    interpret_customer_profile,
    interpret_report,
    static_summary,
)
from src.ai.config import AIConfig, load_ai_config
from src.features.windows import FEATURE_COLUMNS, build_scoring_snapshot, build_snapshot_dataset, time_split
from src.data.pipeline import normalize_events, quality_report
from src.experiments import build_ab_test_plan, two_proportion_sample_size
from src.growth import _build_behavior_cache, _retention_7d, _segment_latest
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
        "user_id": ["a", "a", "a", "a", "b", "b", "c", "c"],
        "timestamp": pd.to_datetime([
            "2022-01-01 00:00:00", "2022-01-01 00:01:00", "2022-01-01 00:02:00", "2022-01-01 00:03:00",
            "2022-01-01 00:00:00", "2022-01-01 00:02:00", "2022-01-01 00:00:00", "2022-01-01 00:01:00",
        ], utc=True),
        "event_type": ["view", "search", "add_to_cart", "purchase", "view", "purchase", "add_to_cart", "view"],
    })
    result = run_sql_analysis(events)
    assert result["engine"] == "postgresql"
    assert result["rows"] == 8
    assert [row["reached_users"] for row in result["funnel"]] == [3, 1, 1]
    assert result["funnel"][1]["reached_users"] == 1  # c 先加购后浏览，不得进入 view → add_to_cart
    assert result["behavior_uv"] == [
        {"event_type": "add_to_cart", "unique_users": 2},
        {"event_type": "purchase", "unique_users": 2},
        {"event_type": "remove_from_cart", "unique_users": 0},
        {"event_type": "search", "unique_users": 1},
        {"event_type": "view", "unique_users": 3},
    ]
    assert result["daily_trend"] == [
        {
            "event_date": "2022-01-01",
            "views": 3,
            "searches": 1,
            "carts": 2,
            "removes": 0,
            "purchases": 2,
            "active_users": 3,
        }
    ]
    assert result["activity_purchase"] == [
        {"activity_order": 1, "activity_group": "low", "users": 1, "buyers": 1, "purchase_rate": 1.0},
        {"activity_order": 2, "activity_group": "medium", "users": 2, "buyers": 1, "purchase_rate": 0.5},
    ]


def test_sql_analysis_requires_database_url_and_reads_dotenv(tmp_path, monkeypatch):
    from src.sql_analysis import _resolve_database_url

    env_file = tmp_path / ".env"
    monkeypatch.setattr("src.sql_analysis.ENV_FILE", env_file)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    sample = pd.DataFrame({
        "user_id": ["u1"],
        "timestamp": pd.to_datetime(["2022-01-01 00:00:00"], utc=True),
        "event_type": ["view"],
    })
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        run_sql_analysis(sample)

    env_file.write_text("DATABASE_URL=postgresql://user:placeholder@127.0.0.1:5432/demo_db\n", encoding="utf-8")
    assert _resolve_database_url() == "postgresql://user:placeholder@127.0.0.1:5432/demo_db"

    monkeypatch.setenv("DATABASE_URL", "postgresql://user:override@127.0.0.1:5432/env_db")
    assert _resolve_database_url() == "postgresql://user:override@127.0.0.1:5432/env_db"


def test_behavior_transitions_exclude_same_second_and_over_day_pairs():
    events = pd.DataFrame({
        "user_id": ["u"] * 6,
        "timestamp": pd.to_datetime([
            "2022-01-01 00:00:00", "2022-01-01 00:00:00", "2022-01-01 00:01:00",
            "2022-01-01 01:00:00", "2022-01-03 00:00:00", "2022-01-03 00:01:00",
        ], utc=True),
        "event_type": ["view", "search", "add_to_cart", "purchase", "view", "purchase"],
    })
    _, paths = _build_behavior_cache(events)
    assert paths.attrs["excluded_same_second_pairs"] == 1
    assert paths.attrs["excluded_over_gap_pairs"] == 1
    assert "浏览 → 搜索" not in set(paths.path)
    assert "浏览 → 购买" in set(paths.path)


def test_global_evidence_labels_new_features_and_none_activity():
    report = {
        "behavior_details": {"activity_purchase": [{"activity_group": "none", "count": 2, "mean": 1.0}]},
        "statistics": {"features": [{"feature": "mean_price_bucket_30d"}], "vif": {"features": [{"feature": "unique_categories_30d"}]}},
        "model": {"explanation": {"global_importance": [{"feature": "max_price_bucket_30d", "importance": 1.0}]}},
    }
    evidence = _global_evidence(report)
    assert evidence["活跃层级购买率"][0]["活跃层级"] == "无前置交互直接购买"
    labels = {row["特征"] for row in evidence["调整后 OR"] + evidence["共线性诊断"] + evidence["全局特征重要性"]}
    assert labels == {"近 30 日平均价格桶", "近 30 日最高价格桶", "近 30 日去重品类数"}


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


def test_merged_activity_purchase_rate_uses_user_weights():
    activity = pd.DataFrame([
        {"activity_group": "low", "count": 62258, "buyers": 76, "mean": 76 / 62258},
        {"activity_group": "medium", "count": 46310, "buyers": 213, "mean": 213 / 46310},
        {"activity_group": "high", "count": 35938, "buyers": 3815, "mean": 3815 / 35938},
    ])
    weighted = merged_activity_purchase_rate(activity)
    assert weighted == pytest.approx(4104 / 144506)
    unweighted = activity["mean"].mean()
    assert weighted != pytest.approx(unweighted)

    fallback = activity[["count", "mean"]].rename(columns={"count": "人数", "mean": "购买率"})
    assert merged_activity_purchase_rate(fallback) == pytest.approx(4104 / 144506)
    assert merged_activity_purchase_rate(pd.DataFrame()) == 0.0
    assert merged_activity_purchase_rate(pd.DataFrame({"count": [0], "buyers": [0]})) == 0.0


def test_cart_association_fallback_uses_only_train_split(monkeypatch):
    import dashboard

    cutoffs = pd.date_range("2022-01-01", periods=10, freq="7D", tz="UTC")
    rows = []
    for index, cutoff in enumerate(cutoffs):
        if index < 5:
            # 训练期：8 位用户，其中 4 位加购（2 买）、4 位未加购（1 买）
            for uid in range(8):
                rows.append({
                    "user_id": f"train_{uid}",
                    "cutoff": cutoff,
                    "label_end": cutoff + pd.Timedelta(days=7),
                    "add_to_cart_count": 1 if uid < 4 else 0,
                    "label": 1 if uid in (0, 1, 4) else 0,
                })
        else:
            # 验证/测试期：混入大量反向标签用户，若发生泄漏结果会明显偏离
            for uid in range(40):
                rows.append({
                    "user_id": f"future_{index}_{uid}",
                    "cutoff": cutoff,
                    "label_end": cutoff + pd.Timedelta(days=7),
                    "add_to_cart_count": 1 if uid < 20 else 0,
                    "label": 0 if uid < 20 else 1,
                })
    snapshots = pd.DataFrame(rows)
    monkeypatch.setattr(dashboard, "read_table", lambda *_args, **_kwargs: snapshots)
    result = _cart_association.__wrapped__(None)
    assert result["n"] == 8
    assert result["add_to_cart_n"] == 4
    assert result["no_add_to_cart_n"] == 4
    assert result["add_to_cart_rate"] == pytest.approx(0.5)
    assert result["no_add_to_cart_rate"] == pytest.approx(0.25)

    monkeypatch.setattr(dashboard, "read_table", lambda *_args, **_kwargs: pd.DataFrame())
    assert _cart_association.__wrapped__(None) == {}


def test_global_ai_custom_question_is_preserved_on_generate(monkeypatch):
    import json
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    captured = []

    def fake_request(messages, _config):
        captured.append(json.loads(messages[-1]["content"])["question"])
        return "测试回答：自定义问题已原样传给模型，没有被预设默认文案覆盖。"

    monkeypatch.setattr(
        "src.ai.assistant.load_ai_config",
        lambda: AIConfig(True, "openai_compatible", "test-key", "https://example.test/v1", "mock-model", 10, 800),
    )
    monkeypatch.setattr("src.ai.assistant._request", fake_request)

    app_path = str(Path(__file__).parents[1] / "dashboard.py")
    app = AppTest.from_file(app_path, default_timeout=30).run()
    app.sidebar.radio[0].set_value("用户运营与 AI").run()
    assert not app.exception

    custom_question = "如果只给高意向加购分层发提醒，实验样本该怎么控量？"
    question_box = next(item for item in app.text_input if item.key == "custom_ai_question")
    question_box.set_value(custom_question).run()
    generate_btn = next(item for item in app.button if item.label == "生成 AI 运营解读")
    generate_btn.click().run()

    assert not app.exception
    updated_box = next(item for item in app.text_input if item.key == "custom_ai_question")
    assert updated_box.value == custom_question
    assert captured == [custom_question]

    # 点击预设按钮仍可正常切换输入框内容，但不会自动触发生成
    preset_btn = next(item for item in app.button if item.key == "ai_prompt_1")
    preset_btn.click().run()
    assert not app.exception
    assert next(item for item in app.text_input if item.key == "custom_ai_question").value == preset_btn.label
    assert len(captured) == 1


def test_empty_customers_safe_in_rfm_summary_and_main(monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    expected_cols = ["用户分层", "人数", "占比", "标注", "客群类型"]
    assert list(rfm_summary(pd.DataFrame()).columns) == expected_cols
    assert list(rfm_summary(pd.DataFrame(columns=["user_segment"])).columns) == expected_cols
    assert rfm_summary(pd.DataFrame()).empty

    real_read_parquet = pd.read_parquet

    def fake_read_parquet(path, *args, **kwargs):
        if Path(path).name == "customers.parquet":
            return pd.DataFrame()
        return real_read_parquet(path, *args, **kwargs)

    def _run_main_with_empty_customers():
        import streamlit as st

        import dashboard

        st.cache_data.clear()
        dashboard.main()

    monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)
    app = AppTest.from_function(_run_main_with_empty_customers, default_timeout=30).run()
    assert not app.exception
    assert any("没有客户分层数据" in item.value for item in app.info)
    app.sidebar.radio[0].set_value("用户运营与 AI").run()
    assert not app.exception
    assert any("没有客户数据" in item.value for item in app.info)
    # 在空客户表上切换非默认优先级和输入搜索词也不崩溃
    priority_box = next(item for item in app.selectbox if item.label == "触达优先级")
    priority_box.set_value("优先触达").run()
    search_box = next(item for item in app.text_input if item.label == "搜索客户编号")
    search_box.set_value("abc").run()
    assert not app.exception
    assert any("没有客户数据" in item.value for item in app.info)


def test_render_model_handles_zero_pos_rate_none_precision_and_missing_vif():
    from streamlit.testing.v1 import AppTest

    def _run_model_page():
        import dashboard

        report = {
            "model": {
                "selected_model": "tree",
                "split": {"train_rows": 100, "valid_rows": 30, "test_rows": 20},
                "models": {
                    "tree": {
                        "validation": {"pr_auc": None},
                        "test": {
                            "positive_rate": 0.0,
                            "precision_at_10": None,
                            "recall_at_10": None,
                            "roc_auc": None,
                            "pr_auc": 0.0,
                            "brier": 0.0,
                            "calibration_curve": [],
                            "time_segments": [],
                        },
                    },
                    "logistic": {
                        "validation": {"pr_auc": 0.1},
                        "test": {
                            "positive_rate": None,
                            "precision_at_10": 0.05,
                            "recall_at_10": 0.5,
                            "roc_auc": 0.7,
                            "pr_auc": 0.1,
                            "brier": 0.02,
                        },
                    },
                },
                "explanation": {"method": "LightGBM 特征重要性（分裂增益占比）", "global_importance": []},
            },
            "statistics": {
                "dropped_collinear": ["net_add_to_cart"],
                "vif": {
                    "features": [
                        {"feature": "mean_price_bucket_30d", "vif": 12.34},
                        {"feature": "remove_from_cart_count", "vif": None},
                    ]
                },
                "features": [
                    {"feature": "mean_price_bucket_30d", "odds_ratio": 1.2, "ci95_or": [1.0, 1.5]},
                    {"feature": "view_count", "odds_ratio": 0.9, "ci95_or": None},
                    {"feature": "remove_from_cart_count", "odds_ratio": 2.0, "ci95_or": [1e-9, 1e9]},
                ],
            },
        }
        dashboard.render_model(report)

    app = AppTest.from_function(_run_model_page, default_timeout=30).run()
    assert not app.exception
    assert len(app.dataframe) == 2


def test_render_behavior_paths_displays_dynamic_transition_rule():
    from streamlit.testing.v1 import AppTest

    def _run_paths_card():
        import dashboard

        behavior = {
            "transition_rule": "自定义口径：0 < delta_seconds <= 3600",
            "excluded_same_second_pairs": 1234,
            "excluded_over_gap_pairs": 5678,
        }
        dashboard.render_behavior_paths(behavior)

    app = AppTest.from_function(_run_paths_card, default_timeout=30).run()
    assert not app.exception
    captions = " ".join(c.value for c in app.caption)
    assert "自定义口径：0 < delta_seconds <= 3600" in captions
    assert "1,234" in captions
    assert "5,678" in captions


def test_dashboard_exports_strategy_columns_and_drops_dead_helper():
    from pathlib import Path

    import dashboard

    assert not hasattr(dashboard, "filtered_customer_top50")
    for col in ("propensity_band", "recommended_action", "frequency_cap_note"):
        assert col in dashboard.CUSTOMER_LABELS

    customers = pd.read_parquet(Path(__file__).parents[1] / "reports" / "latest" / "customers.parquet")
    export_columns = [name for name in dashboard.CUSTOMER_LABELS if name in customers]
    for col in ("propensity_band", "recommended_action", "frequency_cap_note"):
        assert col in export_columns
    export = customers[export_columns].rename(columns=dashboard.CUSTOMER_LABELS)
    csv_header = export.head(2).to_csv(index=False).splitlines()[0]
    for label in ("购买倾向分位带", "建议动作", "频控提示"):
        assert label in csv_header
    assert "user_id" not in export.columns


def test_data_quality_and_ab_plan_cards_render_in_dashboard():
    from streamlit.testing.v1 import AppTest

    def _run_cards():
        import json

        import dashboard

        quality = json.loads((dashboard.REPORT_DIR / "data_quality.json").read_text(encoding="utf-8"))
        ab_plan = json.loads((dashboard.REPORT_DIR / "ab_test_plan.json").read_text(encoding="utf-8"))
        dashboard.render_data_quality_card({})
        dashboard.render_ab_plan_card({})
        dashboard.render_data_quality_card(quality)
        dashboard.render_ab_plan_card(ab_plan)

    app = AppTest.from_function(_run_cards, default_timeout=30).run()
    assert not app.exception
    rendered = " ".join(m.value for m in app.markdown) + " " + " ".join(c.value for c in app.caption)
    for token in ("175,637,473", "191,860", "385,191", "770,382"):
        assert token in rendered


def test_behavior_and_model_pages_reflect_latest_p1_disclosures():
    from streamlit.testing.v1 import AppTest

    app_path = str(__import__("pathlib").Path(__file__).parents[1] / "dashboard.py")
    app = AppTest.from_file(app_path, default_timeout=30).run()
    assert not app.exception

    # 行为与留存页：完整自然周 + D7 加权/日均与左删失说明
    app.sidebar.radio[0].set_value("行为与留存").run()
    assert not app.exception
    behavior_text = " ".join(m.value for m in app.markdown) + " " + " ".join(c.value for c in app.caption)
    assert "19 个完整自然周" in behavior_text
    assert "2022-06-20" in behavior_text
    assert "2.29%" in behavior_text
    assert "2.25%" in behavior_text
    assert "左删失" in behavior_text

    # 建模与解释页：主选模型动态标题 + 无裸露 net_add_to_cart + 早停隔离说明
    app.sidebar.radio[0].set_value("建模与解释").run()
    assert not app.exception
    model_text = " ".join(m.value for m in app.markdown) + " " + " ".join(c.value for c in app.caption)
    assert "逻辑回归特征重要性 Top-12" in model_text
    assert "net_add_to_cart" not in model_text
    assert "13.88" in model_text
    assert "早停隔离" in model_text
