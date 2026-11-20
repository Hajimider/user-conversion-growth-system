from __future__ import annotations

import json
from unittest.mock import patch

from src.ai.assistant import AIAPIError, _extract_response_text, _http_error_message, call_ai_api, call_growth_strategy_ai_api
from src.ai.config import load_ai_config


def test_ai_config_reads_dotenv_without_exposing_key(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "AI_ENABLED=true\nAI_API_KEY=test-secret\nAI_BASE_URL=https://example.test/v1/\nAI_MODEL=test-model\nAI_TIMEOUT_SECONDS=12\nAI_MAX_TOKENS=512\n",
        encoding="utf-8",
    )

    config = load_ai_config(env_path)

    assert config.ready
    assert config.base_url == "https://example.test/v1"
    assert config.timeout_seconds == 12.0
    assert config.max_tokens == 512
    assert "test-secret" not in repr(config)


def test_ai_config_falls_back_to_offline_mode(tmp_path):
    config = load_ai_config(tmp_path / ".env")

    assert not config.enabled
    assert not config.ready


def test_ai_config_normalizes_chat_completions_url_and_reads_thinking_flag(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "AI_ENABLED=true\nAI_API_KEY=secret\nAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions\n"
        "AI_MODEL=qwen3.8-flash\nAI_ENABLE_THINKING=false\n",
        encoding="utf-8",
    )

    config = load_ai_config(env_path)

    assert config.ready
    assert config.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert config.enable_thinking is False


def test_call_ai_api_uses_chat_completions_payload(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text(
        "AI_ENABLED=true\nAI_API_KEY=secret\nAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1\n"
        "AI_MODEL=qwen3.8-flash\n",
        encoding="utf-8",
    )
    config = load_ai_config(env_path)

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "模型分析结果"}}]}).encode("utf-8")

    with patch("src.ai.assistant.urlopen", return_value=FakeResponse()) as mocked:
        result = call_ai_api(
            {
                "data": {"rows": 10, "users": 2, "source": "test", "start": "2023-01-01", "end": "2023-01-02"},
                "behavior": {"funnel": {"offer_view": 10, "offer_click": 1}, "activity_purchase": []},
                "statistics": {"rate_difference": 0.1},
                "model": {"selected_model": "tree", "models": {"tree": {"test": {"positive_rate": 0.1, "pr_auc": 0.2, "precision_at_10": 0.2, "recall_at_10": 0.3, "brier": 0.1, "log_loss": 0.2}}}},
                "explanation": {"global_importance": [{"feature": "var_1"}]},
            },
            config,
        )

    request = mocked.call_args.args[0]
    payload = json.loads(request.data.decode("utf-8"))
    assert result == "模型分析结果"
    assert request.full_url.endswith("/chat/completions")
    assert payload["model"] == "qwen3.8-flash"
    assert payload["enable_thinking"] is False
    assert payload["messages"][0]["role"] == "system"


def test_growth_strategy_prompt_requires_formatted_evidence_metrics(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text("AI_ENABLED=true\nAI_API_KEY=secret\nAI_MODEL=test-model\n", encoding="utf-8")
    config = load_ai_config(env_path)

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "模型分析结果"}}]}).encode("utf-8")

    report = {
        "business_summary": {
            "test_rows": 241300,
            "baseline_positive_rate": 0.004355,
            "top_k_precision": 0.0306,
            "top_k_recall": 0.7031,
            "lift_at_10": 7.03,
        }
    }
    with patch("src.ai.assistant.urlopen", return_value=FakeResponse()) as mocked:
        call_growth_strategy_ai_api(report, config)

    payload = json.loads(mocked.call_args.args[0].data.decode("utf-8"))
    prompt = payload["messages"][1]["content"]
    assert "测试样本 241,300 条、基准购买率 0.44%、Top-K 精准率 3.06%、Top-K 召回率 70.31%、Lift 7.03x" in prompt


def test_http_error_summary_is_actionable_without_leaking_api_key():
    from io import BytesIO
    from urllib.error import HTTPError

    error = HTTPError(
        "https://example.test/v1/chat/completions",
        401,
        "Unauthorized",
        hdrs=None,
        fp=BytesIO(b'{"code":"InvalidApiKey","message":"invalid key secret-value"}'),
    )

    message = _http_error_message(error, "secret-value")

    assert "HTTP 401" in message
    assert "InvalidApiKey" in message
    assert "secret-value" not in message


def test_response_text_ignores_reasoning_and_supports_content_parts():
    assert _extract_response_text({"choices": [{"message": {"content": [{"type": "text", "text": "分段结果"}]}}]}) == "分段结果"
    assert _extract_response_text({"choices": [{"message": {"content": None, "reasoning_content": "推理草稿"}}]}) == ""
    assert _extract_response_text({"output_text": "响应结果"}) == "响应结果"


def test_call_ai_api_does_not_expose_reasoning_as_final_answer(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text("AI_ENABLED=true\nAI_API_KEY=secret\nAI_MODEL=test-model\n", encoding="utf-8")
    config = load_ai_config(env_path)

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": None, "reasoning_content": "内部推理"}}]}).encode("utf-8")

    with patch("src.ai.assistant.urlopen", return_value=FakeResponse()):
        try:
            call_ai_api({"data": {"rows": 1, "users": 1}, "behavior": {"funnel": {}, "activity_purchase": []}, "statistics": {}, "model": {"selected_model": "tree", "models": {"tree": {"test": {}}}}, "explanation": {"global_importance": []}}, config)
        except AIAPIError as exc:
            assert "推理过程" in str(exc)
        else:
            raise AssertionError("expected reasoning-only response to fail")
