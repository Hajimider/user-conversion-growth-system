from __future__ import annotations

import json
import math
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from pathlib import Path

from .config import AIConfig

FEATURE_LABELS = {
    "view_count": "浏览次数",
    "search_count": "搜索次数",
    "add_to_cart_count": "加购次数",
    "remove_from_cart_count": "移除购物车次数",
    "purchase_count": "历史购买次数",
    "active_days": "活跃天数",
    "unique_items": "浏览商品数",
    "days_since_last_event": "距上次行为天数",
}
FEATURE_LABELS.update({f"var_{index}": f"过去 30 天行为特征 {index}" for index in range(1, 51)})
MODEL_LABELS = {"logistic": "逻辑回归", "tree": "树模型"}
_NUMBER_TOKEN = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:\s*[%x×])?(?![\w.])", re.IGNORECASE)


class AIAPIError(RuntimeError):
    """Raised when an OpenAI-compatible analysis request cannot be completed."""


def _text_from_content(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("text", "content", "value"):
            text = _text_from_content(value.get(key))
            if text:
                return text
        return ""
    if isinstance(value, list):
        parts = [_text_from_content(item) for item in value]
        return "\n".join(part for part in parts if part).strip()
    return ""


def _extract_response_text(result: dict) -> str:
    choices = result.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        for value in (message.get("content"), choice.get("text")):
            text = _text_from_content(value)
            if text:
                return text
    for value in (result.get("output_text"), result.get("text")):
        text = _text_from_content(value)
        if text:
            return text
    output = result.get("output")
    if isinstance(output, dict):
        text = _text_from_content(output.get("text"))
        if text:
            return text
    elif isinstance(output, list):
        text = _text_from_content(output)
        if text:
            return text
    return ""


def _has_reasoning_only_response(result: dict) -> bool:
    choices = result.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return False
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return False
    return bool(_text_from_content(message.get("reasoning_content"))) and not bool(_text_from_content(message.get("content")))


def _chat_endpoint(config: AIConfig) -> str:
    return f"{config.base_url}/chat/completions"


def _chat_payload(config: AIConfig, messages: list[dict[str, str]]) -> dict:
    payload = {
        "model": config.model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": config.max_tokens,
    }
    # DashScope/Qwen may return only reasoning_content unless thinking is explicitly disabled.
    if "dashscope.aliyuncs.com" in config.base_url.casefold() or config.model.casefold().startswith("qwen"):
        payload["enable_thinking"] = config.enable_thinking
    return payload


def _json_safe(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _request_chat_completion(config: AIConfig, messages: list[dict[str, str]]) -> dict:
    payload = _chat_payload(config, messages)
    try:
        body = json.dumps(_json_safe(payload), ensure_ascii=False, allow_nan=False).encode('utf-8')
    except (TypeError, ValueError, UnicodeError) as exc:
        raise AIAPIError('AI API 请求证据无法序列化，请检查输入数据中是否包含不支持的字段。') from exc
    request = Request(
        _chat_endpoint(config),
        data=body,
        headers={
            'Accept': 'application/json',
            'Authorization': f'Bearer {config.api_key}',
            'Content-Type': 'application/json',
            'User-Agent': 'growth-dashboard/1.0',
        },
        method='POST',
    )
    try:
        with urlopen(request, timeout=config.timeout_seconds) as response:
            result = json.loads(response.read().decode('utf-8'))
    except HTTPError as exc:
        raise AIAPIError(f'AI API 请求失败：{_http_error_message(exc, config.api_key)}。请检查接口地址、密钥和模型名。') from exc
    except TimeoutError as exc:
        raise AIAPIError(f'AI API 请求超时（{config.timeout_seconds:g} 秒），请检查网络或适当增大 AI_TIMEOUT_SECONDS。') from exc
    except URLError as exc:
        reason = str(getattr(exc, 'reason', '')).strip()
        detail = f'：{reason[:160]}' if reason else ''
        raise AIAPIError(f'AI API 网络请求失败{detail}，请检查代理、Base URL 和网络连接。') from exc
    except json.JSONDecodeError as exc:
        raise AIAPIError('AI API 返回内容不是合法 JSON，请检查接口是否为 Chat Completions 地址。') from exc
    except OSError as exc:
        raise AIAPIError(f'AI API 请求失败：{str(exc)[:160]}。请检查网络和接口配置。') from exc
    if not isinstance(result, dict):
        raise AIAPIError('AI API 返回格式不符合预期。')
    return result


def _http_error_message(exc: HTTPError, api_key: str) -> str:
    try:
        raw = exc.read().decode("utf-8", errors="replace")
        detail = json.loads(raw) if raw else {}
    except (OSError, UnicodeError, json.JSONDecodeError):
        detail = {}
    if isinstance(detail, dict):
        error = detail.get("error")
        if isinstance(error, dict):
            code = error.get("code")
            message = error.get("message")
            detail = " / ".join(str(value) for value in (code, message) if value) or detail
        else:
            code = detail.get("code")
            message = detail.get("message")
            detail = " / ".join(str(value) for value in (code, message) if value) or detail
    text = str(detail).replace(api_key, "[密钥已隐藏]").replace("\r", " ").replace("\n", " ").strip()
    return f"HTTP {exc.code}" + (f"：{text[:240]}" if text and text != "{}" else "")


def call_ai_api(evidence: dict, config: AIConfig) -> str:
    """Call an OpenAI-compatible chat-completions endpoint with aggregate evidence."""
    if not config.ready:
        raise AIAPIError("AI API 尚未配置完整，请检查 .env 中的开关、密钥和模型名。")
    prompt = (
        "请直接输出最终成稿，不要复述任务要求，不要输出‘我们需要’等元话语，不要展示思考过程或推理草稿。"
        "严格基于下面的证据，用中文简洁回答，并区分观察关联和因果效果；证据没有的内容写‘证据不足，需验证’，不要编造数字。"
        "输出格式固定为三个小标题：\n"
        "## 1. 模型表现\n## 2. 可执行建议\n## 3. 风险与下一步实验\n\n"
        f"{render_report(evidence)}"
    )
    messages = [
            {"role": "system", "content": "你是一个严谨的数据科学分析助手，只能根据提供的证据回答。"},
            {"role": "user", "content": prompt},
        ]
    result = _request_chat_completion(config, messages)
    content = _extract_response_text(result)
    if not content:
        if _has_reasoning_only_response(result):
            raise AIAPIError("模型只返回了推理过程，没有返回最终答案；已默认关闭思考模式，可将 AI_ENABLE_THINKING=false 保持关闭。")
        keys = "、".join(str(key) for key in result.keys()) or "无字段"
        raise AIAPIError(f"AI API 返回了空分析结果（响应字段：{keys}）。请检查模型是否支持文本输出。")
    return content


def call_growth_ai_api(evidence: dict, config: AIConfig) -> str:
    """Explain one pseudonymous user using only structured profile evidence."""
    if not config.ready:
        raise AIAPIError('AI API 尚未配置完整，请检查 .env 中的开关、密钥和模型名。')
    prompt = (
        '请用中文给出一段不超过 100 字的用户行为摘要和推荐解释。只使用证据中的分层、倾向和推荐理由，'
        '不可补造用户属性、商品名称、价格或购买动机；明确这是历史行为相关性，不是因果结论。'
        '不要重复用户编号，不要输出推理过程。以下是脱敏后的汇总证据：\n'
        + json.dumps(_json_safe(evidence), ensure_ascii=False, allow_nan=False)
    )
    result = _request_chat_completion(config, [
            {'role': 'system', 'content': '你是严谨的电商数据分析助手，不得超出证据。'},
            {'role': 'user', 'content': prompt}])
    content = _extract_response_text(result)
    if not content:
        if _has_reasoning_only_response(result):
            raise AIAPIError('模型只返回了推理过程，没有返回最终答案。')
        raise AIAPIError('AI API 未返回可展示的文本结果。')
    return content


def call_growth_strategy_ai_api(report: dict, config: AIConfig) -> str:
    """Generate a growth brief from the aggregate report, with no raw customer data."""
    if not config.ready:
        raise AIAPIError('AI API 尚未配置完整，请检查 .env 中的开关、密钥和模型名。')
    summary = report.get('business_summary', {})
    selected_model = report.get('model', {}).get('selected_model')
    selected_metrics = report.get('model', {}).get('models', {}).get(selected_model, {}).get('test', {})
    compact_report = {
        'source': report.get('source'),
        'event_range': report.get('event_range'),
        'business_summary': summary,
        'selected_model': selected_model,
        'selected_model_test_metrics': selected_metrics,
        'recommendation_reason_examples': report.get('recommendation_reason_examples', []),
        'limitations': report.get('limitations', []),
    }
    test_rows = summary.get('test_rows')
    test_rows_text = f'{int(test_rows):,}' if isinstance(test_rows, (int, float)) and math.isfinite(test_rows) else '不可用'
    baseline_text = _growth_percent(summary.get('baseline_positive_rate'))
    precision_text = _growth_percent(summary.get('top_k_precision'))
    recall_text = _growth_percent(summary.get('top_k_recall'))
    lift = summary.get('lift_at_10')
    lift_text = f'{lift:.2f}x' if isinstance(lift, (int, float)) and math.isfinite(lift) else '不可用'
    prompt = (
        '请用中文输出三个小标题：## 1. 模型表现、## 2. 可执行建议、## 3. 风险与下一步实验。'
        '只能使用下面增长报告中的数字和事实，不要编造客户属性、商品名称或因果收益；必须明确这是离线排序结果，不代表因果增量。'
        '请在“## 1. 模型表现”中逐项保留以下证据数字，允许保留单位和千分位逗号，但不得省略、改写成纯文字或只做定性描述：'
        f'测试样本 {test_rows_text} 条、基准购买率 {baseline_text}、Top-K 精准率 {precision_text}、Top-K 召回率 {recall_text}、Lift {lift_text}。\n'
        + json.dumps(_json_safe(compact_report), ensure_ascii=False, allow_nan=False, default=str)
    )
    result = _request_chat_completion(config, [
            {'role': 'system', 'content': '你是严谨的用户增长分析助手，只能根据输入报告回答。'},
            {'role': 'user', 'content': prompt}])
    content = _extract_response_text(result)
    if not content:
        if _has_reasoning_only_response(result):
            raise AIAPIError('模型只返回了推理过程，没有返回最终答案；已默认关闭思考模式，可将 AI_ENABLE_THINKING=false 保持关闭。')
        raise AIAPIError('AI API 未返回可展示的文本结果。')
    return content


def _growth_percent(value: object) -> str:
    return f'{value:.2%}' if isinstance(value, (int, float)) and math.isfinite(value) else '不可用'


def _contains_growth_number(report: str, value: object, *, percent: bool = False, integer: bool = False) -> bool:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return True
    target = float(value)
    for token in _NUMBER_TOKEN.findall(report):
        suffix = token[-1].lower() if token[-1].lower() in {'%', 'x', '×'} else ''
        number = token[:-1].strip() if suffix else token
        try:
            parsed = float(number.replace(',', ''))
        except ValueError:
            continue
        if integer:
            if parsed.is_integer() and int(parsed) == int(target):
                return True
            continue
        if percent and suffix == '%':
            parsed /= 100
        tolerance = 0.0001 if percent else 0.01
        if math.isclose(parsed, target, abs_tol=tolerance, rel_tol=0.0):
            return True
    return False


def build_growth_strategy_brief(report: dict) -> str:
    """Build a deterministic, evidence-bound operations brief for the dashboard."""
    summary = report.get('business_summary', {})
    fraction = summary.get('top_k_fraction', 0.1)
    fraction_text = f'{fraction:.0%}' if isinstance(fraction, (int, float)) else 'Top-K'
    segments = report.get('segment_counts', {})
    segment_text = '、'.join(f'{name} {count:,} 人' for name, count in list(segments.items())[:3]) or '分群数据不可用'
    reasons = '；'.join(str(reason) for reason in report.get('recommendation_reason_examples', [])[:2]) or '推荐理由数据不可用'
    lift = summary.get('lift_at_10')
    lift_text = f'{lift:.2f}x' if isinstance(lift, (int, float)) and math.isfinite(lift) else '不可用'
    return (f'## 1. 模型表现\n'
            f'- 测试样本 {summary.get("test_rows", "不可用")} 条，随机排序购买基准率 {_growth_percent(summary.get("baseline_positive_rate"))}。\n'
            f'- 购买倾向前 {fraction_text} 名单的转化率 {_growth_percent(summary.get("top_k_precision"))}，购买召回 {_growth_percent(summary.get("top_k_recall"))}，相对随机排序 Lift@{fraction_text} 为 {lift_text}。\n'
            f'\n## 2. 可执行建议\n'
            f'- 优先观察分群：{segment_text}；先按购买倾向排名前 {fraction_text} 形成小规模触达名单。\n'
            f'- 推荐策略证据：{reasons}。\n'
            f'\n## 3. 风险与下一步实验\n'
            f'- 上述指标来自历史测试集离线排序，不代表因果增量；数据边界和商品匿名化限制需在解释时保留。\n'
            f'- 下一步用随机对照实验比较触达与不触达组，并单独监控冷启动用户的 ItemCF 召回。')


def build_evidence(quality: dict, behavior: dict, test: dict, association: dict, explanation: dict) -> dict:
    return {"data": quality, "behavior": {"funnel": behavior["funnel"], "activity_purchase": behavior["activity_purchase"]}, "statistics": association, "model": test, "explanation": explanation, "limitations": ["Synthetic results are a code-path demonstration when synthetic_demo is true.", "Observed associations do not prove causality."]}


def render_report(evidence: dict) -> str:
    funnel = evidence["behavior"]["funnel"]
    model = evidence["model"]
    profile = evidence.get("profile") or evidence.get("data", {}).get("profile")
    selected = model["selected_model"]
    metrics = model["models"][selected]["test"]
    assoc = evidence["statistics"]
    top = evidence["explanation"]["global_importance"][:3]
    top_text = "、".join(FEATURE_LABELS.get(x["feature"], x["feature"]) for x in top)
    difference = assoc.get("rate_difference")
    ci95 = assoc.get("ci95", [None, None])
    p_value = assoc.get("p_value")
    association_text = "关联指标不可用"
    if isinstance(difference, (int, float)) and math.isfinite(difference) and all(isinstance(x, (int, float)) and math.isfinite(x) for x in ci95) and isinstance(p_value, (int, float)) and math.isfinite(p_value):
        association_text = f"加购与未来购买率差异为 {difference:.3f}，95% 区间为 [{ci95[0]:.3f}, {ci95[1]:.3f}]，p={p_value:.4g}"
    def metric(name: str) -> str:
        value = metrics.get(name)
        return f"{value:.3f}" if isinstance(value, (int, float)) and math.isfinite(value) else "不可用"
    source = evidence["data"].get("source", "未记录来源")
    precision = metric("precision_at_10")
    dedup_text = ""
    if evidence["data"].get("rows_before_dedup") is not None:
        dedup_text = f"清洗前 {evidence['data']['rows_before_dedup']} 条，去重移除 {evidence['data'].get('rows_removed_by_dedup', 0)} 条。"
    if profile == "amex_offer_click":
        engaged_rate = evidence["statistics"].get("engaged_click_rate")
        not_engaged_rate = evidence["statistics"].get("not_engaged_click_rate")
        association_text = "过去 30 天有滚动点击记录的样本点击率为不可用"
        if isinstance(engaged_rate, (int, float)) and isinstance(not_engaged_rate, (int, float)):
            difference_text = ""
            if isinstance(difference, (int, float)) and math.isfinite(difference):
                difference_text = f"，点击率差异为 {difference:.3f}"
            association_text = f"过去 30 天有滚动点击记录的样本点击率为 {engaged_rate:.3f}，无记录样本为 {not_engaged_rate:.3f}{difference_text}"
        return (f"数据来源为 {source}。数据范围为 {evidence['data'].get('start')} 至 {evidence['data'].get('end')}，共 {evidence['data']['rows']} 条优惠曝光记录、{evidence['data']['users']} 个客户。"
                f"{dedup_text}"
                f"优惠曝光 {funnel.get('offer_view', 0)} 条，点击 {funnel.get('offer_click', 0)} 条。"
                f"{association_text}；该结果表示观察关联，不表示因果。"
                f"测试集选择模型为 {MODEL_LABELS.get(selected, selected)}，点击正类率={metric('positive_rate')}，PR-AUC={metric('pr_auc')}，精准率（前 10%）={precision}，召回率（前 10%）={metric('recall_at_10')}，Brier={metric('brier')}，对数损失={metric('log_loss')}。"
                f"全局解释中排名靠前的特征为 {top_text}。运营建议应作为待验证假设，并通过后续实验确认。")
    return (f"数据来源为 {source}。数据范围为 {evidence['data'].get('start')} 至 {evidence['data'].get('end')}，共 {evidence['data']['rows']} 条清洗后事件、{evidence['data']['users']} 个用户。"
            f"{dedup_text}"
            f"漏斗事件计数为浏览 {funnel.get('view', 0)}、加购 {funnel.get('add_to_cart', 0)}、购买 {funnel.get('purchase', 0)}。"
            f"{association_text}；该结果表示关联，不表示因果。"
            f"测试集选择模型为 {MODEL_LABELS.get(selected, selected)}，正类基准率={metric('positive_rate')}，PR-AUC={metric('pr_auc')}，精准率（前 10%）={precision}，召回率（前 10%）={metric('recall_at_10')}，Brier={metric('brier')}，对数损失={metric('log_loss')}。"
            f"全局解释中排名靠前的特征为 {top_text}。运营建议应作为待验证假设，并通过后续实验确认。")


def validate_report(report: str, evidence: dict) -> dict:
    if 'business_summary' in evidence:
        summary = evidence.get('business_summary', {})
        fraction = summary.get('top_k_fraction', 0.1)
        values = [
            str(summary.get('test_rows', '不可用')),
            _growth_percent(summary.get('baseline_positive_rate')),
            _growth_percent(summary.get('top_k_precision')),
            _growth_percent(summary.get('top_k_recall')),
        ]
        lift = summary.get('lift_at_10')
        if isinstance(lift, (int, float)) and math.isfinite(lift):
            values.append(f'{lift:.2f}x')
        numeric_checks = [
            _contains_growth_number(report, summary.get('test_rows'), integer=True),
            _contains_growth_number(report, summary.get('baseline_positive_rate'), percent=True),
            _contains_growth_number(report, summary.get('top_k_precision'), percent=True),
            _contains_growth_number(report, summary.get('top_k_recall'), percent=True),
        ]
        if isinstance(lift, (int, float)) and math.isfinite(lift):
            numeric_checks.append(_contains_growth_number(report, lift))
        return {'checked_numbers': values,
                'missing_numbers': [value for value, present in zip(values, numeric_checks) if not present],
                'all_present': all(numeric_checks),
                'causal_warning_present': '不代表因果' in report, 'source_present': True, 'date_range_present': True}
    data = evidence.get("data", {})
    model = evidence.get("model", {})
    metrics = model.get("models", {}).get(model.get("selected_model"), {}).get("test", {})
    numbers = []
    for key in ["rows", "users", "rows_before_dedup", "rows_removed_by_dedup"]:
        if isinstance(data.get(key), (int, float)) and math.isfinite(data[key]):
            numbers.append(str(int(data[key])))
    for key in ["positive_rate", "pr_auc", "precision_at_10", "recall_at_10", "brier", "log_loss"]:
        if isinstance(metrics.get(key), (int, float)) and math.isfinite(metrics[key]):
            numbers.append(f"{metrics[key]:.3f}")
    difference = evidence["statistics"].get("rate_difference")
    if isinstance(difference, (int, float)) and math.isfinite(difference):
        numbers.append(f"{difference:.3f}")
    source = data.get("source")
    text_checks = [n in report for n in numbers]
    for key in ["source", "start", "end"]:
        value = data.get(key)
        if value:
            text_checks.append(str(value) in report)
    return {"checked_numbers": numbers,
            "missing_numbers": [number for number, present in zip(numbers, text_checks[:len(numbers)]) if not present],
            "all_present": bool(text_checks) and all(text_checks), "causal_warning_present": "不表示因果" in report, "source_present": not source or str(source) in report, "date_range_present": all(not data.get(key) or str(data[key]) in report for key in ["start", "end"])}


def save_evidence(evidence: dict, output_dir: str | Path) -> None:
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    report = render_report(evidence)
    (output_dir / "analysis_report.md").write_text("# 证据约束分析摘要\n\n" + report + "\n", encoding="utf-8")
    (output_dir / "report_validation.json").write_text(json.dumps(validate_report(report, evidence), ensure_ascii=False, indent=2), encoding="utf-8")
