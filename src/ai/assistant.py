from __future__ import annotations

import json
from itertools import pairwise
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.ai.config import AIConfig, load_ai_config

EVENT_NAMES = {"view": "浏览", "search": "搜索", "add_to_cart": "加购", "remove_from_cart": "移出购物车", "purchase": "购买"}
FEATURE_NAMES = {
    "view_count": "近 30 日浏览次数", "search_count": "近 30 日搜索次数", "add_to_cart_count": "近 30 日加购次数",
    "remove_from_cart_count": "近 30 日移出购物车次数", "purchase_count": "近 30 日购买次数", "active_days": "近 30 日活跃天数",
    "unique_items": "近 30 日去重商品数", "days_since_last_event": "距最近交互天数", "recent_7d_views": "近 7 日浏览次数",
    "recent_7d_searches": "近 7 日搜索次数", "recent_7d_add_to_cart": "近 7 日加购次数", "recent_7d_remove_from_cart": "近 7 日移出购物车次数",
    "recent_7d_purchases": "近 7 日购买次数", "recent_7d_activity_ratio": "近 7 日活跃占比", "cart_to_view_ratio": "加购/浏览比率",
    "purchase_to_view_ratio": "购买/浏览比率", "net_add_to_cart": "净加购次数（加购−移出）",
    "mean_price_bucket_30d": "近 30 日平均价格桶",
    "max_price_bucket_30d": "近 30 日最高价格桶",
    "unique_categories_30d": "近 30 日去重品类数",
}


def _rate(value: object) -> str:
    return f"{value:.2%}" if isinstance(value, (int, float)) else "暂无"


def _number(value: object) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else "暂无"


def ai_available() -> bool:
    return load_ai_config().ready


def _global_evidence(report: dict) -> dict:
    business = report.get("business_summary", {})
    model = report.get("model", {})
    models = model.get("models", {})
    selected = model.get("selected_model", "tree")
    funnel = report.get("sql", {}).get("funnel", [])
    statistics = report.get("statistics", {})
    importance = model.get("explanation", {}).get("global_importance", [])
    behavior = report.get("behavior_details", {})
    activity = [{"活跃层级": {"none": "无前置交互直接购买", "low": "低活跃", "medium": "中活跃", "high": "高活跃"}.get(row.get("activity_group"), "其他"),
                 "人数": row.get("count"), "购买率": row.get("mean")} for row in behavior.get("activity_purchase", [])]
    metrics = {}
    for name, values in models.items():
        metrics[{"logistic": "逻辑回归", "tree": "LightGBM"}.get(name, "其他模型")] = {
            {"validation": "验证集", "test": "测试集"}[split]: {
                label: values.get(split, {}).get(key) for key, label in (
                    ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("precision_at_10", "前 10% 精确率"),
                    ("recall_at_10", "前 10% 召回率"), ("brier", "Brier"))
            } for split in ("validation", "test") if values.get(split)
        }
    odds = [{"特征": FEATURE_NAMES.get(row.get("feature"), "其他特征"), "OR": row.get("odds_ratio"), "OR 95% 区间": row.get("ci95_or")}
            for row in statistics.get("features", [])]
    vifs = [{"特征": FEATURE_NAMES.get(row.get("feature"), "其他特征"), "VIF": row.get("vif")}
            for row in statistics.get("vif", {}).get("features", [])]
    importance_rows = [{"特征": FEATURE_NAMES.get(row.get("feature"), "其他特征"), "重要性": row.get("importance")} for row in importance[:12]]
    retention = report.get("retention_summary")
    if isinstance(retention, dict):
        retention_weighted = retention.get("d7_weighted_rate")
        retention_unweighted = retention.get("d7_unweighted_daily_mean")
    else:
        retention_weighted = retention
        retention_unweighted = retention
    return {
        "样本": {"用户数": report.get("users"), "事件数": report.get("rows"), "时间范围": report.get("event_range")},
        "顺序漏斗": [{"阶段": EVENT_NAMES.get(row.get("event_type"), "其他"), "到达用户数": row.get("reached_users")} for row in funnel],
        "排序表现": {"基准购买率": business.get("baseline_positive_rate"), "前 10% 精确率": business.get("top_k_precision"),
                   "前 10% 召回率": business.get("top_k_recall"), "提升倍数": business.get("lift_at_10")},
        "分层人数": report.get("segment_counts", {}), "活跃层级购买率": activity,
        "D7 加权活跃留存率": retention_weighted,
        "D7 日均活跃留存率": retention_unweighted,
        "加购关联检验": {"卡方统计量": report.get("cart_association", {}).get("chi2"), "p 值": report.get("cart_association", {}).get("p_value")},
        "选定模型": {"logistic": "逻辑回归", "tree": "LightGBM"}.get(selected, "其他模型"),
        "模型对比": metrics,
        "调整后 OR": odds, "共线性诊断": vifs,
        "全局特征重要性": importance_rows, "评估边界": "历史样本离线观察性评估，不代表触达干预的因果增量。",
    }


def static_summary(report: dict) -> str:
    evidence = _global_evidence(report)
    funnel = evidence["顺序漏斗"]
    if funnel:
        biggest = max(pairwise(funnel), key=lambda pair: (pair[0].get("到达用户数", 0) - pair[1].get("到达用户数", 0)), default=None)
        drop = f"从{biggest[0].get('阶段', '其他')}到{biggest[1].get('阶段', '其他')}" if biggest else ""
    else:
        drop = ""
    business = evidence["排序表现"]
    return (f"样本包含 {report.get('users', 0):,} 位用户、{report.get('rows', 0):,} 条行为。"
            f"Top-10% 名单精确率为 {_rate(business.get('前 10% 精确率'))}，召回率为 {_rate(business.get('前 10% 召回率'))}，"
            f"Lift 为 {_number(business.get('提升倍数'))}。"
            f"当前漏斗的主要人数流失环节为{drop}。"
            "建议优先围绕搜索与加购等高意向行为设计分层触达，再用小规模对照实验评估增量；上述离线结果不能证明因果效果。")


def _chat_payload(messages: list[dict], config: AIConfig) -> dict:
    payload = {"model": config.model, "messages": messages, "temperature": 0.35, "max_tokens": config.max_tokens}
    if any(token in config.model.lower() or token in config.base_url.lower() for token in ("qwen", "dashscope")):
        payload["enable_thinking"] = config.enable_thinking
    return payload


def _extract_response_text(payload: dict) -> str:
    choices = payload.get("choices", [])
    if not choices:
        raise ValueError("接口未返回候选回答")
    message = choices[0].get("message", {})
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    if not content and message.get("reasoning_content"):
        raise ValueError("接口只返回推理内容，没有可展示的正文")
    return str(content or "").strip()


def _request(messages: list[dict], config: AIConfig) -> str:
    request = Request(
        f"{config.base_url}/chat/completions",
        data=json.dumps(_chat_payload(messages, config), ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=config.timeout_seconds) as response:
            body = json.loads(response.read().decode("utf-8"))
        text = _extract_response_text(body)
        if not text:
            raise ValueError("接口返回内容为空")
        return text
    except HTTPError as exc:
        raise RuntimeError(f"接口返回 HTTP {exc.code}") from exc
    except (TimeoutError, URLError, OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"AI 请求失败（{type(exc).__name__}）") from exc


def _interpret(messages: list[dict], fallback: str, config: AIConfig | None = None) -> str:
    config = config or load_ai_config()
    if not config.ready:
        return f"当前使用本地结构化摘要。AI 未启用或配置不完整。\n\n{fallback}"
    try:
        return _request(messages, config)
    except (RuntimeError, TypeError, ValueError) as exc:
        return f"在线 AI 暂不可用（{exc}），以下为本地结构化摘要。\n\n{fallback}"


def interpret_report(report: dict, question: str | None = None) -> str:
    evidence = _global_evidence(report)
    prompt = question.strip() if question and question.strip() else "请解释当前增长表现，并给出可验证的运营动作。"
    funnel = evidence["顺序漏斗"]
    largest_drop = max(
        pairwise(funnel),
        key=lambda pair: (pair[0].get("到达用户数", 0) or 0) - (pair[1].get("到达用户数", 0) or 0),
        default=None,
    )
    drop_text = f"从{largest_drop[0].get('阶段', '前一阶段')}到{largest_drop[1].get('阶段', '后一阶段')}的人数减少最多" if largest_drop else "漏斗各阶段数据暂不完整，暂时无法判断主要流失位置"
    business = evidence["排序表现"]
    model = evidence["选定模型"]
    fallback = (
        f"从现有离线结果看，当前优先事项是检视{drop_text}，同时把有限触达资源留给更可能响应的人群。"
        f"这说明漏斗衔接和名单排序都值得继续验证，但不能据此断定某项触达已经带来增量。\n\n"
        f"本次分析覆盖 {report.get('users', 0):,} 位用户和 {report.get('rows', 0):,} 条行为，选用模型为{model}。"
        f"Top-10% 名单精确率为 {_rate(business.get('前 10% 精确率'))}，召回率为 {_rate(business.get('前 10% 召回率'))}，Lift 为 {_number(business.get('提升倍数'))}。"
        "这些分层结果可帮助安排不同触达节奏，但仍需结合后续响应判断。\n\n"
        "建议先针对流失较集中的相邻阶段设计小范围、可对照的沟通方案，并记录触达与后续行为。"
        "按分层选择不同内容和时机，保留未触达组作为比较基准，再看实际转化差异是否稳定。"
        "这些数字来自历史样本和离线评估，只描述关联与排序表现，模型分数也不等于优惠券带来的因果增量。"
    )
    return _interpret([
        {"role": "system", "content": "你是有经验的电商增长分析师，像和业务负责人讨论问题一样直接、克制地用中文回答。全文控制在280至400个汉字，尽量写到320字左右，分成2至3段自然连贯的短文，按业务判断、具体数字和理由、可执行建议及观察边界展开。结合用户提出的问题作答，只能使用所给汇总数据，缺失时明确说明。不要使用方括号模板、Markdown标题或表格，不要输出6位及以上小数。避免使用‘抓手’‘闭环’‘赋能’‘痛点’‘值得注意的是’‘综上所述’‘总而言之’等套话。不要声称历史观察可以证明因果，也不要推断逐笔用户明细。"},
        {"role": "user", "content": json.dumps({"question": prompt, "evidence": evidence}, ensure_ascii=False, default=str)},
    ], fallback)


def interpret_customer_profile(profile: dict, question: str | None = None) -> str:
    prompt = question.strip() if question and question.strip() else "结合客户画像判断当前优先级，并给出下一步建议。"
    priority = profile.get("recommendation_priority", "待评估")
    segment = profile.get("user_segment", "未知分层")
    recent_views = profile.get("recent_7d_views", 0) or 0
    recent_carts = profile.get("recent_7d_add_to_cart", 0) or 0
    baseline = profile.get("segment_baseline")
    score = profile.get("purchase_probability_7d")
    if "为什么离线" in prompt or "增量" in prompt:
        judgment = "这位客户的分数适合用于排序和筛选，不能直接解释成发券后会多出的购买。"
        action = "若要判断优惠是否有效，可在相近画像客户中随机保留一组不发券，再比较两组转化和成本。"
    elif "基准" in prompt or "风险点" in prompt:
        judgment = "判断这位客户的机会，既要看模型倾向，也要和同分层平均水平对照，并留意近期行为是否延续。"
        action = "可以优先用轻量提醒观察响应，同时记录无响应和退订等信号；单个客户的画像不能替代稳定的群体结论。"
    elif "浏览" in prompt or "加购" in prompt or "触达" in prompt:
        judgment = "近期浏览与加购能提示兴趣方向，但单靠这些动作还不足以判断客户已经准备购买。"
        action = "建议围绕最近关注的商品做一次相关、克制的提醒，给客户留出选择空间，再根据后续行为决定是否跟进。"
    else:
        judgment = f"当前把这位客户列为{priority}，反映模型排序与画像规则下的相对处理顺序，不代表确定会购买。"
        action = "执行前可先核对最近行为是否仍然活跃，再安排适度联系，并记录响应结果以便后续比较和调整。"
    fallback = (
        f"{judgment}\n\n"
        f"这位客户属于{segment}，触达优先级为{priority}，未来 7 日购买倾向为 {_rate(score)}，同分层基准为 {_rate(baseline)}。"
        f"近 30 日浏览 {profile.get('view_count', 0) or 0} 次、加购 {profile.get('add_to_cart_count', 0) or 0} 次；近 7 日浏览 {recent_views} 次、加购 {recent_carts} 次，活跃 {profile.get('active_days', 0) or 0} 天。"
        f"这些指标分别描述模型排序、群体参照和近期行为，只有放在一起看，才能判断优先级是否有实际运营意义。\n\n"
        f"{action}目前看到的是历史离线观察与匿名汇总画像，无法确认触达造成的转化增量，也不应把分数当成发券效果。"
    )
    return _interpret([
        {"role": "system", "content": "你是资深客户增长分析师，用自然、坦诚的中文直接回答用户的问题。全文控制在280至400个汉字，尽量写到320字左右，分成2至3段短文，先给出业务判断，再用画像数字解释，最后给出朴素可执行的建议并说明离线观察边界。针对所问的问题作答，仅依据匿名汇总画像，缺失信息要说清楚。不要使用方括号模板、Markdown标题或表格，不要输出6位及以上小数。避免使用‘抓手’‘闭环’‘赋能’‘痛点’‘值得注意的是’‘综上所述’‘总而言之’等套话。不得反推身份、索要个人信息或把预测分数说成因果增量。"},
        {"role": "user", "content": json.dumps({
            "问题": prompt,
            "RFM 用户分层": profile.get("user_segment"), "触达优先级": profile.get("recommendation_priority"),
            "未来 7 日购买倾向": profile.get("purchase_probability_7d"), "近 30 日浏览次数": profile.get("view_count"),
            "近 30 日加购次数": profile.get("add_to_cart_count"), "购买频次": profile.get("rfm_frequency"),
            "近 30 日活跃天数": profile.get("active_days"), "距最近交互天数": profile.get("days_since_last_event"),
            "近 7 日浏览次数": profile.get("recent_7d_views"), "近 7 日加购次数": profile.get("recent_7d_add_to_cart"),
            "同分层基准购买倾向": profile.get("segment_baseline"),
        }, ensure_ascii=False, default=str)},
    ], fallback)
