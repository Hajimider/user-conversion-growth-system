from __future__ import annotations

import json
import html
import re
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from src.ai.assistant import AIAPIError, call_ai_api
from src.ai.config import load_ai_config

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIRS = {
    "American Express 优惠点击数据": ROOT / "reports" / "evaluation" / "amex_offer_click",
    "合成数据演示": ROOT / "reports" / "evaluation" / "latest",
    "RecSys 2025 历史对照": ROOT / "reports" / "evaluation" / "recsys_subset",
}
EVENT_LABELS = {"view": "浏览", "search": "搜索", "add_to_cart": "加购", "remove_from_cart": "移除购物车", "purchase": "购买", "offer_view": "优惠曝光", "offer_click": "优惠点击"}
FEATURE_LABELS = {"view_count": "浏览次数", "search_count": "搜索次数", "add_to_cart_count": "加购次数", "remove_from_cart_count": "移除购物车次数", "purchase_count": "历史购买次数", "active_days": "活跃天数", "unique_items": "浏览商品数", "days_since_last_event": "距上次行为天数"}
FEATURE_LABELS.update({f"var_{index}": f"过去 30 天行为特征 {index}" for index in range(1, 51)})
MODEL_LABELS = {"logistic": "逻辑回归", "tree": "树模型"}
PAGE_OPTIONS = ["项目成果", "总览", "行为分析", "模型评估", "证据与限制"]

st.set_page_config(page_title="用户转化预测与智能运营决策系统", page_icon=":material/analytics:", layout="wide")


def readable_chart(chart: alt.Chart) -> alt.Chart:
    return chart.configure_axis(labelFontSize=14, titleFontSize=16).configure_legend(labelFontSize=14, titleFontSize=16)


def render_static_table(frame: pd.DataFrame) -> None:
    """Render a stable read-only table outside Streamlit's editable grid."""
    if frame.empty:
        st.info("暂无可展示数据。", icon=":material/info:")
        return
    headers = "".join(f"<th>{html.escape(str(column))}</th>" for column in frame.columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>"
        for row in frame.itertuples(index=False, name=None)
    )
    st.markdown(
        f"<table translate='no' style='width:100%;border-collapse:collapse;font-size:16px'>"
        f"<thead><tr style='background:#EEF2FF'>{headers}</tr></thead><tbody>{body}</tbody></table>",
        unsafe_allow_html=True,
    )


def read_json(report_dir: Path, name: str) -> dict[str, Any]:
    path = report_dir / name
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        st.warning(f"报告文件读取失败：{path.name}。请重新运行对应的数据入口。", icon=":material/warning:")
        return {}
    if not isinstance(value, dict):
        st.warning(f"报告文件格式不正确：{path.name}。", icon=":material/warning:")
        return {}
    return value


def read_markdown(report_dir: Path) -> str:
    path = report_dir / "analysis_report.md"
    if not path.exists():
        return ""
    try:
        text = path.read_text(encoding="utf-8")
        return re.sub(r"(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})\+00:00", r"\1 \2 UTC", text)
    except (OSError, UnicodeError):
        st.warning("分析摘要读取失败，请重新运行对应的数据入口。", icon=":material/warning:")
        return ""


@st.cache_data(ttl=300, max_entries=4)
def load_report(dataset_name: str) -> dict[str, Any]:
    report_dir = REPORT_DIRS[dataset_name]
    return {"directory": report_dir, "quality": read_json(report_dir, "data_quality.json"), "behavior": read_json(report_dir, "behavior_summary.json"), "metrics": read_json(report_dir / "models", "metrics.json"), "evidence": read_json(report_dir, "evidence.json"), "report": read_markdown(report_dir)}


def number(value: Any, digits: int = 3, empty: str = "无法计算") -> str:
    if value is None:
        return empty
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return empty
    return empty if pd.isna(numeric) else f"{numeric:,.{digits}f}"


def percentage(value: Any, digits: int = 1) -> str:
    if value is None:
        return "无法计算"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "无法计算"
    return "无法计算" if pd.isna(numeric) else f"{numeric * 100:.{digits}f}%"


def date_range_text(quality: dict[str, Any]) -> str:
    start = str(quality.get("start", "暂无")).replace("T", " ").replace("+00:00", "")
    end = str(quality.get("end", "暂无")).replace("T", " ").replace("+00:00", "")
    return f"{start} 至 {end}（UTC）"


def profile_of(report_data: dict[str, Any], dataset_name: str = "") -> str:
    profile = report_data.get("quality", {}).get("profile") or report_data.get("evidence", {}).get("profile")
    if profile:
        return str(profile)
    return "synthetic" if dataset_name == "合成数据演示" else "recsys"


def is_amex(report_data: dict[str, Any], dataset_name: str = "") -> bool:
    return profile_of(report_data, dataset_name) == "amex_offer_click"


def target_word(report_data: dict[str, Any], dataset_name: str = "") -> str:
    return "点击" if is_amex(report_data, dataset_name) else "购买"


def selected_model_data(evidence: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    model = evidence.get("model", {})
    selected = model.get("selected_model")
    return selected, model.get("models", {}).get(selected, {}) if selected else {}


def render_funnel(behavior: dict[str, Any]) -> None:
    funnel = behavior.get("funnel", {})
    keys = [key for key in ["view", "search", "add_to_cart", "purchase", "offer_view", "offer_click"] if key in funnel]
    rows = [{"环节": EVENT_LABELS.get(key, key), "事件数": int(funnel.get(key, 0))} for key in keys]
    chart = alt.Chart(pd.DataFrame(rows)).mark_bar(size=16, cornerRadiusEnd=5, color="#4338CA").encode(x=alt.X("事件数:Q", title="事件数", axis=alt.Axis(format="~s")), y=alt.Y("环节:N", sort=None, title=None), tooltip=[alt.Tooltip("环节:N", title="环节"), alt.Tooltip("事件数:Q", title="事件数", format=",")]).properties(height=280)
    st.altair_chart(readable_chart(chart), width="stretch")


def render_trend(behavior: dict[str, Any]) -> None:
    trend = pd.DataFrame(behavior.get("daily_trend", []))
    if trend.empty:
        st.info("暂无趋势数据。", icon=":material/info:")
        return
    trend["日期"] = pd.to_datetime(trend["date"], utc=True).dt.tz_localize(None)
    trend = trend.rename(columns={key: EVENT_LABELS[key] for key in EVENT_LABELS if key in trend})
    labels = [label for label in EVENT_LABELS.values() if label in trend]
    long_data = trend[["日期", *labels]].melt(id_vars="日期", var_name="行为", value_name="事件数")
    chart = alt.Chart(long_data).mark_line(point=True, strokeWidth=2).encode(x=alt.X("日期:T", title="日期"), y=alt.Y("事件数:Q", title="事件数"), color=alt.Color("行为:N", title="行为", scale=alt.Scale(range=["#4338CA", "#0891B2", "#15803D", "#C2410C", "#64748B"])), tooltip=[alt.Tooltip("日期:T", title="日期", format="%Y-%m-%d"), alt.Tooltip("行为:N", title="行为"), alt.Tooltip("事件数:Q", title="事件数", format=",")]).properties(height=310)
    st.altair_chart(readable_chart(chart), width="stretch")


def render_activity(behavior: dict[str, Any], amex: bool = False) -> None:
    groups = pd.DataFrame(behavior.get("activity_purchase", []))
    if groups.empty:
        st.info("暂无活跃度分组数据。", icon=":material/info:")
        return
    groups["活跃度"] = groups["activity_group"].map({"low": "低", "medium": "中", "high": "高"})
    rate_label = "点击率" if amex else "购买率"
    rate_column = "click_rate" if amex and "click_rate" in groups else "mean"
    groups[rate_label] = groups[rate_column].clip(lower=0, upper=1) * 100
    chart = alt.Chart(groups).mark_bar(size=12, cornerRadiusEnd=4, color="#0891B2").encode(x=alt.X(f"{rate_label}:Q", title=f"{rate_label}（%）", scale=alt.Scale(domain=[0, 100])), y=alt.Y("活跃度:N", sort=["低", "中", "高"], title=None), tooltip=[alt.Tooltip("活跃度:N", title="活跃度"), alt.Tooltip(f"{rate_label}:Q", title=rate_label, format=".1f"), alt.Tooltip("count:Q", title="客户数", format=",")]).properties(height=220)
    st.altair_chart(readable_chart(chart), width="stretch")


def render_quality(quality: dict[str, Any]) -> None:
    rows = [{"指标": "清洗前事件数", "数值": f"{quality.get('rows_before_dedup', quality.get('rows', 0)):,.0f}"}, {"指标": "清洗移除重复行", "数值": f"{quality.get('rows_removed_by_dedup', 0):,.0f}"}, {"指标": "原始重复率", "数值": percentage(quality.get("input_duplicate_rate", quality.get("duplicate_rate")))}, {"指标": "清洗后事件数", "数值": f"{quality.get('rows', 0):,.0f}"}, {"指标": "缺失时间戳", "数值": f"{quality.get('missing_timestamp_rows', 0):,.0f}"}, {"指标": "未知事件类型", "数值": f"{quality.get('unknown_event_rows', 0):,.0f}"}]
    render_static_table(pd.DataFrame(rows))
    sampling = quality.get("sampling") or {}
    if sampling.get("enabled"):
        st.caption(f"全事件用户池 {sampling.get('candidate_users', 0):,} 人；固定种子 {sampling.get('sampling_seed')}；实际抽样 {sampling.get('selected_users', 0):,} 人。")
    time_filter = quality.get("time_filter") or {}
    if time_filter:
        st.caption(f"日期过滤：{time_filter.get('start')} 至 {time_filter.get('end')}（日期型结束日包含全天）。")


def render_model_table(metrics: dict[str, Any]) -> None:
    rows = []
    for model_name, model_result in metrics.get("models", {}).items():
        test = model_result.get("test", {})
        rows.append({"模型": MODEL_LABELS.get(model_name, model_name), "模型状态": "最终选中" if model_name == metrics.get("selected_model") else "候选模型", "正类基准率": percentage(test.get("positive_rate")), "排序区分度": number(test.get("pr_auc")), "区分能力": number(test.get("roc_auc")), "精准率（前 10%）": percentage(test.get("precision_at_10")), "召回率（前 10%）": percentage(test.get("recall_at_10")), "概率误差": number(test.get("brier")), "对数损失": number(test.get("log_loss"))})
    if not rows:
        st.info("暂无模型指标。", icon=":material/info:")
        return
    render_static_table(pd.DataFrame(rows))


def render_calibration(model_result: dict[str, Any]) -> None:
    curve = model_result.get("test", {}).get("calibration_curve", [])
    if not curve:
        st.info("测试集没有正类，校准曲线暂不可计算。", icon=":material/info:")
        return
    data = pd.DataFrame(curve)
    line = alt.Chart(data).mark_line(point=True, color="#4338CA").encode(x=alt.X("mean_predicted:Q", title="平均预测概率", scale=alt.Scale(domain=[0, 1])), y=alt.Y("fraction_positive:Q", title="实际正类比例", scale=alt.Scale(domain=[0, 1])), tooltip=[alt.Tooltip("mean_predicted:Q", title="预测概率", format=".3f"), alt.Tooltip("fraction_positive:Q", title="实际比例", format=".3f")])
    reference = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[5, 5], color="#94A3B8").encode(x="x:Q", y="y:Q")
    st.altair_chart(readable_chart((line + reference).properties(height=270)), width="stretch")


def render_segments(model_result: dict[str, Any], target: str = "购买") -> None:
    segments = pd.DataFrame(model_result.get("test", {}).get("time_segments", []))
    if segments.empty:
        st.info("没有可展示的时间段误差。", icon=":material/info:")
        return
    if "time_segment" in segments:
        segments["time_segment"] = pd.to_datetime(segments["time_segment"], errors="coerce").dt.strftime("%Y-%m-%d")
    for column in ["positive_rate", "pr_auc", "roc_auc", "brier"]:
        if column in segments:
            segments[column] = segments[column].map(lambda value: f"无{target}正类" if value is None or pd.isna(value) else number(value))
    segments = segments.rename(columns={"time_segment": "时间段", "n": "样本数", "positive_rate": "正类率", "pr_auc": "排序区分度", "roc_auc": "区分能力", "brier": "概率误差"})
    render_static_table(segments)
    st.caption(f"时间段内没有{target}正类时，排序区分度、区分能力和概率误差显示为“无{target}正类”。")


def render_stability(model_result: dict[str, Any]) -> None:
    stability = model_result.get("stability", {})
    segments = pd.DataFrame(stability.get("segments", []))
    if segments.empty:
        st.info("暂无稳定性分层结果。", icon=":material/info:")
        return
    segments = segments.rename(columns={"维度": "分层维度", "分组": "分组", "n": "样本数", "positive_rate": "正类率", "pr_auc": "排序区分度", "roc_auc": "区分能力", "precision_at_10": "精准率（前 10%）", "recall_at_10": "召回率（前 10%）", "brier": "概率误差"})
    for column in ["正类率", "精准率（前 10%）", "召回率（前 10%）"]:
        if column in segments:
            segments[column] = segments[column].map(percentage)
    for column in ["排序区分度", "区分能力", "概率误差"]:
        if column in segments:
            segments[column] = segments[column].map(number)
    render_static_table(segments)
    st.caption(str(stability.get("evaluation_scope", "稳定性结果只用于最终测试集报告")))


def render_rolling_validation(metrics: dict[str, Any]) -> None:
    rolling = metrics.get("rolling_validation", {})
    windows = rolling.get("windows", [])
    if not windows:
        st.info("开发期样本不足，无法形成扩展窗口验证。", icon=":material/info:")
        return
    rows = []
    for window in windows:
        for model_name, result in window.get("models", {}).items():
            values = result.get("metrics") or {}
            rows.append({
                "模型": MODEL_LABELS.get(model_name, model_name),
                "窗口": window["window"],
                "训练截止": pd.to_datetime(window["train_end"], utc=True).strftime("%Y-%m-%d"),
                "评估区间": f"{pd.to_datetime(window['evaluation_start'], utc=True).strftime('%Y-%m-%d')} 至 {pd.to_datetime(window['evaluation_end'], utc=True).strftime('%Y-%m-%d')}",
                "训练/评估样本": f"{window.get('training_rows', 0):,} / {values.get('n', window.get('evaluation_rows', 0)):,}",
                "正类率": percentage(values.get("positive_rate")),
                "排序区分度": number(values.get("pr_auc")),
                "精准率（前 10%）": percentage(values.get("precision_at_10")),
                "召回率（前 10%）": percentage(values.get("recall_at_10")),
            })
    render_static_table(pd.DataFrame(rows))
    st.caption(str(rolling.get("evaluation_scope", "扩展窗口结果仅供时间敏感性检查，不代表跨月泛化。")))


def render_project_story(report_data: dict[str, Any], dataset_name: str) -> None:
    quality = report_data["quality"]
    evidence = report_data["evidence"]
    metrics = report_data["metrics"]
    selected, selected_result = selected_model_data(evidence)
    test = selected_result.get("test", {})
    event_counts = quality.get("event_counts", {})

    amex = is_amex(report_data, dataset_name)
    target = target_word(report_data, dataset_name)
    if amex:
        st.markdown("### 从优惠曝光中识别点击响应机会")
        st.markdown("基于客户、优惠、事件时间和过去 30 天行为特征，预测客户是否点击营销优惠，并把数据质量、模型评估和运营边界放在同一个可复核的页面里。")
        st.info(f"事件日期：{date_range_text(quality)}。这是 American Express Campus Challenge 公开数据的历史方法基准，标签为优惠点击；结果用于离线建模，不代表近期线上行为或业务收益。", icon=":material/verified:")
    elif dataset_name == "合成数据演示":
        st.markdown("### 用行为数据识别购买响应机会")
        st.markdown("过去 30 天的用户行为，预测未来 7 天是否购买，并把数据质量、模型解释和运营边界放在同一个可复核的页面里。")
        st.info("当前为固定种子的演示数据，用于展示完整工作流；真实数据入口可查看实际数据接入结果。", icon=":material/science:")
    else:
        st.markdown("### 用行为数据识别购买响应机会")
        st.markdown("过去 30 天的用户行为，预测未来 7 天是否购买，并把数据质量、模型解释和运营边界放在同一个可复核的页面里。")
        st.info("当前为 RecSys 2025 的历史对照子集，模型指标只用于验证数据接入和评估流程。", icon=":material/history:")

    cols = st.columns(4)
    kpis = ([
        ("清洗后曝光", f"{quality.get('rows', 0):,}", "优惠曝光记录"),
        ("客户数", f"{quality.get('users', 0):,}", "去重后的客户数"),
        ("优惠数", f"{quality.get('items', 0):,}", "参与展示的优惠数"),
        ("点击记录", f"{event_counts.get('offer_click', 0):,}", "标签为点击的曝光"),
    ] if amex else [
        ("清洗后事件", f"{quality.get('rows', 0):,}", "完成重复记录清理"),
        ("覆盖用户", f"{quality.get('users', 0):,}", "来自全事件用户池"),
        ("购买事件", f"{event_counts.get('purchase', 0):,}", "真实行为日志中的购买"),
        ("清理重复", f"{quality.get('rows_removed_by_dedup', 0):,}", "训练前移除的完全重复记录"),
    ])
    for column, (label, value, help_text) in zip(cols, kpis):
        with column:
            st.metric(label, value, border=True)
            st.caption(help_text)

    left, right = st.columns([1.05, 0.95])
    with left:
        with st.container(border=True):
            st.markdown("**我在这个项目里完成了什么**")
            deliverables = ["American Express 字段映射、日期边界和质量报告", "曝光与点击趋势、活跃度与统计关联", "时间切分、逻辑回归与树模型比较", "全局重要性、Streamlit 看板与证据核验"] if amex else ["事件字段映射、日期边界和质量报告", "转化漏斗、趋势、活跃度与统计关联", "时间切分、逻辑回归与树模型比较", "全局重要性、Streamlit 看板与证据核验"]
            render_static_table(pd.DataFrame({"环节": ["数据接入", "行为分析", "预测建模", "解释与展示"], "交付内容": deliverables}))
    with right:
        with st.container(border=True):
            st.markdown("**工作链路**")
            st.markdown("**优惠曝光** → **特征清洗** → **点击标签** → **模型评估** → **运营假设**" if amex else "**行为日志** → **清洗去重** → **30 天特征** → **7 天标签** → **模型评估** → **运营假设")
            st.caption(f"数据范围：{date_range_text(quality)}")
            st.caption(f"当前模型：{MODEL_LABELS.get(selected, selected or '暂无')}（{metrics.get('selection_note', '按验证集指标选择')}）")
            st.caption(f"测试集：{test.get('n', 0):,} 条记录，{target}正类 {test.get('positive_rate', 0) * test.get('n', 0):.0f} 条")

    with st.container(border=True):
        st.markdown("**项目结果怎么理解**")
        if selected:
            next_step = "扩大真实点击样本，并通过随机实验验证触达策略" if amex else "扩大真实购买样本并进行线上实验"
            st.markdown(f"当前报告按验证集排序区分度选择了 **{MODEL_LABELS.get(selected, selected)}**，测试集仅用于最终报告。模型和数据链路已经可以复现，下一步若要讨论业务收益，需要{next_step}。")
        else:
            st.markdown("当前报告尚未生成模型结果，请先运行对应的数据入口。")

    with st.container(border=True):
        st.markdown("**可以继续展开的技术细节**")
        render_static_table(pd.DataFrame({"主题": ["数据可靠性", "模型方法", "解释与决策"], "可以展开": ["日期边界、全事件用户抽样、重复记录处理", "时间切分、排序区分度、校准和前 10% 口径", "全局特征重要性、关联与因果边界、接口与看板落地"]}))


def render_ai_assistant(report_data: dict[str, Any], dataset_name: str) -> None:
    """展示由结构化证据生成的离线 AI 分析，不伪造外部模型调用。"""
    quality = report_data["quality"]
    evidence = report_data["evidence"]
    amex = is_amex(report_data, dataset_name)
    selected, selected_result = selected_model_data(evidence)
    test = selected_result.get("test", {})
    statistics = evidence.get("statistics", {})
    top_features = evidence.get("explanation", {}).get("global_importance", [])[:3]
    feature_text = "、".join(FEATURE_LABELS.get(item.get("feature"), item.get("feature", "未知特征")) for item in top_features) or "暂无"
    target = "优惠点击" if amex else "购买响应"
    ai_config = load_ai_config()

    st.markdown("### AI 分析助手")
    mode_text = "API 配置已就绪" if ai_config.ready else "当前使用本地证据分析；填写 .env 并启用 API 配置"
    st.caption(f"证据约束模式：AI 只读取本地数据质量、行为摘要和模型评估结果，所有数字均来自当前报告。{mode_text}。")
    if ai_config.ready:
        if st.button("调用大模型 API", type="primary", icon=":material/auto_awesome:", key="call_ai_api"):
            with st.spinner("正在调用大模型分析当前证据..."):
                try:
                    st.session_state["ai_api_result"] = call_ai_api(evidence, ai_config)
                    st.session_state.pop("ai_api_error", None)
                except AIAPIError as exc:
                    st.session_state["ai_api_error"] = str(exc)
        if st.session_state.get("ai_api_error"):
            st.error(st.session_state["ai_api_error"], icon=":material/error:")
        if st.session_state.get("ai_api_result"):
            with st.container(border=True):
                st.markdown("**大模型 API 返回**")
                st.markdown(st.session_state["ai_api_result"])
    else:
        st.info("填写 .env 中的 AI_ENABLED、AI_API_KEY 和 AI_MODEL 后，点击这里调用大模型 API。", icon=":material/key:")
    with st.container(border=True):
        left, right = st.columns([1.1, 0.9])
        with left:
            st.markdown("**AI 结论**")
            if amex:
                st.markdown(f"当前模型为 **{MODEL_LABELS.get(selected, selected or '暂无')}**，测试集排序区分度为 **{number(test.get('pr_auc'))}**，前 10% 样本召回 **{percentage(test.get('recall_at_10'))}**。模型适合做点击响应排序，不能直接证明触达会带来增量点击。")
            else:
                st.markdown(f"当前模型为 **{MODEL_LABELS.get(selected, selected or '暂无')}**，用于排序识别{target}倾向；模型指标只说明离线区分能力，不等于因果效果。")
        with right:
            st.markdown("**AI 读取的证据**")
            render_static_table(pd.DataFrame([
                {"证据": "数据范围", "结果": date_range_text(quality)},
                {"证据": "正类基准率", "结果": percentage(test.get("positive_rate"))},
                {"证据": "观察关联差异", "结果": percentage(statistics.get("rate_difference"))},
                {"证据": "全局重要特征", "结果": feature_text},
            ]))
        st.markdown("**AI 建议下一步**")
        suggestions = ([
            {"优先级": "1", "建议": "按模型分数排序，优先检查高响应样本的优惠类型和客户构成。"},
            {"优先级": "2", "建议": "将触达样本随机分为处理组和对照组，验证是否产生增量点击。"},
            {"优先级": "3", "建议": "扩大时间范围和样本量后再比较模型，避免把固定子集结果当成线上收益。"},
        ] if amex else [
            {"优先级": "1", "建议": "优先查看模型排序靠前的用户行为特征。"},
            {"优先级": "2", "建议": "通过随机实验验证运营动作是否带来增量。"},
            {"优先级": "3", "建议": "持续监控时间段误差和概率校准。"},
        ])
        render_static_table(pd.DataFrame(suggestions))
        st.caption("AI 限制：观察关联不等于因果关系；建议需要业务实验和人工复核。")


def render_overview(report_data: dict[str, Any], dataset_name: str) -> None:
    quality = report_data["quality"]
    evidence = report_data["evidence"]
    selected, selected_result = selected_model_data(evidence)
    test = selected_result.get("test", {})
    st.markdown("### 先看证据，再看模型")
    amex = is_amex(report_data, dataset_name)
    target = target_word(report_data, dataset_name)
    if dataset_name == "合成数据演示":
        st.info("这是固定种子的教学数据，用于验证代码链路和页面展示，不是真实业务证据。", icon=":material/science:")
    elif test.get("positive_rate") == 0:
        st.warning("当前真实子集测试集没有正类，模型效果指标暂不可比较；请扩大样本或重新抽样后再做模型选择。", icon=":material/warning:")
    else:
        st.success(f"当前测试集包含{target}正类，可以结合排序区分度、前 10% 指标和校准结果判断模型。", icon=":material/check_circle:")
    cols = st.columns(4)
    with cols[0]:
        st.metric("清洗后事件", f"{quality.get('rows', 0):,}", border=True)
    with cols[1]:
        st.metric("用户数", f"{quality.get('users', 0):,}", border=True)
    with cols[2]:
        st.metric("正类基准率", percentage(test.get("positive_rate")), border=True)
    with cols[3]:
        st.metric("当前模型", MODEL_LABELS.get(selected, selected or "暂无"), border=True)
    prediction_scope = "过去 30 天行为特征预测优惠点击" if amex else "过去 30 天行为预测未来 7 天购买"
    st.caption(f"数据范围：{date_range_text(quality)}；来源：{quality.get('source', '未记录')}。预测口径为{prediction_scope}。")
    with st.container(border=True):
        st.markdown("**本次分析回答什么问题？**")
        st.markdown("数据质量决定结论能否相信，行为漏斗解释用户如何转化，时间切分评估模型能否泛化，解释与限制帮助把结果转成待验证的运营假设。")


def render_behavior(report_data: dict[str, Any]) -> None:
    behavior = report_data["behavior"]
    amex = is_amex(report_data)
    st.markdown("### 行为分析")
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**曝光到点击**" if amex else "**转化漏斗**")
            render_funnel(behavior)
    with right:
        with st.container(border=True):
            st.markdown("**每日行为趋势**")
            render_trend(behavior)
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**活跃度与点击率**" if amex else "**活跃度与购买率**")
            render_activity(behavior, amex=amex)
    with right:
        with st.container(border=True):
            st.markdown("**数据质量**")
            render_quality(report_data["quality"])


def render_model_evaluation(report_data: dict[str, Any]) -> None:
    evidence = report_data["evidence"]
    metrics = report_data["metrics"]
    selected, selected_result = selected_model_data(evidence)
    target = target_word(report_data)
    st.markdown("### 模型评估")
    if metrics.get("selection_status") == "no_positive_validation_baseline":
        st.warning(metrics.get("selection_note", "验证集没有正类，无法比较模型。"), icon=":material/info:")
    else:
        st.caption(str(metrics.get("selection_note", "模型按验证集排序区分度选择。")).replace("PR-AUC", "排序区分度").replace("ROC-AUC", "区分能力").replace("Brier", "概率误差"))
    st.caption("前 10% 指按预测分数排序后取测试集前 10% 样本，不是固定前 10 个用户。")
    with st.container(border=True):
        render_model_table(metrics)
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown(f"**{MODEL_LABELS.get(selected, selected or '当前模型')} 校准曲线**")
            render_calibration(selected_result)
    with right:
        with st.container(border=True):
            st.markdown("**测试集时间段误差**")
            render_segments(selected_result, target=target)
    with st.container(border=True):
        st.markdown("**开发期扩展窗口验证**")
        render_rolling_validation(metrics)
    with st.container(border=True):
        st.markdown("**测试集稳定性分层**")
        render_stability(metrics)


def render_evidence(report_data: dict[str, Any]) -> None:
    evidence = report_data["evidence"]
    amex = is_amex(report_data)
    st.markdown("### 证据与限制")
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**历史行为与点击的关联**" if amex else "**加购与未来购买的关联**")
            statistics = evidence.get("statistics", {})
            if amex:
                rows = [{"指标": "有历史点击记录的点击率", "数值": percentage(statistics.get("engaged_click_rate"))}, {"指标": "无历史点击记录的点击率", "数值": percentage(statistics.get("not_engaged_click_rate"))}, {"指标": "点击率差异", "数值": percentage(statistics.get("rate_difference"))}, {"指标": "解释口径", "数值": "观察关联，不代表因果增量"}]
            else:
                rows = [{"指标": "加购用户未来购买率", "数值": percentage(statistics.get("add_to_cart_rate"))}, {"指标": "未加购用户未来购买率", "数值": percentage(statistics.get("no_add_to_cart_rate"))}, {"指标": "购买率差异", "数值": percentage(statistics.get("rate_difference"))}, {"指标": "95% 置信区间", "数值": "、".join(percentage(value) for value in statistics.get("ci95", []))}, {"指标": "p 值", "数值": number(statistics.get("p_value"), 4)}]
            render_static_table(pd.DataFrame(rows))
            st.caption("统计结果表示观察到的关联，不表示干预后的因果增量。")
    with right:
        with st.container(border=True):
            st.markdown("**全局特征重要性**")
            rows = [{"特征": FEATURE_LABELS.get(item.get("feature"), item.get("feature", "未知特征")), "全局重要性": number(item.get("importance"))} for item in evidence.get("explanation", {}).get("global_importance", [])]
            if rows:
                render_static_table(pd.DataFrame(rows))
            else:
                st.info("暂无解释结果。", icon=":material/info:")
    with st.container(border=True):
        st.markdown("**数据边界**")
        limitations = (["点击响应倾向不等于因果增量，触达建议必须通过随机实验验证。", "真实数据是固定种子的可控子集，不能代表线上点击提升。", "同一客户与优惠的完全重复曝光已去除；非完全重复记录仍需业务规则判断。", "当前解释为全局重要性，不代表单个客户的因果解释。"] if amex else ["购买响应倾向不等于因果 uplift，运营建议必须通过实验验证。", "真实数据是固定种子的可控子集，不能代表全量业务效果。", "重复事件已按统一事件契约去除；非完全重复的业务事件仍需业务规则判断。", "单用户 SHAP 尚未实现，当前解释为全局重要性。"])
        if report_data["quality"].get("synthetic_demo"):
            limitations.insert(0, "合成数据只用于验证代码路径和界面展示。")
        render_static_table(pd.DataFrame({"限制": limitations}))
    report = report_data.get("report", "")
    if report:
        with st.expander("查看文字摘要", icon=":material/description:"):
            st.markdown(report)


with st.sidebar:
    st.markdown("## 用户转化项目 Demo")
    dataset_name = st.selectbox("数据集", list(REPORT_DIRS), key="dataset_name")
    st.caption("报告由训练入口生成，切换数据集不会重新训练模型。")
    st.caption("预测口径：优惠曝光数据预测点击响应；历史数据用于流程对照。")
    st.space("small")
    st.markdown("**页面导航**")
    page = st.segmented_control("页面", PAGE_OPTIONS, default="项目成果", key="dashboard_page", label_visibility="collapsed", width="stretch") or "项目成果"

report_data = load_report(dataset_name)
evidence = report_data["evidence"]
quality = report_data["quality"]
st.title("用户转化预测与智能运营决策系统")
st.caption("从行为日志提炼转化证据、模型评估和运营假设。")
if not evidence:
    st.warning(f"尚未找到“{dataset_name}”报告。请在 IDE 中运行对应的数据入口。", icon=":material/warning:")
    st.stop()
st.caption(f"当前数据：{dataset_name} · {date_range_text(quality)} · {quality.get('rows', 0):,} 条清洗后事件")
if page == "项目成果":
    render_project_story(report_data, dataset_name)
    render_ai_assistant(report_data, dataset_name)
elif page == "总览":
    render_overview(report_data, dataset_name)
elif page == "行为分析":
    render_behavior(report_data)
elif page == "模型评估":
    render_model_evaluation(report_data)
else:
    render_evidence(report_data)
