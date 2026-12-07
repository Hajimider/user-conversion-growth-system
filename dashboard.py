from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.ai.assistant import (
    interpret_customer_profile,
    interpret_report,
    static_summary,
)
from src.ai.config import load_ai_config

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports" / "latest"
EVENT_LABELS = {"view": "浏览", "search": "搜索", "add_to_cart": "加购", "remove_from_cart": "移出购物车", "purchase": "购买"}
ACTIVITY_LABELS = {"low": "低活跃", "medium": "中活跃", "high": "高活跃"}
MODEL_LABELS = {"logistic": "逻辑回归", "tree": "LightGBM"}
ABLATION_LABELS = {"base_frequency": "基础行为频次（8 特征）", "plus_recent_cart_ratio": "基础频次 + 近 7 日加购转化率（9 特征）"}
FEATURE_LABELS = {
    "view_count": "近 30 日浏览次数", "search_count": "近 30 日搜索次数", "add_to_cart_count": "近 30 日加购次数",
    "remove_from_cart_count": "近 30 日移出购物车次数", "purchase_count": "近 30 日购买次数", "active_days": "近 30 日活跃天数",
    "unique_items": "近 30 日去重商品数", "days_since_last_event": "距最近交互天数", "recent_7d_views": "近 7 日浏览次数",
    "recent_7d_searches": "近 7 日搜索次数", "recent_7d_add_to_cart": "近 7 日加购次数", "recent_7d_remove_from_cart": "近 7 日移出购物车次数",
    "recent_7d_purchases": "近 7 日购买次数", "recent_7d_activity_ratio": "近 7 日活跃占比", "cart_to_view_ratio": "加购/浏览比率",
    "purchase_to_view_ratio": "购买/浏览比率", "net_add_to_cart": "净加购次数（加购−移出）", "recent_7d_cart_view_ratio": "近 7 日加购/浏览比率",
}
CUSTOMER_LABELS = {
    "customer_id": "客户编号", "user_segment": "RFM 用户分层", "recommendation_priority": "触达优先级",
    "purchase_probability_7d": "未来 7 日购买倾向", "view_count": "近 30 日浏览", "add_to_cart_count": "近 30 日加购",
    "rfm_frequency": "购买频次", "days_since_last_purchase": "距上次购买天数", "active_days": "活跃天数",
}
PRIORITIES = ["优先触达", "持续观察", "低频培育"]
TEAL = "#2563EB"

st.set_page_config(page_title="电商用户转化分析与 RFM 运营", page_icon=":material/bolt:", layout="wide")


@st.cache_data(show_spinner=False)
def read_json(name: str, modified_ns: int | None = None) -> dict:
    path = REPORT_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data(show_spinner=False)
def read_table(name: str, modified_ns: int | None = None) -> pd.DataFrame:
    path = REPORT_DIR / name
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _read_json(name: str) -> dict:
    path = REPORT_DIR / name
    return read_json(name, path.stat().st_mtime_ns if path.exists() else None)


def _read_table(name: str) -> pd.DataFrame:
    path = REPORT_DIR / name
    return read_table(name, path.stat().st_mtime_ns if path.exists() else None)


@st.cache_data(show_spinner=False)
def _retention_without_censoring(modified_ns: int | None) -> pd.DataFrame:
    retention = read_table("retention.parquet", modified_ns)
    if retention.empty:
        return retention
    retention["cohort_date"] = pd.to_datetime(retention["cohort_date"], utc=True)
    cutoff = retention["cohort_date"].max() - pd.Timedelta(days=7)
    return retention.loc[retention["cohort_date"] <= cutoff]


def retention_without_censoring() -> pd.DataFrame:
    path = REPORT_DIR / "retention.parquet"
    return _retention_without_censoring(path.stat().st_mtime_ns if path.exists() else None)


@st.cache_data(show_spinner=False)
def _cart_association(modified_ns: int | None) -> dict:
    from src.statistics.analysis import compare_add_to_cart

    snapshots = read_table("snapshots.parquet", modified_ns)
    return compare_add_to_cart(snapshots) if not snapshots.empty else {}


def cart_association() -> dict:
    cached = _read_json("cart_association.json")
    if cached:
        return cached
    path = REPORT_DIR / "snapshots.parquet"
    return _cart_association(path.stat().st_mtime_ns if path.exists() else None)


def style_chart(chart: alt.Chart) -> alt.Chart:
    return chart.configure_view(strokeOpacity=0).configure_axis(gridColor="#E3E9EC", domainColor="#CBD5DA", labelColor="#596B76", titleColor="#33434D").configure_legend(labelColor="#425563", titleColor="#202A33")


def section(title: str) -> None:
    st.markdown(f"<div class='section-title'>{title}</div>", unsafe_allow_html=True)


def render_page_header(number: str, label: str, title: str, conclusion: str) -> None:
    st.markdown(f"<div class='page-kicker'>{number} / {label}<span class='badge blue-badge'>RecSys 2025</span><span class='badge violet-badge'>时间窗严格隔离</span></div>", unsafe_allow_html=True)
    st.title(title)
    with st.container(border=True):
        st.markdown(f"**本页核心结论**　{conclusion}")


def show_table(frame: pd.DataFrame, height: int = 330) -> None:
    st.dataframe(frame, hide_index=True, width='stretch', height=height)


def show_chart(chart: alt.Chart) -> None:
    with st.container(border=True):
        st.altair_chart(chart, width="stretch")


def metric_cards(labels: list[str], values: list[str], notes: list[str] | None = None) -> None:
    columns = st.columns(len(labels), gap="small")
    notes = notes or [""] * len(labels)
    semantic_colors = {"优先触达": "#E11D48", "持续观察": "#F59E0B", "低频培育": "#2563EB"}
    palette = ["#2563EB", "#4F46E5", "#F59E0B", "#E11D48"]
    for index, (column, label, value, note) in enumerate(zip(columns, labels, values, notes)):
        with column:
            color = semantic_colors.get(label, palette[index % len(palette)])
            st.markdown(f"<div class='metric-card' style='border-top:4px solid {color}'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div><div class='metric-note'>{note}</div></div>", unsafe_allow_html=True)


def format_rate(value: object, digits: int = 1) -> str:
    return f"{value:.{digits}%}" if isinstance(value, (int, float)) and pd.notna(value) else "暂无"


@st.cache_data(show_spinner=False)
def funnel_frame(report: dict) -> pd.DataFrame:
    frame = pd.DataFrame(report.get("sql", {}).get("funnel", []))
    if frame.empty:
        return frame
    order = ["浏览", "搜索", "加购", "购买"]
    frame["阶段"] = pd.Categorical(frame["event_type"].map(EVENT_LABELS).fillna("其他"), categories=order, ordered=True)
    frame = frame.sort_values("阶段")
    frame["用户数"] = frame["users"].astype(int)
    frame["整体转化率"] = frame["用户数"] / max(int(frame["用户数"].iloc[0]), 1)
    frame["阶段转化率"] = frame["用户数"].div(frame["用户数"].shift(1)).fillna(1)
    frame["标注"] = frame.apply(lambda row: f"{row['用户数']:,}（{row['整体转化率']:.1%}）", axis=1)
    return frame


@st.cache_data(show_spinner=False)
def rfm_summary(customers: pd.DataFrame) -> pd.DataFrame:
    counts = customers.user_segment.value_counts().rename_axis("用户分层").reset_index(name="人数")
    counts = counts.sort_values("人数", ascending=False)
    counts["占比"] = counts["人数"] / max(len(customers), 1)
    counts["标注"] = counts.apply(lambda row: f"{row['人数']:,} 人 · {row['占比']:.1%}", axis=1)
    largest_segment = counts["用户分层"].iloc[0]
    counts["客群类型"] = counts["用户分层"].map(
        lambda value: "最大客群" if value == largest_segment else "高意向待转化" if "高意向加购" in value else "其他分层"
    )
    return counts


@st.cache_data(show_spinner=False)
def customer_distribution(customers: pd.DataFrame) -> pd.DataFrame:
    return customers.groupby(["user_segment", "recommendation_priority"]).size().rename("人数").reset_index().rename(
        columns={"user_segment": "用户分层", "recommendation_priority": "触达优先级"}
    )


@st.cache_data(show_spinner=False)
def filtered_customer_top50(
    customers: pd.DataFrame, segment: str, priority: str, query: str
) -> pd.DataFrame:
    filtered = customers
    if segment != "全部分层":
        filtered = filtered.loc[filtered.user_segment.eq(segment)]
    if priority != "全部优先级":
        filtered = filtered.loc[filtered.recommendation_priority.eq(priority)]
    if query:
        filtered = filtered.loc[
            filtered.customer_id.astype(str).str.contains(query, case=False, regex=False)
        ]
    return filtered.nlargest(50, "purchase_probability_7d").reset_index(drop=True)


def render_funnel(report: dict) -> None:
    frame = funnel_frame(report)
    if frame.empty:
        st.info("暂无顺序漏斗结果。")
        return
    order = ["浏览", "搜索", "加购", "购买"]
    base = alt.Chart(frame)
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("阶段:N", sort=order, title=None, axis=alt.Axis(labelLimit=100)),
        x=alt.X("用户数:Q", title="到达用户数", scale=alt.Scale(domainMin=0)),
        color=alt.Color("阶段:N", scale=alt.Scale(domain=order, range=["#2563EB", "#6366F1", "#F59E0B", "#E11D48"]), legend=None),
        tooltip=["阶段:N", alt.Tooltip("用户数:Q", format=","), alt.Tooltip("阶段转化率:Q", format=".1%"), alt.Tooltip("整体转化率:Q", format=".1%")],
    )
    labels = base.mark_text(align="left", baseline="middle", dx=6, color="#344B52", fontSize=12).encode(y=alt.Y("阶段:N", sort=order), x="用户数:Q", text="标注:N")
    show_chart(style_chart((bars + labels).properties(height=205, padding={"right": 100})))
    show_table(frame[["阶段", "用户数", "阶段转化率", "整体转化率"]].assign(阶段转化率=lambda x: x["阶段转化率"].map(format_rate), 整体转化率=lambda x: x["整体转化率"].map(format_rate)), 200)


def render_overview(report: dict, customers: pd.DataFrame) -> None:
    summary = report.get("business_summary", {})
    test_tree = report.get("model", {}).get("models", {}).get("tree", {}).get("test", {})
    start, end = report.get("event_range", ["", ""])
    st.caption(f"样本范围 {start[:10]} 至 {end[:10]} UTC · 历史离线观察性评估")
    metric_cards(["分析用户数", "测试集 PR-AUC", "Top-10% 召回率", "Top-10% 提升倍数"],
                 [f"{report.get('users', 0):,}", f"{test_tree.get('pr_auc', 0):.4f}", format_rate(summary.get("top_k_recall")), f"{summary.get('lift_at_10', 0):.2f}×"],
                 [f"{report.get('rows', 0):,} 条事件", f"ROC-AUC {test_tree.get('roc_auc', 0):.4f}", f"精确率 {format_rate(summary.get('top_k_precision'), 2)}", f"基准购买率 {format_rate(summary.get('baseline_positive_rate'), 2)}"])
    st.markdown("<div class='steps'><div><b>1</b><span>数据契约与 SQLite 漏斗</span></div><div><b>2</b><span>30 天滑窗与 7 天无泄漏切分</span></div><div><b>3</b><span>逻辑回归 / LightGBM 与 SHAP 解释</span></div><div><b>4</b><span>RFM 分层与优先触达名单</span></div></div>", unsafe_allow_html=True)
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        section("SQLite 顺序转化漏斗")
        render_funnel(report)
    with right:
        section("RFM 用户分层分布")
        counts = rfm_summary(customers)
        segment_order = counts.sort_values("人数", ascending=False)["用户分层"].tolist()
        base = alt.Chart(counts)
        segment_colors = ["#64748B", "#F59E0B", "#2563EB", "#6366F1", "#EC4899", "#E11D48", "#0EA5E9"]
        chart = base.mark_bar(size=18, cornerRadiusEnd=4).encode(y=alt.Y("用户分层:N", sort=segment_order, title=None), x=alt.X("人数:Q", title="人数"), color=alt.Color("用户分层:N", scale=alt.Scale(domain=["浅层浏览访客", "高意向加购待转化", "高频复购", "稳健回购", "待唤醒", "沉睡客户", "其他行为待转化"], range=segment_colors), legend=None), tooltip=["用户分层:N", alt.Tooltip("人数:Q", format=","), alt.Tooltip("占比:Q", format=".1%")])
        labels = base.mark_text(align="left", dx=5).encode(y=alt.Y("用户分层:N", sort=segment_order), x="人数:Q", text="标注:N")
        show_chart(style_chart((chart + labels).properties(height=350, padding={"right": 45})))
        st.caption("RFM 分层刻画历史行为代理，不等同于已知客户价值。")


@st.fragment
def render_behavior_trend(behavior: dict) -> None:
    section("行为趋势")
    trend_mode = st.radio("趋势口径", ["周度活跃用户趋势（高意向：搜索/加购/购买）", "全量事件日趋势（含浏览）"], horizontal=True, label_visibility="collapsed")
    if trend_mode.startswith("周度"):
        trend = _read_table("behavior_trend.parquet")
        if not trend.empty:
            trend["行为"] = trend["event_name"].replace(EVENT_LABELS).map(lambda value: value if value in EVENT_LABELS.values() else "其他")
            trend = trend.loc[trend["行为"].isin(["搜索", "加购", "购买"])]
            chart = alt.Chart(trend).mark_line(point=True, strokeWidth=2).encode(x=alt.X("week:T", title="周"), y=alt.Y("customers:Q", title="活跃用户数"), color=alt.Color("行为:N", title="行为", scale=alt.Scale(domain=["搜索", "加购", "购买"], range=["#2563EB", "#F59E0B", "#E11D48"])), tooltip=[alt.Tooltip("week:T", title="周", format="%Y-%m-%d"), "行为:N", alt.Tooltip("customers:Q", title="活跃用户", format=",")]).properties(height=300)
            show_chart(style_chart(chart))
    else:
        rows = behavior.get("daily_trend", [])
        trend = pd.DataFrame(rows)
        if not trend.empty:
            trend["date"] = pd.to_datetime(trend["date"])
            trend = trend.melt(id_vars="date", var_name="event_type", value_name="事件数")
            trend["行为"] = trend["event_type"].map(EVENT_LABELS).fillna("其他")
            chart = alt.Chart(trend).mark_line().encode(x=alt.X("date:T", title="日期"), y=alt.Y("事件数:Q", title="事件数"), color=alt.Color("行为:N", title="行为"), tooltip=["date:T", "行为:N", alt.Tooltip("事件数:Q", format=",")]).properties(height=300)
            show_chart(style_chart(chart))


@st.fragment
def render_behavior_paths() -> None:
    section("相邻行为流转")
    exclude = st.checkbox("排除同类连续重复事件（如 浏览 → 浏览）", value=True)
    paths = _read_table("behavior_paths.parquet")
    if not paths.empty:
        if exclude:
            paths = paths.loc[~paths.is_same_event]
        paths["路径"] = paths["path"].map(lambda path: " → ".join(EVENT_LABELS.get(item, item) for item in path.split(" → ")))
        paths = paths.sort_values(["occurrences", "path"], ascending=[False, True]).head(10)
        chart = alt.Chart(paths).mark_bar(size=16, cornerRadiusEnd=4, color="#2563EB").encode(y=alt.Y("路径:N", sort="-x", title=None), x=alt.X("occurrences:Q", title="次数"), tooltip=["路径:N", alt.Tooltip("occurrences:Q", format=",")]).properties(height=290)
        labels = alt.Chart(paths).mark_text(align="left", dx=5, color="#334155").encode(y=alt.Y("路径:N", sort="-x"), x="occurrences:Q", text=alt.Text("occurrences:Q", format=","))
        show_chart(style_chart((chart + labels).properties(padding={"right": 45})))


def render_behavior(report: dict, behavior: dict) -> None:
    render_behavior_trend(behavior)
    left, right = st.columns(2)
    with left:
        section("活跃层级与购买率")
        activity = pd.DataFrame(behavior.get("activity_purchase", []))
        if not activity.empty:
            col = "activity_group" if "activity_group" in activity else "activity_level"
            activity["活跃层级"] = activity[col].map(ACTIVITY_LABELS).fillna(activity[col])
            activity["购买率"] = activity["mean"]
            activity["人数"] = activity["count"]
            order = ["低活跃", "中活跃", "高活跃"]
            base = alt.Chart(activity)
            bars = base.mark_bar(size=38, cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(x=alt.X("活跃层级:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("购买率:Q", axis=alt.Axis(format=".1%")), color=alt.Color("活跃层级:N", scale=alt.Scale(domain=order, range=["#94A3B8", "#F59E0B", "#2563EB"]), legend=None), tooltip=["活跃层级:N", alt.Tooltip("人数:Q", format=","), alt.Tooltip("购买率:Q", format=".2%")])
            text = base.mark_text(dy=-7).encode(x=alt.X("活跃层级:N", sort=order), y="购买率:Q", text=alt.Text("购买率:Q", format=".2%"))
            mean_rule = alt.Chart(pd.DataFrame({"购买率": [activity["购买率"].mean()]})).mark_rule(strokeDash=[5, 4], color="#F59E0B").encode(y="购买率:Q")
            show_chart(style_chart((bars + text + mean_rule).properties(height=250)))
            association = cart_association()
            if association:
                p_value = association.get("p_value")
                p_text = "＜1e-300（数值下溢）" if p_value == 0 else f"{p_value:.2e}" if isinstance(p_value, (int, float)) else "暂无"
                st.caption(f"有加购与无加购人群的卡方关联检验 p 值为 {p_text}，属于观察性关联结果。")
    with right:
        render_behavior_paths()
    section("D7 活跃留存")
    retention = retention_without_censoring()
    if not retention.empty:
        mean_rate = retention["retention_rate_7d"].mean()
        area = alt.Chart(retention).mark_area(color="#93C5FD", opacity=0.08).encode(x="cohort_date:T", y="retention_rate_7d:Q")
        chart = alt.Chart(retention).mark_line(point=True, color="#2563EB").encode(x=alt.X("cohort_date:T", title="队列日期"), y=alt.Y("retention_rate_7d:Q", title="D7 留存率", axis=alt.Axis(format=".1%")), tooltip=[alt.Tooltip("cohort_date:T", format="%Y-%m-%d"), alt.Tooltip("retention_rate_7d:Q", format=".1%"), alt.Tooltip("cohort_users:Q", format=",")]).properties(height=260)
        rule = alt.Chart(pd.DataFrame({"留存率": [mean_rate]})).mark_rule(strokeDash=[5, 4], color="#F59E0B").encode(y="留存率:Q")
        show_chart(style_chart(area + chart + rule))
        st.caption(f"平均 D7 留存率 {mean_rate:.1%}。已剔除末尾 7 天尚不足完整 7 日观察窗的右删失队列，避免留存率人为归零。")


def render_model(report: dict) -> None:
    model = report.get("model", {})
    models = model.get("models", {})
    split = model.get("split", {})
    section("按时间隔离的训练、验证与测试快照")
    metric_cards(["训练快照", "验证快照", "测试快照"], [f"{split.get('train_rows', 0):,}", f"{split.get('valid_rows', 0):,}", f"{split.get('test_rows', 0):,}"], ["训练期", "验证期", "按 cutoff 升序切分并隔离 7 天标签窗口"])
    rows = []
    for model_name, values in models.items():
        row = {"模型": MODEL_LABELS.get(model_name, model_name)}
        for part, label in (("validation", "验证"), ("test", "测试")):
            metrics = values.get(part, {})
            for key, title in (("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("precision_at_10", "Top-10% 精确率"), ("recall_at_10", "Top-10% 召回率"), ("brier", "Brier")):
                value = metrics.get(key)
                row[f"{label}{title}"] = format_rate(value, 2) if "率" in title else (f"{value:.4f}" if isinstance(value, (int, float)) else "暂无")
            row[f"{label}Lift@10%"] = f"{metrics.get('precision_at_10', 0) / max(metrics.get('positive_rate', 0), 1e-12):.2f}×"
        rows.append(row)
    section("模型对比")
    comparison = pd.DataFrame(rows)[["模型", "验证PR-AUC", "测试ROC-AUC", "测试PR-AUC", "测试Top-10% 精确率", "测试Top-10% 召回率", "测试Lift@10%", "测试Brier"]]
    show_table(comparison, 160)
    left, right = st.columns(2)
    with left:
        section("测试集校准可靠性")
        calibration = []
        for name, values in models.items():
            calibration.extend([{**row, "模型": MODEL_LABELS.get(name, name)} for row in values.get("test", {}).get("calibration_curve", [])])
        if calibration:
            data = pd.DataFrame(calibration)
            line = alt.Chart(data).mark_line(point=True).encode(x=alt.X("mean_predicted:Q", title="平均预测概率", axis=alt.Axis(format="%")), y=alt.Y("fraction_positive:Q", title="实际购买率", axis=alt.Axis(format="%")), color=alt.Color("模型:N", scale=alt.Scale(domain=["逻辑回归", "LightGBM"], range=["#F59E0B", "#2563EB"])), tooltip=["模型:N", alt.Tooltip("mean_predicted:Q", format=".2%"), alt.Tooltip("fraction_positive:Q", format=".2%")])
            perfect = alt.Chart(pd.DataFrame({"x": [0, 0.05], "y": [0, 0.05]})).mark_line(strokeDash=[5, 4], color="#94A3B8").encode(x="x:Q", y="y:Q")
            show_chart(style_chart((line + perfect).properties(height=260)))
    with right:
        section("测试集时间稳定性")
        stability = []
        for name, values in models.items():
            stability.extend([{**row, "模型": MODEL_LABELS.get(name, name)} for row in values.get("test", {}).get("time_segments", [])])
        if stability:
            data = pd.DataFrame(stability)
            data["时间段"] = pd.to_datetime(data["time_segment"]).dt.strftime("%m-%d")
            chart = alt.Chart(data).mark_line(point=True).encode(x=alt.X("时间段:N", title="测试期窗口"), y=alt.Y("pr_auc:Q", title="PR-AUC"), color=alt.Color("模型:N", scale=alt.Scale(domain=["逻辑回归", "LightGBM"], range=["#F59E0B", "#2563EB"])), tooltip=["模型:N", "时间段:N", alt.Tooltip("pr_auc:Q", format=".3f"), alt.Tooltip("positive_rate:Q", format=".2%")]).properties(height=260)
            show_chart(style_chart(chart))
    section("特征消融")
    ablation = []
    for name, values in model.get("feature_ablation", {}).items():
        test = values.get("test", {}) if isinstance(values, dict) else {}
        if test:
            ablation.append({"方案": ABLATION_LABELS.get(name, name), "PR-AUC": f"{test.get('pr_auc', 0):.4f}", "Top-10% 精确率": format_rate(test.get("precision_at_10"), 2), "Top-10% 召回率": format_rate(test.get("recall_at_10"), 2)})
    if ablation:
        show_table(pd.DataFrame(ablation), 130)
    left, right = st.columns(2)
    with left:
        section("SHAP 全局特征重要性 Top-12")
        importance = model.get("explanation", {}).get("global_importance", [])[:12]
        if importance:
            data = pd.DataFrame(importance)
            data["特征"] = data["feature"].map(FEATURE_LABELS).fillna("其他特征")
            chart = alt.Chart(data).mark_bar(size=16, cornerRadiusEnd=4, color="#2563EB").encode(y=alt.Y("特征:N", sort="-x", title=None, axis=alt.Axis(labelLimit=180)), x=alt.X("importance:Q", title="平均绝对 SHAP 值"), tooltip=["特征:N", alt.Tooltip("importance:Q", format=".4f")]).properties(height=340)
            labels = alt.Chart(data).mark_text(align="left", dx=5, color="#334155").encode(y=alt.Y("特征:N", sort="-x"), x="importance:Q", text=alt.Text("importance:Q", format=".4f"))
            show_chart(style_chart((chart + labels).properties(padding={"right": 45})))
    with right:
        section("逻辑回归调整后 OR 与 VIF")
        stats = report.get("statistics", {})
        vif = {item["feature"]: item.get("vif") for item in stats.get("vif", {}).get("features", [])}
        rows = []
        for item in stats.get("features", []):
            ci = item.get("ci95_or") or [None, None]
            unstable = any(value is not None and (value > 1e6 or value < 1e-6) for value in ci)
            v = vif.get(item["feature"])
            rows.append({"特征": FEATURE_LABELS.get(item["feature"], "其他特征"), "OR": f"{item.get('odds_ratio', 0):.3f}", "OR 95% 区间": "共线不稳（VIF=∞）" if unstable else f"[{ci[0]:.3f}, {ci[1]:.3f}]", "VIF": "∞（完全共线）" if v is None else f"{v:.2f}"})
        if rows:
            show_table(pd.DataFrame(rows), 680)
            st.caption("净加购次数 = 加购次数 − 移出购物车次数构成严格线性组合，因此相关项 VIF 为无穷且单变量 OR 区间发散；其余特征 VIF 均不高于 5.43，系数推断需注意共线边界。")


def _request_ai_answer(question: str) -> None:
    st.session_state.selected_ai_prompt = question
    st.session_state.custom_ai_question = question


def _generate_ai_answer(question: str) -> None:
    st.session_state.custom_ai_question = question
    st.session_state.ai_answer_request = "global"


def _request_customer_prompt(question: str, prompt_index: int) -> None:
    st.session_state.selected_customer_prompt = question
    st.session_state[f"custom_customer_question_input_{prompt_index}"] = question


def _request_customer_answer(question_key: str) -> None:
    st.session_state.ai_customer_question = st.session_state[question_key]
    st.session_state.ai_answer_request = "profile"


def render_customer_profile(customers: pd.DataFrame) -> tuple[str, dict] | None:
    if customers.empty:
        st.info("当前筛选没有匹配客户。")
        return None
    options = customers.customer_id.astype(str).tolist()
    chosen = st.selectbox("选择客户画像", options, format_func=lambda cid: _customer_option(customers, cid))
    row = customers.loc[customers.customer_id.astype(str).eq(chosen)].iloc[0]
    section("客户画像")
    segment_base = customers.groupby("user_segment").purchase_probability_7d.mean().get(row.user_segment)
    metrics = ["RFM 用户分层", "触达优先级", "未来 7 日购买倾向", "近 30 日行为频次", "近 7 日行为频次"]
    values = [str(row.user_segment), str(row.recommendation_priority), format_rate(row.purchase_probability_7d), f"浏览 {int(row.view_count)} · 加购 {int(row.add_to_cart_count)}", f"浏览 {int(row.recent_7d_views)} · 加购 {int(row.recent_7d_add_to_cart)}"]
    metric_cards(metrics, values, ["", "", "模型排序分数，不代表因果增量", f"活跃 {int(row.active_days)} 天", f"最近交互 {row.days_since_last_event:.1f} 天"])
    profile = {key: row.get(key) for key in ("user_segment", "recommendation_priority", "purchase_probability_7d", "view_count", "add_to_cart_count", "rfm_frequency", "active_days", "days_since_last_event", "recent_7d_views", "recent_7d_add_to_cart")}
    profile["segment_baseline"] = segment_base
    profile["recent_7d_activity_ratio"] = row.recent_7d_activity_ratio
    st.caption("同分层基准为该分层客户未来 7 日倾向均值，仅作描述性参照。")
    return chosen, profile


def render_ai_assistant(report: dict, behavior: dict, profile: dict) -> None:
    section("AI 运营决策助手")
    config = load_ai_config()
    domain = config.base_url.split("/")[2] if "://" in config.base_url else config.base_url
    with st.container(border=True):
        mode = "在线 AI" if config.ready else "本地摘要 fallback"
        source_labels = {"AI_*": "环境变量配置", "OPENAI_*": "OpenAI 兼容配置"}
        source_label = source_labels.get(config.source, config.source) if config.ready else "本地离线摘要"
        st.markdown(
            f"<span class='badge {'blue-badge' if config.ready else 'violet-badge'}'>{mode}</span>"
            f"　模型：{config.model or '未配置'} · 服务域名：{domain} · 超时：{config.timeout_seconds:g} 秒 · 配置来源：{source_label}",
            unsafe_allow_html=True,
        )
    global_tab, profile_tab = st.tabs(["全局增长策略问答", "单客画像 AI 解读"])
    prompts = ["当前漏斗最大流失环节和优化方向是什么？", "LightGBM 相比逻辑回归在 Top-10% 触达上优势在哪？", "如何针对不同 RFM 分层制定差异化触达优先级？", "为什么净加购相关特征 VIF 为无穷大？业务解释要注意什么？"]
    with global_tab:
        st.session_state.setdefault("selected_ai_prompt", prompts[0])
        st.session_state.setdefault("custom_ai_question", prompts[0])
        for row_index in range(2):
            columns = st.columns(2)
            for column_index, column in enumerate(columns):
                prompt_index = row_index * 2 + column_index
                with column:
                    st.button(
                        prompts[prompt_index], key=f"ai_prompt_{prompt_index}", width="stretch",
                        type="primary" if st.session_state.selected_ai_prompt == prompts[prompt_index] else "secondary",
                        on_click=_request_ai_answer, args=(prompts[prompt_index],),
                    )
        st.caption(f"当前已选问题：{st.session_state.selected_ai_prompt}")
        st.text_input("自定义提问", key="custom_ai_question")
        st.button("生成 AI 运营解读", type="primary", on_click=_generate_ai_answer, args=(st.session_state.custom_ai_question,))
        if st.session_state.get("ai_answer_request") == "global":
            st.session_state.ai_answer_request = None
            with st.spinner("正在调用 AI 生成精炼运营解读..."):
                retention = retention_without_censoring()
                retention_mean = retention["retention_rate_7d"].mean() if not retention.empty else None
                ai_report = {**report, "behavior_details": behavior, "retention_summary": retention_mean, "cart_association": cart_association()}
                st.session_state.ai_answer = interpret_report(ai_report, st.session_state.custom_ai_question)
                st.session_state.ai_answer_kind = "global"
        if st.session_state.get("ai_answer_kind") == "global":
            answer = st.session_state.ai_answer
            source = "本地结构化摘要（离线/回退）" if answer.startswith(("当前使用本地结构化摘要", "在线 AI 暂不可用")) else f"在线模型生成 · {config.model}"
            with st.container(key="ai_global_answer"):
                st.markdown(f"<span class='badge blue-badge'>{source}</span>", unsafe_allow_html=True)
                st.markdown(answer)
        else:
            st.caption(static_summary(report))
    with profile_tab:
        customer_prompts = ["该客户为什么被归入当前触达优先级？", "结合近期浏览与加购行为，下一步建议怎么触达？", "对比同分层基准，这位客户的转化机会和风险点在哪？", "为什么离线预测分数不能直接等同于发券增量？"]
        st.session_state.setdefault("selected_customer_prompt", customer_prompts[0])
        selected_prompt_index = customer_prompts.index(st.session_state.selected_customer_prompt)
        question_key = f"custom_customer_question_input_{selected_prompt_index}"
        st.session_state.setdefault(question_key, st.session_state.selected_customer_prompt)
        st.caption(f"当前选中：{profile.get('customer_id', '客户')} · {profile.get('user_segment')} · 倾向 {format_rate(profile.get('purchase_probability_7d'))}")
        for row_index in range(2):
            columns = st.columns(2)
            for column_index, column in enumerate(columns):
                prompt_index = row_index * 2 + column_index
                with column:
                    st.button(
                        customer_prompts[prompt_index], key=f"customer_ai_prompt_{prompt_index}", width="stretch",
                        type="primary" if st.session_state.selected_customer_prompt == customer_prompts[prompt_index] else "secondary",
                        on_click=_request_customer_prompt, args=(customer_prompts[prompt_index], prompt_index),
                    )
        st.caption(f"当前已选问题：{st.session_state.selected_customer_prompt}")
        st.text_input("补充/自定义提问", key=question_key)
        st.button("生成单客画像 AI 解读", type="primary", on_click=_request_customer_answer, args=(question_key,))
        if st.session_state.get("ai_answer_request") == "profile":
            st.session_state.ai_answer_request = None
            with st.spinner("正在调用 AI 生成精炼运营解读..."):
                st.session_state.ai_answer = interpret_customer_profile(profile, st.session_state.ai_customer_question)
                st.session_state.ai_answer_kind = "profile"
        if st.session_state.get("ai_answer_kind") == "profile":
            answer = st.session_state.ai_answer
            source = "本地结构化摘要（离线/回退）" if answer.startswith(("当前使用本地结构化摘要", "在线 AI 暂不可用")) else f"在线模型生成 · {config.model}"
            with st.container(key="ai_profile_answer"):
                st.markdown(f"<span class='badge blue-badge'>{source}</span>", unsafe_allow_html=True)
                st.markdown(answer)


@st.fragment
def render_operations(report: dict, customers: pd.DataFrame, behavior: dict) -> None:
    if customers.empty:
        st.info("暂无客户画像数据。")
        return
    segment_values = ["全部分层", *sorted(customers.user_segment.dropna().unique())]
    priority_values = ["全部优先级", *PRIORITIES]
    with st.sidebar:
        st.markdown("### 运营筛选")
        segment = st.selectbox("RFM 用户分层", segment_values)
        priority = st.selectbox("触达优先级", priority_values)
        query = st.text_input("搜索客户编号")
    filtered = filtered_customer_top50(customers, segment, priority, query.strip())
    counts = customers.recommendation_priority.value_counts()
    metric_cards(["优先触达", "持续观察", "低频培育"], [f"{counts.get(name, 0):,} 人" for name in PRIORITIES])
    section("分层与触达优先级交叉分布")
    distribution = customer_distribution(customers)
    chart = alt.Chart(distribution).mark_bar(size=18, cornerRadiusEnd=4).encode(x=alt.X("人数:Q", title="人数"), y=alt.Y("用户分层:N", sort="-x", title=None), color=alt.Color("触达优先级:N", sort=PRIORITIES, scale=alt.Scale(domain=PRIORITIES, range=["#E11D48", "#F59E0B", "#CBD5E1"])), tooltip=["用户分层:N", "触达优先级:N", alt.Tooltip("人数:Q", format=",")]).properties(height=250)
    show_chart(style_chart(chart))
    section("高意向客户名单")
    view_columns = [name for name in CUSTOMER_LABELS if name in filtered]
    view = filtered[view_columns].rename(columns=CUSTOMER_LABELS).copy()
    if "未来 7 日购买倾向" in view:
        view["未来 7 日购买倾向"] = view["未来 7 日购买倾向"].map(lambda value: format_rate(value))
    if "距上次购买天数" in view:
        view["距上次购买天数"] = view["距上次购买天数"].map(lambda value: f"{value:.1f}" if pd.notna(value) else "暂无")
    show_table(view, 380)
    profile_result = render_customer_profile(filtered)
    if profile_result is not None:
        chosen, profile = profile_result
        if st.session_state.get("ai_profile_customer_id") != chosen:
            st.session_state.ai_profile_customer_id = chosen
            if st.session_state.get("ai_answer_kind") == "profile":
                st.session_state.ai_answer_kind = None
        profile["customer_id"] = chosen
        render_ai_assistant(report, behavior, profile)


def _customer_option(frame: pd.DataFrame, customer_id: str) -> str:
    row = frame.loc[frame.customer_id.astype(str).eq(customer_id)].iloc[0]
    return f"{customer_id} · {row.user_segment} · 倾向 {format_rate(row.purchase_probability_7d)}"


def main() -> None:
    st.components.v1.html("""<script>
    try {
      const doc = window.parent.document;
      doc.documentElement.lang = "zh-CN";
      doc.documentElement.translate = false;
      doc.documentElement.setAttribute("translate", "no");
      doc.documentElement.classList.add("notranslate");
      let meta = doc.querySelector('meta[name="google"]');
      if (!meta) {
        meta = doc.createElement("meta");
        meta.name = "google";
        doc.head.appendChild(meta);
      }
      meta.content = "notranslate";
    } catch (error) {}
    </script>""", height=0)
    report = _read_json("growth_metrics.json")
    customers = _read_table("customers.parquet")
    behavior = _read_json("behavior_summary.json")
    if not report:
        st.warning("未找到 reports/latest/growth_metrics.json，请先生成项目分析结果。")
        st.stop()
    with st.sidebar:
        st.markdown("### :material/bolt: 用户转化与 RFM 运营")
        st.caption("RecSys 2025 · 离线评估工作台")
        with st.container(border=True):
            st.markdown("**数据口径**")
            st.caption("分析用户　146,255")
            st.caption("行为事件　1,186,904")
            st.caption("时间范围　2022-06-23 至 2022-11-09")
            st.caption("测试快照　120,659")
        page = st.radio("导航", ["项目总览", "行为与留存", "建模与解释", "用户运营与 AI"], label_visibility="collapsed")
        st.caption("指标反映历史离线观察结果，触达增量需通过对照实验验证。")
    st.markdown("""<style>
    .stApp {background:#F8FAFC;color:#0F172A}
    section[data-testid="stSidebar"] {background:#F1F5F9;border-right:1px solid #E2E8F0}
    .metric-card {background:white;border:1px solid #E2E8F0;border-radius:10px;padding:18px 20px;min-height:112px;box-shadow:0 2px 8px #0F172A0B}
    .metric-label {font-size:14px;color:#475569}.metric-value {font-size:27px;font-weight:700;color:#0F172A;margin-top:7px}.metric-note {font-size:12px;color:#64748B;margin-top:3px}
    .steps {display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0 24px}.steps div {background:white;border:1px solid #E2E8F0;border-radius:10px;padding:14px;display:flex;align-items:center;gap:10px}.steps div:nth-child(1){border-left:4px solid #2563EB}.steps div:nth-child(2){border-left:4px solid #4F46E5}.steps div:nth-child(3){border-left:4px solid #0EA5E9}.steps div:nth-child(4){border-left:4px solid #6366F1}.steps b {color:#2563EB;font-size:19px}.steps span {font-size:13px;color:#334155}
    .section-title {font-size:19px;font-weight:650;margin:10px 0 12px;color:#0F172A}.page-kicker {font-size:13px;font-weight:700;color:#475569;margin:8px 0}.badge {display:inline-block;margin-left:8px;padding:4px 9px;border-radius:999px;font-size:12px}.blue-badge {background:#EFF6FF;color:#2563EB}.violet-badge {background:#EEF2FF;color:#4F46E5}
    .st-key-ai_global_answer,.st-key-ai_profile_answer {background:#F1F5F9;border-left:3px solid #2563EB;padding:14px 18px;border-radius:8px}
    div[data-testid="stDataFrame"] {border:1px solid #E2E8F0;border-radius:10px;background:white}
    div[role="radiogroup"] label[data-checked="true"] {background:#EFF6FF;border-left:3px solid #2563EB}
    </style>""", unsafe_allow_html=True)
    if page == "项目总览":
        summary = report.get("business_summary", {})
        pr_auc = report.get("model", {}).get("models", {}).get("tree", {}).get("test", {}).get("pr_auc", 0)
        render_page_header("01", "转化总览", "用户转化分析与运营决策", f"分析用户 {report.get('users', 0):,} 人，测试集 PR-AUC {pr_auc:.4f}，Top-10% 召回率 {format_rate(summary.get('top_k_recall'))}。")
        render_overview(report, customers)
    elif page == "行为与留存":
        render_page_header("02", "行为与留存", page, "行为路径和 D7 留存用于定位观察到的流失与活跃差异。")
        render_behavior(report, behavior)
    elif page == "建模与解释":
        render_page_header("03", "建模与解释", page, "按时间隔离的测试窗用于比较排序、校准和稳定性。")
        render_model(report)
    else:
        render_page_header("04", "人群与 AI", page, "优先触达名单按模型倾向排序，运营增量仍需实验验证。")
        render_operations(report, customers, behavior)


if __name__ == "__main__":
    main()
