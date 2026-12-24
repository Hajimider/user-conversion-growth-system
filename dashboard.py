from __future__ import annotations

import html
import json
import math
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

EVENT_LABELS = {
    "view": "浏览",
    "search": "搜索",
    "add_to_cart": "加购",
    "remove_from_cart": "移出购物车",
    "purchase": "购买",
}
ACTIVITY_LABELS = {"low": "低活跃", "medium": "中活跃", "high": "高活跃"}
MODEL_LABELS = {"logistic": "逻辑回归", "tree": "LightGBM"}
FEATURE_LABELS = {
    "view_count": "近 30 日浏览次数",
    "search_count": "近 30 日搜索次数",
    "add_to_cart_count": "近 30 日加购次数",
    "remove_from_cart_count": "近 30 日移出购物车次数",
    "purchase_count": "近 30 日购买次数",
    "active_days": "近 30 日活跃天数",
    "unique_items": "近 30 日去重商品数",
    "days_since_last_event": "距最近交互天数",
    "recent_7d_views": "近 7 日浏览次数",
    "recent_7d_searches": "近 7 日搜索次数",
    "recent_7d_add_to_cart": "近 7 日加购次数",
    "recent_7d_remove_from_cart": "近 7 日移出购物车次数",
    "recent_7d_purchases": "近 7 日购买次数",
    "recent_7d_activity_ratio": "近 7 日活跃占比",
    "cart_to_view_ratio": "加购/浏览比率",
    "purchase_to_view_ratio": "购买/浏览比率",
    "net_add_to_cart": "净加购次数（加购−移出）",
    "mean_price_bucket_30d": "近 30 日平均价格桶",
    "max_price_bucket_30d": "近 30 日最高价格桶",
    "price_bucket_spread": "近 30 日价格桶跨度（最高−均值）",
    "unique_categories_30d": "近 30 日去重类目数",
}
CUSTOMER_LABELS = {
    "customer_id": "客户编号",
    "user_segment": "RFM 用户分层",
    "propensity_band": "购买倾向分位带",
    "recommendation_priority": "触达优先级",
    "purchase_probability_7d": "未来 7 日购买倾向",
    "recommended_action": "建议动作",
    "frequency_cap_note": "频控提示",
    "view_count": "近 30 日浏览",
    "add_to_cart_count": "近 30 日加购",
    "rfm_frequency": "近 30 日购买频次",
    "days_since_last_purchase_30d": "距近 30 日最近购买天数",
    "days_since_last_purchase_all": "距历史最近购买天数",
    "active_days": "活跃天数",
}
PRIORITIES = ["优先触达", "持续观察", "低频培育"]
NAV_PAGES = ["项目总览", "行为与留存", "建模与解释", "用户运营与 AI"]

# Executive Growth SaaS palette: Deep Tech Navy + Royal Blue + Emerald
NAVY = "#0B2545"
PRIMARY = "#2563EB"
PRIMARY_DARK = "#1D4ED8"
EMERALD = "#059669"
EMERALD_BRIGHT = "#10B981"
SKY = "#0EA5E9"
SKY_MID = "#60A5FA"
SKY_SOFT = "#93C5FD"
BLUE_STEEL = "#6488B4"
AMBER = "#D97706"
AMBER_BRIGHT = "#F59E0B"
CORAL = "#E11D48"
SLATE = "#475569"
MUTED = "#7B95B8"
GRID = "#E8EFF7"
BORDER = "#DCE5F2"
PRIORITY_COLORS = [CORAL, AMBER_BRIGHT, SKY_SOFT]
PRIORITY_DOTS = {"优先触达": CORAL, "持续观察": AMBER_BRIGHT, "低频培育": SKY}
VALUE_ACCENTS = {"Top-10% 提升倍数": EMERALD}
CHART_FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif"

st.set_page_config(
    page_title="电商用户转化分析与运营决策",
    page_icon=":material/analytics:",
    layout="wide",
)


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
    return retention


def retention_without_censoring() -> pd.DataFrame:
    path = REPORT_DIR / "retention.parquet"
    return _retention_without_censoring(path.stat().st_mtime_ns if path.exists() else None)


@st.cache_data(show_spinner=False)
def _cart_association(modified_ns: int | None) -> dict:
    from src.statistics.analysis import compare_add_to_cart
    from src.features.windows import time_split

    snapshots = read_table("snapshots.parquet", modified_ns)
    if snapshots.empty:
        return {}
    try:
        train, _, _ = time_split(snapshots)
    except (ValueError, KeyError):
        return {}
    return compare_add_to_cart(train) if not train.empty else {}


def cart_association() -> dict:
    cached = _read_json("cart_association.json")
    if cached:
        return cached
    path = REPORT_DIR / "snapshots.parquet"
    return _cart_association(path.stat().st_mtime_ns if path.exists() else None)


def style_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(font=CHART_FONT, background="#FFFFFF")
        .configure_view(strokeOpacity=0)
        .configure_axis(
            gridColor=GRID,
            gridDash=[3, 3],
            domainColor="#CBD5E1",
            tickColor="#CBD5E1",
            labelColor=SLATE,
            titleColor="#334155",
            labelFontSize=11,
            titleFontSize=11,
            titleFontWeight=500,
            titlePadding=8,
            labelPadding=6,
        )
        .configure_legend(
            labelColor="#475569",
            titleColor="#334155",
            labelFontSize=11,
            titleFontSize=11,
            symbolSize=64,
            orient="top",
            direction="horizontal",
            padding=4,
            offset=6,
        )
    )


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='page-header'>"
        f"<h1 class='page-title'>{html.escape(title)}</h1>"
        f"<div class='page-subtitle'>{html.escape(subtitle)}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def card_header(title: str, subtitle: str = "") -> None:
    sub_html = f"<div class='card-subtitle'>{html.escape(subtitle)}</div>" if subtitle else ""
    st.markdown(
        f"<div class='card-head'>"
        f"<div class='card-title'>{html.escape(title)}</div>"
        f"{sub_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def metric_cards(labels: list[str], values: list[str], notes: list[str] | None = None, *, compact: bool = False) -> None:
    columns = st.columns(len(labels), gap="small")
    notes = notes or [""] * len(labels)
    compact_cls = " kpi-card-compact" if compact else ""
    for column, label, value, note in zip(columns, labels, values, notes):
        dot_color = PRIORITY_DOTS.get(label)
        dot_html = f"<span class='status-dot' style='background:{dot_color}'></span>" if dot_color else ""
        accent = VALUE_ACCENTS.get(label)
        val_style = f" style='color:{accent}'" if accent else ""
        note_html = f"<div class='kpi-note'>{html.escape(note)}</div>" if note else "<div class='kpi-note'>&nbsp;</div>"
        with column:
            st.markdown(
                f"<div class='kpi-card{compact_cls}'>"
                f"<div class='kpi-label'>{dot_html}{html.escape(label)}</div>"
                f"<div class='kpi-value'{val_style}>{html.escape(value)}</div>"
                f"{note_html}"
                f"</div>",
                unsafe_allow_html=True,
            )


def show_table(
    frame: pd.DataFrame,
    height: int | str = 320,
    column_config: dict | None = None,
) -> None:
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        height=height,
        column_config=column_config,
    )


def format_rate(value: object, digits: int = 1) -> str:
    return f"{value:.{digits}%}" if isinstance(value, (int, float)) and pd.notna(value) else "暂无"


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def merged_activity_purchase_rate(activity: pd.DataFrame) -> float:
    """按用户人数加权计算合并购买率。"""
    if activity.empty:
        return 0.0
    user_col = "人数" if "人数" in activity.columns else "count"
    if user_col not in activity.columns:
        return 0.0
    users = pd.to_numeric(activity[user_col], errors="coerce").fillna(0)
    total_users = float(users.sum())
    if total_users <= 0:
        return 0.0
    buyer_col = next((col for col in ("购买人数", "buyers", "sum") if col in activity.columns), None)
    if buyer_col is not None:
        total_buyers = float(pd.to_numeric(activity[buyer_col], errors="coerce").fillna(0).sum())
    else:
        rate_col = "购买率" if "购买率" in activity.columns else "mean"
        if rate_col not in activity.columns:
            return 0.0
        rates = pd.to_numeric(activity[rate_col], errors="coerce").fillna(0)
        total_buyers = float((rates * users).sum())
    return total_buyers / total_users


@st.cache_data(show_spinner=False)
def funnel_frame(report: dict) -> pd.DataFrame:
    frame = pd.DataFrame(report.get("sql", {}).get("funnel", []))
    if frame.empty:
        return frame
    order = ["浏览", "加购", "购买"]
    frame["阶段"] = pd.Categorical(frame["event_type"].map(EVENT_LABELS).fillna("其他"), categories=order, ordered=True)
    frame = frame.sort_values("阶段")
    frame["用户数"] = frame["reached_users"].astype(int)
    frame["整体转化率"] = frame["用户数"] / max(int(frame["用户数"].iloc[0]), 1)
    frame["阶段转化率"] = frame["用户数"].div(frame["用户数"].shift(1)).fillna(1)
    frame["标注"] = frame.apply(lambda row: f"{row['用户数']:,}  ({row['整体转化率']:.1%})", axis=1)
    return frame


@st.cache_data(show_spinner=False)
def rfm_summary(customers: pd.DataFrame) -> pd.DataFrame:
    if customers.empty or "user_segment" not in customers.columns:
        return pd.DataFrame(columns=["用户分层", "人数", "占比", "标注", "客群类型"])
    counts = customers.user_segment.value_counts().rename_axis("用户分层").reset_index(name="人数")
    counts = counts.sort_values("人数", ascending=False)
    counts["占比"] = counts["人数"] / max(len(customers), 1)
    counts["标注"] = counts.apply(lambda row: f"{row['人数']:,}  ({row['占比']:.1%})", axis=1)
    largest_segment = counts["用户分层"].iloc[0]
    counts["客群类型"] = counts["用户分层"].map(
        lambda value: "最大客群" if value == largest_segment else "高意向待转化" if "高意向加购" in value else "其他分层"
    )
    return counts


@st.cache_data(show_spinner=False)
def customer_distribution(customers: pd.DataFrame) -> pd.DataFrame:
    return (
        customers.groupby(["user_segment", "recommendation_priority"])
        .size()
        .rename("人数")
        .reset_index()
        .rename(columns={"user_segment": "用户分层", "recommendation_priority": "触达优先级"})
    )


def render_data_quality_card(quality: dict | None) -> None:
    if not quality:
        return
    before = quality.get("before_cleaning") or {}
    sampling = quality.get("sampling") or {}
    missing = quality.get("missing_rates") or {}
    input_rows = _finite_number(sampling.get("input_rows"))
    modulus = _finite_number(sampling.get("modulus"))
    before_rows = _finite_number(before.get("rows"))
    after_rows = _finite_number(quality.get("rows"))
    dup_removed = _finite_number(quality.get("duplicate_rows_removed"))
    dup_rate = _finite_number(before.get("duplicate_rate"))
    items = _finite_number(quality.get("items"))
    item_missing = _finite_number(missing.get("item_id"))
    session_missing = _finite_number(missing.get("session_id"))
    unknown_rows = _finite_number(quality.get("unknown_event_rows"))
    missing_ts = _finite_number(quality.get("missing_timestamp_rows"))
    anomaly_ts = _finite_number(quality.get("timestamp_anomaly_rows"))
    with st.container(border=True):
        card_header(
            "数据质量审计摘要",
            f"来源：{quality.get('source', '未知')} · 固定哈希抽样模数 {int(modulus) if modulus is not None else '—'}",
        )
        metric_cards(
            ["原始日志行数", "去重前 / 后行数", "完全重复剔除", "商品覆盖与缺失率"],
            [
                f"{int(input_rows):,}" if input_rows is not None else "暂无",
                f"{int(before_rows):,} → {int(after_rows):,}"
                if before_rows is not None and after_rows is not None
                else "暂无",
                f"{int(dup_removed):,}" if dup_removed is not None else "暂无",
                f"{int(items):,} 件商品" if items is not None else "暂无",
            ],
            [
                f"保留抽中用户全部行为（模数 {int(modulus)}）" if modulus is not None else "未提供抽样信息",
                f"未知事件 {int(unknown_rows or 0)} · 缺失/异常时间 {int((missing_ts or 0) + (anomaly_ts or 0))}",
                f"重复占比 {dup_rate:.2%}" if dup_rate is not None else "清洗后重复为 0",
                f"item_id 缺失 {item_missing:.2%} · session_id 缺失 {session_missing:.1%}"
                if item_missing is not None and session_missing is not None
                else "缺失率详见 data_quality.json",
            ],
            compact=True,
        )


def render_ab_plan_card(ab_plan: dict | None) -> None:
    if not ab_plan:
        return
    baseline_rate = _finite_number(ab_plan.get("baseline_rate"))
    mde_rel = _finite_number(ab_plan.get("minimum_detectable_relative_lift"))
    treat_rate = _finite_number(ab_plan.get("treatment_rate_assumption"))
    alpha = _finite_number(ab_plan.get("alpha"))
    power = _finite_number(ab_plan.get("power"))
    per_arm = _finite_number(ab_plan.get("per_arm_sample_size"))
    total = _finite_number(ab_plan.get("total_sample_size"))
    test_count = _finite_number(ab_plan.get("test_snapshot_count"))
    with st.container(border=True):
        card_header(
            "A/B 上线实验规划（待执行）",
            f"仅作历史离线样本量估算，不代表线上实验结论；检验快照基数 {int(test_count):,}" if test_count is not None else "仅作历史离线样本量估算，不代表线上实验结论",
        )
        metric_cards(
            ["历史基准购买率", "组级相对 MDE", "每组估算样本量", "总样本量（1:1）"],
            [
                f"{baseline_rate:.3%}" if baseline_rate is not None else "暂无",
                f"{mde_rel:.0%}" if mde_rel is not None else "暂无",
                f"{int(per_arm):,} 人" if per_arm is not None else "暂无",
                f"{int(total):,} 人" if total is not None else "暂无",
            ],
            [
                f"处理组假设 {treat_rate:.3%}" if treat_rate is not None else "暂无假设率",
                f"双侧 α={alpha:g} · 功效 {power:.0%}" if alpha is not None and power is not None else "正态近似估算",
                str(ab_plan.get("treatment") or "按模型分触达前 10%"),
                str(ab_plan.get("control") or "随机触达 10% 对照"),
            ],
            compact=True,
        )
        notes = []
        if ab_plan.get("primary_metric"):
            notes.append(f"主指标：{ab_plan['primary_metric']}")
        if ab_plan.get("stop_rule"):
            notes.append(f"停表规则：{ab_plan['stop_rule']}")
        if ab_plan.get("sample_size_limitation"):
            notes.append(f"口径提示：{ab_plan['sample_size_limitation']}")
        if notes:
            st.caption(" ｜ ".join(notes))


def render_funnel_card(report: dict) -> None:
    with st.container(border=True):
        engine_label = {"postgresql": "PostgreSQL"}.get(
            str(report.get("sql", {}).get("engine") or "").lower(),
            "PostgreSQL",
        )
        card_header("顺序转化漏斗", f"按 浏览 → 加购 → 购买 顺序统计（{engine_label}）")
        frame = funnel_frame(report)
        if frame.empty:
            st.info("没有漏斗数据。")
            return
        order = ["浏览", "加购", "购买"]
        base = alt.Chart(frame)
        bars = base.mark_bar(size=22, cornerRadiusEnd=3).encode(
            y=alt.Y("阶段:N", sort=order, title=None, axis=alt.Axis(grid=False, ticks=False, domainColor=BORDER, labelColor="#334155", labelFontSize=12)),
            x=alt.X(
                "用户数:Q",
                title="到达用户数",
                scale=alt.Scale(domainMin=0),
                axis=alt.Axis(format="~s", labelExpr="datum.value == 0 ? '0' : datum.label"),
            ),
            color=alt.Color(
                "阶段:N",
                scale=alt.Scale(domain=order, range=[SKY_MID, PRIMARY, EMERALD]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("阶段:N", title="阶段"),
                alt.Tooltip("用户数:Q", title="到达用户数", format=","),
                alt.Tooltip("阶段转化率:Q", title="阶段转化率", format=".2%"),
                alt.Tooltip("整体转化率:Q", title="整体转化率", format=".2%"),
            ],
        )
        labels = base.mark_text(align="left", baseline="middle", dx=7, color="#334155", fontSize=11.5).encode(
            y=alt.Y("阶段:N", sort=order),
            x="用户数:Q",
            text="标注:N",
        )
        st.altair_chart(
            style_chart((bars + labels).properties(height=158, padding={"top": 4, "right": 115, "left": 4, "bottom": 4})),
            width="stretch",
        )
        table_df = frame[["阶段", "用户数", "阶段转化率", "整体转化率"]].copy()
        table_df["阶段"] = table_df["阶段"].astype(str)
        show_table(
            table_df,
            height=144,
            column_config={
                "阶段": st.column_config.TextColumn("阶段", width="small"),
                "用户数": st.column_config.NumberColumn("到达用户数", format="localized"),
                "阶段转化率": st.column_config.ProgressColumn("阶段转化率", min_value=0.0, max_value=1.0, format="percent", color="blue"),
                "整体转化率": st.column_config.ProgressColumn("整体转化率", min_value=0.0, max_value=1.0, format="percent", color="green"),
            },
        )


def render_engineering_deliverables() -> None:
    """在项目总览页底部展示默认折叠的 Hive SQL 与批处理交付件预览及下载。"""
    with st.expander("工程化交付：Hive SQL 数仓迁移包 & Linux 定时批处理", expanded=False):
        hive_dir = ROOT / "sql" / "hive"
        candidates: list[Path] = []
        if hive_dir.is_dir():
            candidates.extend(sorted(hive_dir.glob("*.hql")))
        for rel in ("scripts/run_batch_pipeline.sh", "scripts/crontab.example"):
            candidate = ROOT / rel
            if candidate.is_file():
                candidates.append(candidate)

        if not candidates:
            st.info("未检测到工程化交付脚本文件（sql/hive/*.hql 或 scripts/ 批处理脚本）。")
            return

        file_map = {path.relative_to(ROOT).as_posix(): path for path in candidates}
        st.caption(
            "全部 4 份 .hql 已在本地 Docker hive-metastore（apache/hive:4.0.0）+ "
            "spark-thrift（apache/spark:3.5.6）共享 hive-warehouse 卷环境通过 Beeline 端到端实跑（4/4 PASS）；"
            "批处理脚本支持 --dry-run 安全校验。整体为离线批处理与本地集群实跑验证。"
        )
        sel_col, dl_col = st.columns([1.8, 0.55], vertical_alignment="bottom")
        with sel_col:
            selected_label = st.selectbox(
                "选择工程化交付文件",
                options=list(file_map.keys()),
                label_visibility="collapsed",
                key="engineering_deliverable_file",
            )
        selected_path = file_map[selected_label]
        try:
            content = selected_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            st.warning(f"无法读取文件 {selected_label}：{exc}")
            return
        with dl_col:
            st.download_button(
                "下载源码",
                content.encode("utf-8"),
                file_name=selected_path.name,
                mime="text/plain",
                icon=":material/download:",
                width="stretch",
                key="engineering_deliverable_download",
            )
        lang_map = {".hql": "sql", ".sh": "bash"}
        st.code(content, language=lang_map.get(selected_path.suffix, "text"))


def render_overview(report: dict, customers: pd.DataFrame, quality: dict | None = None) -> None:
    summary = report.get("business_summary", {})
    selected_name = report.get("model", {}).get("selected_model", "logistic")
    selected = report.get("model", {}).get("models", {}).get(selected_name, {}).get("test", {})
    test_pr_auc = _finite_number(selected.get("pr_auc"))
    test_roc_auc = _finite_number(selected.get("roc_auc"))
    lift_at_10 = _finite_number(summary.get("lift_at_10"))
    metric_cards(
        ["分析用户数", "测试集 PR-AUC", "Top-10% 召回率", "Top-10% 提升倍数"],
        [
            f"{report.get('users', 0):,}",
            f"{test_pr_auc:.4f}" if test_pr_auc is not None else "暂无",
            format_rate(summary.get("top_k_recall")),
            f"{lift_at_10:.2f}×" if lift_at_10 is not None else "暂无",
        ],
        [
            f"{report.get('rows', 0):,} 条行为事件",
            f"ROC-AUC {test_roc_auc:.4f} · {MODEL_LABELS.get(selected_name, selected_name)}"
            if test_roc_auc is not None
            else f"ROC-AUC 暂无 · {MODEL_LABELS.get(selected_name, selected_name)}",
            f"精确率 {format_rate(summary.get('top_k_precision'), 2)}",
            f"基准购买率 {format_rate(summary.get('baseline_positive_rate'), 2)}",
        ],
    )
    st.space(8)
    left, right = st.columns([1.08, 0.92], gap="medium")
    with left:
        render_funnel_card(report)
    with right:
        with st.container(border=True):
            card_header("RFM 用户分层分布", f"共 {len(customers):,} 位待运营客户")
            counts = rfm_summary(customers)
            if counts.empty:
                st.info("没有客户分层数据。")
                return
            segment_order = counts.sort_values("人数", ascending=False)["用户分层"].tolist()
            segment_palette = {
                "浅层浏览访客": BLUE_STEEL,
                "高意向加购待转化": EMERALD,
                "高频复购": PRIMARY_DARK,
                "稳健回购": PRIMARY,
                "待唤醒": AMBER,
                "沉睡客户": MUTED,
                "其他行为待转化": SKY,
            }
            domain = list(segment_palette.keys())
            color_range = list(segment_palette.values())
            base = alt.Chart(counts)
            chart = base.mark_bar(size=18, cornerRadiusEnd=3).encode(
                y=alt.Y(
                    "用户分层:N",
                    sort=segment_order,
                    title=None,
                    axis=alt.Axis(grid=False, ticks=False, labelOverlap=False, labelLimit=130, labelColor="#334155"),
                ),
                x=alt.X(
                    "人数:Q",
                    title="客户数",
                    axis=alt.Axis(format="~s", labelExpr="datum.value == 0 ? '0' : datum.label"),
                ),
                color=alt.Color("用户分层:N", scale=alt.Scale(domain=domain, range=color_range), legend=None),
                tooltip=[
                    alt.Tooltip("用户分层:N", title="分层"),
                    alt.Tooltip("人数:Q", title="客户数", format=","),
                    alt.Tooltip("占比:Q", title="占比", format=".2%"),
                ],
            )
            labels = base.mark_text(align="left", baseline="middle", dx=6, color="#334155", fontSize=11).encode(
                y=alt.Y("用户分层:N", sort=segment_order),
                x="人数:Q",
                text="标注:N",
            )
            st.altair_chart(
                style_chart((chart + labels).properties(height=316, padding={"top": 4, "right": 100, "left": 4, "bottom": 4})),
                width="stretch",
            )
            st.caption("注：日志没有真实金额字段，这里用历史频次和价格桶做分层代理。")
    if quality:
        st.space(8)
        render_data_quality_card(quality)
    st.space(8)
    render_engineering_deliverables()


@st.fragment
def render_behavior_trend(behavior: dict) -> None:
    with st.container(border=True):
        head_col, toggle_col = st.columns([1.2, 1.0], vertical_alignment="center")
        with head_col:
            card_header("行为趋势", "周度看搜索/加购/购买 UV，切到右侧看含浏览日量")
        with toggle_col:
            trend_mode = st.segmented_control(
                "趋势口径",
                options=["周度高意向用户", "全量事件日趋势"],
                default="周度高意向用户",
                required=True,
                label_visibility="collapsed",
                width="stretch",
                key="behavior_trend_mode",
            )
        if trend_mode == "周度高意向用户":
            trend = _read_table("behavior_trend.parquet")
            if not trend.empty:
                trend = trend.copy()
                trend["行为"] = trend["event_name"].replace(EVENT_LABELS).map(
                    lambda value: value if value in EVENT_LABELS.values() else "其他"
                )
                trend = trend.loc[trend["行为"].isin(["搜索", "加购", "购买"])]
                chart = (
                    alt.Chart(trend)
                    .mark_line(point=alt.OverlayMarkDef(size=28), strokeWidth=2)
                    .encode(
                        x=alt.X("week:T", title=None, axis=alt.Axis(format="%m-%d", grid=False, tickCount=10)),
                        y=alt.Y("customers:Q", title="周活跃用户数", axis=alt.Axis(format=",.0f")),
                        color=alt.Color(
                            "行为:N",
                            title=None,
                            sort=["购买", "加购", "搜索"],
                            scale=alt.Scale(domain=["购买", "加购", "搜索"], range=[EMERALD, AMBER, PRIMARY]),
                        ),
                        tooltip=[
                            alt.Tooltip("week:T", title="周起始", format="%Y-%m-%d"),
                            alt.Tooltip("行为:N", title="行为"),
                            alt.Tooltip("customers:Q", title="活跃用户", format=","),
                        ],
                    )
                    .properties(height=230, padding={"top": 2, "right": 12, "left": 4, "bottom": 4})
                )
                st.altair_chart(style_chart(chart), width="stretch")
                week_parts = []
                weekly_rule = str(behavior.get("weekly_trend_rule") or "").strip()
                complete_weeks = _finite_number(behavior.get("complete_week_count"))
                excluded_weeks = behavior.get("excluded_incomplete_weeks") or []
                if weekly_rule:
                    week_parts.append(f"口径：{weekly_rule}")
                if complete_weeks is not None:
                    week_parts.append(f"保留 {int(complete_weeks)} 个完整自然周")
                if excluded_weeks:
                    week_parts.append(f"剔除不完整周：{'、'.join(str(w) for w in excluded_weeks)}")
                if week_parts:
                    st.caption(" ｜ ".join(week_parts))
        else:
            trend = pd.DataFrame(behavior.get("daily_trend", []))
            if not trend.empty:
                trend["date"] = pd.to_datetime(trend["date"])
                trend = trend.melt(id_vars="date", var_name="event_type", value_name="事件数")
                trend["行为"] = trend["event_type"].map(EVENT_LABELS).fillna("其他")
                order = ["购买", "加购", "搜索", "移出购物车", "浏览"]
                colors = [EMERALD, AMBER, PRIMARY, CORAL, SKY_SOFT]
                chart = (
                    alt.Chart(trend)
                    .mark_line(strokeWidth=1.7)
                    .encode(
                        x=alt.X("date:T", title=None, axis=alt.Axis(format="%m-%d", grid=False, tickCount=10)),
                        y=alt.Y("事件数:Q", title="日事件数", axis=alt.Axis(format="~s", labelExpr="datum.value == 0 ? '0' : datum.label")),
                        color=alt.Color(
                            "行为:N",
                            title=None,
                            sort=order,
                            scale=alt.Scale(domain=order, range=colors),
                        ),
                        tooltip=[
                            alt.Tooltip("date:T", title="日期", format="%Y-%m-%d"),
                            alt.Tooltip("行为:N", title="行为"),
                            alt.Tooltip("事件数:Q", title="事件数", format=","),
                        ],
                    )
                    .properties(height=230, padding={"top": 2, "right": 12, "left": 4, "bottom": 4})
                )
                st.altair_chart(style_chart(chart), width="stretch")


@st.fragment
def render_behavior_paths(behavior: dict | None = None) -> None:
    behavior = behavior or {}
    transition_rule = str(behavior.get("transition_rule") or "").strip()
    excluded_same_second = _finite_number(behavior.get("excluded_same_second_pairs"))
    excluded_over_gap = _finite_number(behavior.get("excluded_over_gap_pairs"))
    with st.container(border=True):
        head_col, opt_col = st.columns([1.0, 0.85], vertical_alignment="center")
        with head_col:
            card_header("相邻行为流转 Top-10", "仅统计会话间隔内的有效相邻事件对，排重后看跨环节流转")
        with opt_col:
            exclude = st.checkbox("排除同类连续重复", value=True, key="exclude_same_event_paths")
        paths = _read_table("behavior_paths.parquet")
        if paths.empty:
            st.info("没有流转路径数据。")
        else:
            if exclude:
                paths = paths.loc[~paths.is_same_event]
            if paths.empty:
                st.info("当前筛选条件下无流转路径。")
            else:
                paths = paths.copy()
                paths["路径"] = paths["path"].map(lambda path: " → ".join(EVENT_LABELS.get(item, item) for item in path.split(" → ")))
                paths = paths.sort_values(["occurrences", "path"], ascending=[False, True]).head(10).reset_index(drop=True)
                path_order = paths["路径"].tolist()
                rank_palette = [
                    PRIMARY_DARK,
                    PRIMARY_DARK,
                    PRIMARY,
                    PRIMARY,
                    "#3B82F6",
                    "#3B82F6",
                    SKY_MID,
                    SKY_MID,
                    SKY_SOFT,
                    SKY_SOFT,
                ]
                paths["色阶"] = rank_palette[: len(paths)]
                base = alt.Chart(paths)
                bars = base.mark_bar(size=15, cornerRadiusEnd=3).encode(
                    y=alt.Y(
                        "路径:N",
                        sort=path_order,
                        title=None,
                        axis=alt.Axis(grid=False, ticks=False, labelOverlap=False, labelLimit=150, labelColor="#334155"),
                    ),
                    x=alt.X(
                        "occurrences:Q",
                        title="流转次数",
                        axis=alt.Axis(format="~s", labelExpr="datum.value == 0 ? '0' : datum.label"),
                    ),
                    color=alt.Color("色阶:N", scale=None, legend=None),
                    tooltip=[alt.Tooltip("路径:N", title="路径"), alt.Tooltip("occurrences:Q", title="次数", format=",")],
                )
                labels = base.mark_text(align="left", baseline="middle", dx=5, color="#334155", fontSize=11).encode(
                    y=alt.Y("路径:N", sort=path_order),
                    x="occurrences:Q",
                    text=alt.Text("occurrences:Q", format=","),
                )
                st.altair_chart(
                    style_chart((bars + labels).properties(height=230, padding={"top": 4, "right": 56, "left": 4, "bottom": 4})),
                    width="stretch",
                )
        rule_parts = []
        if transition_rule:
            rule_parts.append(f"口径：{transition_rule}")
        excluded_parts = []
        if excluded_same_second is not None:
            excluded_parts.append(f"排除同秒并发 {int(excluded_same_second):,} 对")
        if excluded_over_gap is not None:
            excluded_parts.append(f"排除超 24 小时跨天间隔 {int(excluded_over_gap):,} 对")
        if excluded_parts:
            rule_parts.append("；".join(excluded_parts))
        if rule_parts:
            st.caption(" ｜ ".join(rule_parts))


def render_behavior(report: dict, behavior: dict) -> None:
    render_behavior_trend(behavior)
    st.space(8)
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            activity = pd.DataFrame(behavior.get("activity_purchase", []))
            none_count = 0
            if not activity.empty:
                col = "activity_group" if "activity_group" in activity else "activity_level"
                direct_purchase_only = activity[col].eq("none")
                none_count = int(pd.to_numeric(activity.loc[direct_purchase_only, "count"], errors="coerce").fillna(0).sum())
                activity = activity.loc[~direct_purchase_only].copy()
            sub_note = (
                f"虚线为按人数加权的合并购买率；另 {none_count:,} 人仅直接购买未计入"
                if none_count
                else "虚线为按人数加权的合并购买率"
            )
            card_header("活跃层级与购买率", sub_note)
            if activity.empty:
                st.info("没有活跃分层购买率数据。")
            else:
                activity["活跃层级"] = activity[col].map(ACTIVITY_LABELS).fillna(activity[col])
                activity["购买率"] = pd.to_numeric(activity["mean"], errors="coerce").fillna(0.0)
                activity["人数"] = pd.to_numeric(activity["count"], errors="coerce").fillna(0)
                if "buyers" in activity.columns:
                    activity["购买人数"] = pd.to_numeric(activity["buyers"], errors="coerce").fillna(0)
                elif "sum" in activity.columns:
                    activity["购买人数"] = pd.to_numeric(activity["sum"], errors="coerce").fillna(0)
                order = ["低活跃", "中活跃", "高活跃"]
                merged_purchase_rate = merged_activity_purchase_rate(activity)
                max_rate = max(float(activity["购买率"].max()), merged_purchase_rate, 0.01)
                base = alt.Chart(activity)
                bars = base.mark_bar(size=42, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                    x=alt.X("活跃层级:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, grid=False, ticks=False, labelColor="#334155")),
                    y=alt.Y("购买率:Q", title="购买率", axis=alt.Axis(format=".1%"), scale=alt.Scale(domainMin=0, domainMax=max_rate * 1.18)),
                    color=alt.Color(
                        "活跃层级:N",
                        scale=alt.Scale(domain=order, range=[SKY_SOFT, "#3B82F6", EMERALD]),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("活跃层级:N", title="层级"),
                        alt.Tooltip("人数:Q", title="用户数", format=","),
                        alt.Tooltip("购买率:Q", title="购买率", format=".2%"),
                    ],
                )
                text = base.mark_text(dy=-8, color="#334155", fontSize=11.5).encode(
                    x=alt.X("活跃层级:N", sort=order),
                    y="购买率:Q",
                    text=alt.Text("购买率:Q", format=".2%"),
                )
                rule_df = pd.DataFrame(
                    {"购买率": [merged_purchase_rate], "参考线": [f"合并购买率 {merged_purchase_rate:.2%}"]}
                )
                mean_rule = alt.Chart(rule_df).mark_rule(
                    strokeDash=[4, 4], color=BLUE_STEEL, strokeWidth=1.2
                ).encode(
                    y="购买率:Q",
                    tooltip=[alt.Tooltip("参考线:N", title="口径"), alt.Tooltip("购买率:Q", title="购买率", format=".2%")],
                )
                mean_label = alt.Chart(rule_df).mark_text(
                    align="left",
                    baseline="bottom",
                    dx=4,
                    dy=-3,
                    color=BLUE_STEEL,
                    fontSize=10.5,
                    fontWeight=500,
                ).encode(
                    x=alt.value(6),
                    y="购买率:Q",
                    text="参考线:N",
                )
                st.altair_chart(
                    style_chart((bars + text + mean_rule + mean_label).properties(height=230, padding={"top": 8, "right": 12, "left": 4, "bottom": 4})),
                    width="stretch",
                )
                st.caption(f"虚线参考：活跃用户按人数加权合并购买率 {merged_purchase_rate:.2%}（已剔除购买自计数）")
                association = cart_association()
                if association:
                    p_value = association.get("p_value")
                    p_text = "＜1e-300（数值下溢）" if p_value == 0 else f"{p_value:.2e}" if isinstance(p_value, (int, float)) else "暂无"
                    st.caption(f"加购 vs 未加购卡方检验 p = {p_text}（仅相关，非因果）")
    with right:
        render_behavior_paths(behavior)
    st.space(8)
    with st.container(border=True):
        retention = retention_without_censoring()
        if not retention.empty:
            ret_summary = report.get("retention_summary") or {}
            daily_mean = _finite_number(ret_summary.get("d7_unweighted_daily_mean"))
            if daily_mean is None:
                daily_mean = float(retention["retention_rate_7d"].mean())
            weighted_rate = _finite_number(ret_summary.get("d7_weighted_rate"))
            if weighted_rate is None and {"retained_users_7d", "cohort_users"}.issubset(retention.columns):
                cohort_total = float(pd.to_numeric(retention["cohort_users"], errors="coerce").fillna(0).sum())
                retained_total = float(pd.to_numeric(retention["retained_users_7d"], errors="coerce").fillna(0).sum())
                weighted_rate = (retained_total / cohort_total) if cohort_total > 0 else None
            cohort_count = int(_finite_number(ret_summary.get("cohort_count")) or len(retention))
            ref_rate = weighted_rate if weighted_rate is not None else daily_mean
            header_note = (
                f"用户加权 {weighted_rate:.2%} · 队列日均 {daily_mean:.2%}（共 {cohort_count} 个完整队列）"
                if weighted_rate is not None
                else f"队列日均 {daily_mean:.2%}（共 {cohort_count} 个完整队列）"
            )
            card_header("D7 活跃留存趋势", header_note)
            area = alt.Chart(retention).mark_area(color=EMERALD_BRIGHT, opacity=0.10).encode(
                x="cohort_date:T",
                y="retention_rate_7d:Q",
            )
            chart = alt.Chart(retention).mark_line(color=EMERALD, strokeWidth=2).encode(
                x=alt.X("cohort_date:T", title=None, axis=alt.Axis(format="%m-%d", grid=False, tickCount=12)),
                y=alt.Y("retention_rate_7d:Q", title="D7 留存率", axis=alt.Axis(format=".1%"), scale=alt.Scale(domainMin=0)),
                tooltip=[
                    alt.Tooltip("cohort_date:T", title="队列日期", format="%Y-%m-%d"),
                    alt.Tooltip("retention_rate_7d:Q", title="D7 留存率", format=".2%"),
                    alt.Tooltip("cohort_users:Q", title="队列人数", format=","),
                ],
            )
            rule_label = f"加权 {ref_rate:.2%}" if weighted_rate is not None else f"日均 {ref_rate:.2%}"
            rule_df = pd.DataFrame({"留存率": [ref_rate], "参考线": [rule_label]})
            rule = alt.Chart(rule_df).mark_rule(
                strokeDash=[4, 4], color=BLUE_STEEL, strokeWidth=1.2
            ).encode(
                y="留存率:Q",
                tooltip=[alt.Tooltip("参考线:N", title="口径"), alt.Tooltip("留存率:Q", title="D7 留存率", format=".2%")],
            )
            st.altair_chart(
                style_chart((area + chart + rule).properties(height=240, padding={"top": 4, "right": 12, "left": 4, "bottom": 4})),
                width="stretch",
            )
            left_note = str(ret_summary.get("left_censoring_note") or "").strip()
            caption_parts = [f"虚线参考：{rule_label}", "末尾观察不满 7 天的队列已右删失剔除"]
            if left_note:
                caption_parts.append(left_note)
            st.caption(" ｜ ".join(caption_parts))


def render_model(report: dict) -> None:
    model = report.get("model", {})
    models = model.get("models", {})
    split = model.get("split", {})
    selected_name = model.get("selected_model", "logistic")

    metric_cards(
        ["训练快照", "验证快照", "测试快照"],
        [
            f"{split.get('train_rows', 0):,}",
            f"{split.get('valid_rows', 0):,}",
            f"{split.get('test_rows', 0):,}",
        ],
        [
            f"截至 {str(split.get('train_end', ''))[:10]}",
            "与训练集隔开 7 天",
            f"起始 {str(split.get('test_start', ''))[:10]}",
        ],
        compact=True,
    )
    st.space(8)
    with st.container(border=True):
        card_header(
            "模型离线评估对比",
            f"按验证集 PR-AUC 选定 {MODEL_LABELS.get(selected_name, selected_name)}",
        )
        rows = []
        for model_name, values in models.items():
            val = values.get("validation", {})
            test = values.get("test", {})
            raw_pos_rate = _finite_number(test.get("positive_rate"))
            pos_rate = raw_pos_rate if raw_pos_rate is not None and raw_pos_rate > 0 else None
            raw_precision = _finite_number(test.get("precision_at_10"))
            lift = (raw_precision / pos_rate) if pos_rate is not None and raw_precision is not None else None
            rows.append(
                {
                    "模型": f"{MODEL_LABELS.get(model_name, model_name)}{' · 主选' if model_name == selected_name else ' · 基线'}",
                    "验证 PR-AUC": _finite_number(val.get("pr_auc")),
                    "测试 ROC-AUC": _finite_number(test.get("roc_auc")),
                    "测试 PR-AUC": _finite_number(test.get("pr_auc")),
                    "测试 Top-10% 精确率": raw_precision,
                    "测试 Top-10% 召回率": _finite_number(test.get("recall_at_10")),
                    "测试 Lift@10%": lift,
                    "测试 Brier": _finite_number(test.get("brier")),
                }
            )
        if not rows:
            st.info("没有模型评估数据。")
        else:
            comparison = pd.DataFrame(rows)
            show_table(
                comparison,
                height="content",
                column_config={
                    "模型": st.column_config.TextColumn("模型"),
                    "验证 PR-AUC": st.column_config.NumberColumn("验证 PR-AUC", format="%.4f"),
                    "测试 ROC-AUC": st.column_config.NumberColumn("测试 ROC-AUC", format="%.4f"),
                    "测试 PR-AUC": st.column_config.NumberColumn("测试 PR-AUC", format="%.4f"),
                    "测试 Top-10% 精确率": st.column_config.NumberColumn("Top-10% 精确率", format="percent"),
                    "测试 Top-10% 召回率": st.column_config.NumberColumn("Top-10% 召回率", format="percent"),
                    "测试 Lift@10%": st.column_config.NumberColumn("Lift@10%", format="%.2f×"),
                    "测试 Brier": st.column_config.NumberColumn("Brier", format="%.4f"),
                },
            )
        early_stop = model.get("early_stopping") or {}
        if early_stop.get("used"):
            fit_rows = _finite_number(early_stop.get("fit_rows"))
            es_rows = _finite_number(early_stop.get("early_stop_rows"))
            best_iter = _finite_number(early_stop.get("best_iteration"))
            valid_flag = "验证集未参与早停" if early_stop.get("valid_used_for_early_stopping") is False else "详见训练记录"
            parts = ["LightGBM 早停隔离"]
            if fit_rows is not None and es_rows is not None:
                parts.append(f"训练拟合 {int(fit_rows):,} 条 / 早停子集 {int(es_rows):,} 条")
            if best_iter is not None:
                parts.append(f"最佳轮次 {int(best_iter)}")
            parts.append(valid_flag)
            st.caption(" ｜ ".join(parts))
    st.space(8)
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            card_header("测试集校准可靠性", "点越贴近对角斜线，预测概率越准")
            calibration = []
            for name, values in models.items():
                calibration.extend([{**row, "模型": MODEL_LABELS.get(name, name)} for row in values.get("test", {}).get("calibration_curve", [])])
            if calibration:
                data = pd.DataFrame(calibration)
                line = alt.Chart(data).mark_line(point=alt.OverlayMarkDef(size=28)).encode(
                    x=alt.X("mean_predicted:Q", title="平均预测概率", axis=alt.Axis(format="%", grid=False)),
                    y=alt.Y("fraction_positive:Q", title="实际购买率", axis=alt.Axis(format="%")),
                    color=alt.Color(
                        "模型:N",
                        title=None,
                        sort=["LightGBM", "逻辑回归"],
                        scale=alt.Scale(domain=["LightGBM", "逻辑回归"], range=[PRIMARY, AMBER]),
                    ),
                    strokeDash=alt.StrokeDash(
                        "模型:N",
                        title=None,
                        sort=["LightGBM", "逻辑回归"],
                        scale=alt.Scale(domain=["LightGBM", "逻辑回归"], range=[[1, 0], [5, 3]]),
                    ),
                    tooltip=[
                        alt.Tooltip("模型:N", title="模型"),
                        alt.Tooltip("mean_predicted:Q", title="平均预测概率", format=".2%"),
                        alt.Tooltip("fraction_positive:Q", title="实际购买率", format=".2%"),
                    ],
                )
                maximum = max([row["mean_predicted"] for row in calibration] + [row["fraction_positive"] for row in calibration] + [0.05])
                perfect = alt.Chart(pd.DataFrame({"x": [0, maximum], "y": [0, maximum]})).mark_line(
                    strokeDash=[2, 3], color="#94A3B8", strokeWidth=1.2
                ).encode(x="x:Q", y="y:Q")
                st.altair_chart(
                    style_chart((perfect + line).properties(height=230, padding={"top": 2, "right": 12, "left": 4, "bottom": 4})),
                    width="stretch",
                )
    with right:
        with st.container(border=True):
            card_header("测试集时间稳定性", "测试期 3 个 7 天窗口的 PR-AUC")
            stability = []
            for name, values in models.items():
                stability.extend([{**row, "模型": MODEL_LABELS.get(name, name)} for row in values.get("test", {}).get("time_segments", [])])
            if stability:
                data = pd.DataFrame(stability)
                data["时间段"] = pd.to_datetime(data["time_segment"]).dt.strftime("%m-%d")
                chart = alt.Chart(data).mark_line(point=alt.OverlayMarkDef(size=28)).encode(
                    x=alt.X("时间段:N", title="测试期窗口", axis=alt.Axis(labelAngle=0, grid=False)),
                    y=alt.Y("pr_auc:Q", title="PR-AUC", scale=alt.Scale(zero=False)),
                    color=alt.Color(
                        "模型:N",
                        title=None,
                        sort=["LightGBM", "逻辑回归"],
                        scale=alt.Scale(domain=["LightGBM", "逻辑回归"], range=[PRIMARY, AMBER]),
                    ),
                    strokeDash=alt.StrokeDash(
                        "模型:N",
                        title=None,
                        sort=["LightGBM", "逻辑回归"],
                        scale=alt.Scale(domain=["LightGBM", "逻辑回归"], range=[[1, 0], [5, 3]]),
                    ),
                    tooltip=[
                        alt.Tooltip("模型:N", title="模型"),
                        alt.Tooltip("时间段:N", title="时间窗"),
                        alt.Tooltip("pr_auc:Q", title="PR-AUC", format=".4f"),
                        alt.Tooltip("positive_rate:Q", title="正样本率", format=".2%"),
                    ],
                ).properties(height=230, padding={"top": 2, "right": 12, "left": 4, "bottom": 4})
                st.altair_chart(style_chart(chart), width="stretch")
    st.space(8)
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(border=True):
            explanation = model.get("explanation", {})
            method = explanation.get("method", "")
            axis_title = next((label for label in ("分裂增益占比", "分裂次数占比", "标准化系数绝对值占比") if label in method), "重要性占比")
            if method.startswith("LightGBM "):
                imp_title = "LightGBM 特征重要性 Top-12"
            elif method.startswith("逻辑回归"):
                imp_title = "逻辑回归特征重要性 Top-12"
            else:
                imp_title = "特征重要性 Top-12"
            card_header(imp_title, f"主选模型 · 按{axis_title}排序")
            importance = explanation.get("global_importance", [])[:12]
            if importance:
                data = pd.DataFrame(importance).copy()
                data = data.sort_values("importance", ascending=False).reset_index(drop=True)
                data["特征"] = data["feature"].map(FEATURE_LABELS).fillna("其他特征")
                feature_order = data["特征"].tolist()
                min_imp = float(data["importance"].min())
                max_imp = float(data["importance"].max())
                base = alt.Chart(data)
                bars = base.mark_bar(size=15, cornerRadiusEnd=3).encode(
                    y=alt.Y(
                        "特征:N",
                        sort=feature_order,
                        title=None,
                        axis=alt.Axis(grid=False, ticks=False, labelOverlap=False, labelLimit=170, labelColor="#334155"),
                    ),
                    x=alt.X("importance:Q", title=axis_title, axis=alt.Axis(format=".0%")),
                    color=alt.Color(
                        "importance:Q",
                        scale=alt.Scale(domain=[min_imp, max_imp], range=[SKY_SOFT, PRIMARY_DARK]),
                        legend=None,
                    ),
                    tooltip=[alt.Tooltip("特征:N", title="特征"), alt.Tooltip("importance:Q", title="占比", format=".2%")],
                )
                labels = base.mark_text(align="left", baseline="middle", dx=5, color="#334155", fontSize=11).encode(
                    y=alt.Y("特征:N", sort=feature_order),
                    x="importance:Q",
                    text=alt.Text("importance:Q", format=".1%"),
                )
                st.altair_chart(
                    style_chart((bars + labels).properties(height=340, padding={"top": 4, "right": 52, "left": 4, "bottom": 4})),
                    width="stretch",
                )
    with right:
        with st.container(border=True):
            stats = report.get("statistics") or {}
            vif_features = (stats.get("vif") or {}).get("features") or []
            vif = {item["feature"]: item.get("vif") for item in vif_features if isinstance(item, dict) and "feature" in item}
            finite_vifs = [num for value in vif.values() if (num := _finite_number(value)) is not None]
            maximum_vif = max(finite_vifs, default=0.0)
            dropped = [FEATURE_LABELS.get(name, name) for name in (stats.get("dropped_collinear") or [])]
            dropped_redundant = [FEATURE_LABELS.get(name, name) for name in (stats.get("dropped_redundant") or [])]
            note_parts = []
            if dropped:
                note_parts.append(f"已删去完全共线项（{'、'.join(dropped)}）")
            if dropped_redundant:
                note_parts.append(f"已删去冗余项（{'、'.join(dropped_redundant)}）")
            note_parts.append(f"剩余最大 VIF {maximum_vif:.2f}")
            card_header("逻辑回归调整后 OR 与 VIF", "；".join(note_parts))
            has_infinite_vif = any(v is None for v in vif.values())
            rows = []
            for item in stats.get("features") or []:
                if not isinstance(item, dict):
                    continue
                feature_key = item.get("feature", "")
                ci_raw = item.get("ci95_or")
                ci_vals = [_finite_number(v) for v in ci_raw[:2]] if isinstance(ci_raw, (list, tuple)) and len(ci_raw) >= 2 else [None, None]
                unstable = any(value is not None and (value > 1e6 or value < 1e-6) for value in ci_vals)
                in_vif = feature_key in vif
                v_raw = vif.get(feature_key)
                v_num = _finite_number(v_raw)
                if unstable:
                    ci_text = "共线不稳（VIF=∞）" if in_vif and v_raw is None else "区间不稳"
                elif ci_vals[0] is not None and ci_vals[1] is not None:
                    ci_text = f"[{ci_vals[0]:.3f}, {ci_vals[1]:.3f}]"
                else:
                    ci_text = "暂无"
                if has_infinite_vif:
                    if in_vif and v_raw is None:
                        vif_display: str | float | None = "∞（完全共线）"
                    elif v_num is not None:
                        vif_display = f"{v_num:.2f}"
                    else:
                        vif_display = "—"
                else:
                    vif_display = v_num
                rows.append(
                    {
                        "特征": FEATURE_LABELS.get(feature_key, "其他特征"),
                        "OR": _finite_number(item.get("odds_ratio")),
                        "OR 95% 区间": ci_text,
                        "VIF": vif_display,
                    }
                )
            if rows:
                vif_col = (
                    st.column_config.TextColumn("VIF")
                    if has_infinite_vif
                    else st.column_config.NumberColumn("VIF", format="%.2f")
                )
                show_table(
                    pd.DataFrame(rows),
                    height=352,
                    column_config={
                        "特征": st.column_config.TextColumn("特征"),
                        "OR": st.column_config.NumberColumn("OR", format="%.3f"),
                        "OR 95% 区间": st.column_config.TextColumn("95% 置信区间"),
                        "VIF": vif_col,
                    },
                )
                imputation = stats.get("imputation") or {}
                if imputation.get("fit_scope") == "training_snapshots":
                    st.caption("缺失值仅在训练快照范围内按中位数插补；高 VIF 计数特征需结合业务相关性审慎解读。")


def _request_ai_answer(question: str) -> None:
    st.session_state.selected_ai_prompt = question
    st.session_state.custom_ai_question = question


def _generate_ai_answer() -> None:
    st.session_state.ai_answer_request = "global"


def _request_customer_prompt(question: str, prompt_index: int) -> None:
    st.session_state.selected_customer_prompt = question
    st.session_state[f"custom_customer_question_input_{prompt_index}"] = question


def _request_customer_answer(question_key: str) -> None:
    st.session_state.ai_customer_question = st.session_state[question_key]
    st.session_state.ai_answer_request = "profile"


def segment_baseline(customers: pd.DataFrame, user_segment: str) -> float | None:
    probabilities = customers.loc[
        customers.user_segment.eq(user_segment), "purchase_probability_7d",
    ]
    return float(probabilities.mean()) if not probabilities.empty else None


def render_customer_profile(customers: pd.DataFrame, all_customers: pd.DataFrame | None = None) -> tuple[str, dict] | None:
    if customers.empty:
        st.info("没有符合条件的客户。")
        return None
    with st.container(border=True):
        head_col, pick_col = st.columns([1.0, 1.35], vertical_alignment="center")
        with head_col:
            card_header("单客画像", "同分层均值按全量客户算，不被前 50 名预览表拉高")
        with pick_col:
            options = customers.customer_id.astype(str).tolist()
            chosen = st.selectbox(
                "选择客户画像",
                options,
                format_func=lambda cid: _customer_option(customers, cid),
                label_visibility="collapsed",
            )
        row = customers.loc[customers.customer_id.astype(str).eq(chosen)].iloc[0]
        baseline_source = all_customers if all_customers is not None else customers
        segment_base = segment_baseline(baseline_source, row.user_segment)
        baseline_text = f"同分层均值 {format_rate(segment_base)}" if segment_base is not None else "暂无分层基准"
        metric_cards(
            ["RFM 用户分层", "触达优先级", "未来 7 日购买倾向", "近 30 日行为频次", "近 7 日行为频次"],
            [
                str(row.user_segment),
                str(row.recommendation_priority),
                format_rate(row.purchase_probability_7d),
                f"{int(row.view_count)} 浏览 · {int(row.add_to_cart_count)} 加购",
                f"{int(row.recent_7d_views)} 浏览 · {int(row.recent_7d_add_to_cart)} 加购",
            ],
            [
                f"近 30 日购买 {int(row.rfm_frequency)} 次",
                "倾向分桶 + 分层规则",
                baseline_text,
                f"活跃 {int(row.active_days)} 天",
                f"距上次交互 {row.days_since_last_event:.1f} 天",
            ],
            compact=True,
        )
        strategy_notes = []
        if pd.notna(row.get("propensity_band")):
            strategy_notes.append(f"倾向分位带：{row.get('propensity_band')}")
        if pd.notna(row.get("recommended_action")):
            strategy_notes.append(f"建议动作：{row.get('recommended_action')}")
        if pd.notna(row.get("frequency_cap_note")):
            strategy_notes.append(f"频控提示：{row.get('frequency_cap_note')}")
        if strategy_notes:
            st.caption(" ｜ ".join(strategy_notes))
    profile = {
        key: row.get(key)
        for key in (
            "user_segment",
            "propensity_band",
            "recommendation_priority",
            "recommended_action",
            "frequency_cap_note",
            "purchase_probability_7d",
            "view_count",
            "add_to_cart_count",
            "rfm_frequency",
            "active_days",
            "days_since_last_event",
            "recent_7d_views",
            "recent_7d_add_to_cart",
        )
    }
    profile["segment_baseline"] = segment_base
    profile["customer_id"] = chosen
    profile["recent_7d_activity_ratio"] = row.recent_7d_activity_ratio
    return chosen, profile


def render_ai_assistant(report: dict, behavior: dict, profile: dict) -> None:
    config = load_ai_config()
    domain = config.base_url.split("/")[2] if "://" in config.base_url else config.base_url
    source_labels = {"AI_*": "环境变量配置", "OPENAI_*": "OpenAI 兼容配置"}
    source_label = source_labels.get(config.source, config.source) if config.ready else "本地离线摘要"
    mode_text = f"在线模型（{config.model}）" if config.ready else "本地离线摘要"

    with st.container(border=True):
        title_col, status_col, info_col = st.columns([1.4, 0.9, 0.42], vertical_alignment="center")
        with title_col:
            card_header("AI 运营决策助手", "点预设题只填进输入框，点右侧按钮才生成")
        with status_col:
            dot_col = EMERALD_BRIGHT if config.ready else SKY_MID
            st.markdown(
                f"<div class='ai-mode-label'><span class='status-dot' style='background:{dot_col}'></span>分析模式：{html.escape(mode_text)}</div>",
                unsafe_allow_html=True,
            )
        with info_col:
            with st.popover("连接详情", width="stretch"):
                st.caption(f"模型：{config.model or '未配置'}")
                st.caption(f"服务域名：{domain or '未配置'}")
                st.caption(f"超时：{config.timeout_seconds:g} 秒")
                st.caption(f"配置来源：{source_label}")

        global_tab, profile_tab = st.tabs(["全局增长策略问答", "单客画像 AI 解读"])
        prompts = [
            "当前漏斗最大流失环节和优化方向是什么？",
            "当前主选模型与备选模型在验证集 PR-AUC 和测试集 Top-10% 表现上有何取舍？",
            "如何针对不同 RFM 分层制定差异化触达优先级？",
            "剔除冗余价格桶后，为何去重商品数等计数特征的 VIF 仍高于 5？解读系数时要注意什么？",
        ]
        with global_tab:
            st.session_state.setdefault("selected_ai_prompt", prompts[0])
            st.session_state.setdefault("custom_ai_question", prompts[0])
            for row_index in range(2):
                columns = st.columns(2, gap="small")
                for column_index, column in enumerate(columns):
                    prompt_index = row_index * 2 + column_index
                    with column:
                        st.button(
                            prompts[prompt_index],
                            key=f"ai_prompt_{prompt_index}",
                            width="stretch",
                            type="primary" if st.session_state.selected_ai_prompt == prompts[prompt_index] else "secondary",
                            on_click=_request_ai_answer,
                            args=(prompts[prompt_index],),
                        )
            q_col, btn_col = st.columns([1.8, 0.55], vertical_alignment="bottom")
            with q_col:
                st.text_input("提问内容", key="custom_ai_question")
            with btn_col:
                st.button(
                    "生成 AI 运营解读",
                    type="primary",
                    width="stretch",
                    on_click=_generate_ai_answer,
                )
            if st.session_state.get("ai_answer_request") == "global":
                st.session_state.ai_answer_request = None
                with st.spinner("生成中..."):
                    retention = retention_without_censoring()
                    retention_summary = report.get("retention_summary") or (
                        retention["retention_rate_7d"].mean() if not retention.empty else None
                    )
                    ai_report = {
                        **report,
                        "behavior_details": behavior,
                        "retention_summary": retention_summary,
                        "cart_association": cart_association(),
                    }
                    st.session_state.ai_answer = interpret_report(ai_report, st.session_state.custom_ai_question)
                    st.session_state.ai_answer_kind = "global"
            if st.session_state.get("ai_answer_kind") == "global":
                answer = st.session_state.ai_answer
                source = (
                    "本地离线摘要"
                    if answer.startswith(("当前使用本地结构化摘要", "在线 AI 暂不可用"))
                    else f"在线模型 · {config.model}"
                )
                with st.container(key="ai_global_answer"):
                    st.markdown(f"<div class='answer-meta'>{html.escape(source)}</div>", unsafe_allow_html=True)
                    st.markdown(answer)
            else:
                st.caption(static_summary(report))
        with profile_tab:
            customer_prompts = [
                "该客户为什么被归入当前触达优先级？",
                "结合近期浏览与加购行为，下一步建议怎么触达？",
                "对比同分层基准，这位客户的转化机会和风险点在哪？",
                "为什么离线预测分数不能直接等同于发券增量？",
            ]
            st.session_state.setdefault("selected_customer_prompt", customer_prompts[0])
            selected_prompt_index = customer_prompts.index(st.session_state.selected_customer_prompt)
            question_key = f"custom_customer_question_input_{selected_prompt_index}"
            st.session_state.setdefault(question_key, st.session_state.selected_customer_prompt)
            st.caption(
                f"当前客户：{profile.get('customer_id', '客户')} · {profile.get('user_segment')} · "
                f"未来 7 日倾向 {format_rate(profile.get('purchase_probability_7d'))}"
            )
            for row_index in range(2):
                columns = st.columns(2, gap="small")
                for column_index, column in enumerate(columns):
                    prompt_index = row_index * 2 + column_index
                    with column:
                        st.button(
                            customer_prompts[prompt_index],
                            key=f"customer_ai_prompt_{prompt_index}",
                            width="stretch",
                            type="primary" if st.session_state.selected_customer_prompt == customer_prompts[prompt_index] else "secondary",
                            on_click=_request_customer_prompt,
                            args=(customer_prompts[prompt_index], prompt_index),
                        )
            q_col, btn_col = st.columns([1.8, 0.62], vertical_alignment="bottom")
            with q_col:
                st.text_input("补充/自定义提问", key=question_key)
            with btn_col:
                st.button(
                    "生成单客画像 AI 解读",
                    type="primary",
                    width="stretch",
                    on_click=_request_customer_answer,
                    args=(question_key,),
                )
            if st.session_state.get("ai_answer_request") == "profile":
                st.session_state.ai_answer_request = None
                with st.spinner("生成中..."):
                    st.session_state.ai_answer = interpret_customer_profile(profile, st.session_state.ai_customer_question)
                    st.session_state.ai_answer_kind = "profile"
            if st.session_state.get("ai_answer_kind") == "profile":
                answer = st.session_state.ai_answer
                source = (
                    "本地离线摘要"
                    if answer.startswith(("当前使用本地结构化摘要", "在线 AI 暂不可用"))
                    else f"在线模型 · {config.model}"
                )
                with st.container(key="ai_profile_answer"):
                    st.markdown(f"<div class='answer-meta'>{html.escape(source)}</div>", unsafe_allow_html=True)
                    st.markdown(answer)


def render_operations(
    report: dict,
    customers: pd.DataFrame,
    behavior: dict,
    filtered_all: pd.DataFrame,
    ab_plan: dict | None = None,
) -> None:
    if customers.empty:
        st.info("没有客户数据。")
        return
    filtered = filtered_all.nlargest(50, "purchase_probability_7d").reset_index(drop=True)
    counts = customers.recommendation_priority.value_counts()
    total = max(len(customers), 1)
    metric_cards(
        ["优先触达", "持续观察", "低频培育"],
        [f"{counts.get(name, 0):,} 人" for name in PRIORITIES],
        [
            f"占 {counts.get(name, 0) / total:.1%} · {'高意向，优先安排触达' if name == '优先触达' else '按周跟进变化' if name == '持续观察' else '低频维护，控成本'}"
            for name in PRIORITIES
        ],
        compact=True,
    )
    st.space(8)
    with st.container(border=True):
        card_header("分层与触达优先级交叉分布", f"共 {len(customers):,} 人（全部待打分客户）")
        distribution = customer_distribution(customers)
        seg_totals = distribution.groupby("用户分层")["人数"].sum().sort_values(ascending=False).index.tolist()
        chart = (
            alt.Chart(distribution)
            .mark_bar(size=18, cornerRadiusEnd=2)
            .encode(
                x=alt.X(
                    "人数:Q",
                    title="客户数",
                    axis=alt.Axis(format="~s", labelExpr="datum.value == 0 ? '0' : datum.label"),
                ),
                y=alt.Y(
                    "用户分层:N",
                    sort=seg_totals,
                    title=None,
                    axis=alt.Axis(grid=False, ticks=False, labelOverlap=False, labelLimit=130, labelColor="#334155"),
                ),
                color=alt.Color(
                    "触达优先级:N",
                    title=None,
                    sort=PRIORITIES,
                    scale=alt.Scale(domain=PRIORITIES, range=PRIORITY_COLORS),
                ),
                tooltip=[
                    alt.Tooltip("用户分层:N", title="分层"),
                    alt.Tooltip("触达优先级:N", title="优先级"),
                    alt.Tooltip("人数:Q", title="客户数", format=","),
                ],
            )
            .properties(height=230, padding={"top": 2, "right": 16, "left": 4, "bottom": 4})
        )
        st.altair_chart(style_chart(chart), width="stretch")
    st.space(8)
    with st.container(border=True):
        card_header(
            "高意向客户名单",
            f"命中 {len(filtered_all):,} 人，表内预览前 50 位（导出为全量）",
        )
        view_columns = [name for name in CUSTOMER_LABELS if name in filtered]
        view = filtered[view_columns].rename(columns=CUSTOMER_LABELS).copy()
        if "客户编号" in view:
            view["客户编号"] = view["客户编号"].astype(str)
        show_table(
            view,
            height=290,
            column_config={
                "客户编号": st.column_config.TextColumn("客户编号", pinned=True),
                "RFM 用户分层": st.column_config.TextColumn("RFM 分层"),
                "购买倾向分位带": st.column_config.TextColumn("分位带", width="small"),
                "触达优先级": st.column_config.TextColumn("优先级", width="small"),
                "未来 7 日购买倾向": st.column_config.ProgressColumn(
                    "7 日购买倾向", min_value=0.0, max_value=1.0, format="percent", color="green"
                ),
                "建议动作": st.column_config.TextColumn("建议动作"),
                "频控提示": st.column_config.TextColumn("频控提示"),
                "近 30 日浏览": st.column_config.NumberColumn("30 日浏览", format="localized"),
                "近 30 日加购": st.column_config.NumberColumn("30 日加购", format="localized"),
                "近 30 日购买频次": st.column_config.NumberColumn("30 日购买", format="localized"),
                "距近 30 日最近购买天数": st.column_config.NumberColumn("近 30 日距今购买", format="%.1f 天"),
                "距历史最近购买天数": st.column_config.NumberColumn("历史距今购买", format="%.1f 天"),
                "活跃天数": st.column_config.NumberColumn("活跃天数", format="localized"),
            },
        )
    st.space(8)
    profile_result = render_customer_profile(filtered, customers)
    if profile_result is not None:
        chosen, profile = profile_result
        if st.session_state.get("ai_profile_customer_id") != chosen:
            st.session_state.ai_profile_customer_id = chosen
            if st.session_state.get("ai_answer_kind") == "profile":
                st.session_state.ai_answer_kind = None
        profile["customer_id"] = chosen
        if ab_plan:
            st.space(8)
            render_ab_plan_card(ab_plan)
        st.space(8)
        render_ai_assistant(report, behavior, profile)
    elif ab_plan:
        st.space(8)
        render_ab_plan_card(ab_plan)


def _customer_option(frame: pd.DataFrame, customer_id: str) -> str:
    row = frame.loc[frame.customer_id.astype(str).eq(customer_id)].iloc[0]
    return f"{customer_id} · {row.user_segment} · 倾向 {format_rate(row.purchase_probability_7d)}"


def _inject_styles() -> None:
    st.markdown(
        """<style>
        .stApp {
            background: #F4F7FB;
            color: #0B2545;
            font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
        }
        header[data-testid="stHeader"] { background: transparent; height: 2.2rem; }
        div[data-testid="stMainBlockContainer"] {
            padding-top: 1.15rem;
            padding-bottom: 2rem;
            padding-left: 2.1rem;
            padding-right: 2.1rem;
            max-width: 1380px;
        }
        section[data-testid="stSidebar"] {
            background: #0B2545;
            border-right: 1px solid #16335A;
        }
        section[data-testid="stSidebar"] div[data-testid="stSidebarContent"] {
            padding-top: 1.25rem;
        }
        section[data-testid="stSidebar"] button[kind="header"],
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {
            color: #CBD5E1;
        }
        .brand-mark {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 15.5px;
            font-weight: 600;
            color: #FFFFFF;
            letter-spacing: -0.01em;
            margin-bottom: 3px;
        }
        .brand-dot {
            width: 9px;
            height: 9px;
            border-radius: 3px;
            background: #10B981;
            display: inline-block;
            flex-shrink: 0;
        }
        .brand-sub {
            font-size: 12px;
            color: #9FB3C8;
            margin-bottom: 16px;
        }
        .meta-panel {
            background: #13315C;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 8px;
            padding: 12px 14px;
            margin-top: 18px;
        }
        .meta-heading {
            font-size: 11px;
            font-weight: 600;
            color: #93C5FD;
            letter-spacing: 0.04em;
            margin-bottom: 8px;
        }
        .meta-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            font-size: 12px;
            line-height: 1.8;
            color: #CBD5E1;
        }
        .meta-val {
            font-variant-numeric: tabular-nums;
            color: #F8FAFC;
            font-weight: 500;
            white-space: nowrap;
        }
        .sidebar-foot {
            font-size: 11.5px;
            line-height: 1.55;
            color: #94A3B8;
            margin-top: 14px;
            padding-top: 10px;
            border-top: 1px solid rgba(148, 163, 184, 0.16);
        }
        .page-header {
            padding-bottom: 10px;
            margin-bottom: 14px;
            border-bottom: 1px solid #DCE5F2;
        }
        .page-title {
            font-size: 22px;
            font-weight: 600;
            color: #0B2545;
            letter-spacing: -0.02em;
            line-height: 1.25;
            margin: 0 !important;
            padding: 0 !important;
        }
        .page-subtitle {
            font-size: 12.5px;
            color: #516885;
            margin-top: 3px;
            font-variant-numeric: tabular-nums;
        }
        .card-head { margin-bottom: 6px; }
        .card-title {
            font-size: 14px;
            font-weight: 600;
            color: #0B2545;
            line-height: 1.3;
        }
        .card-subtitle {
            font-size: 11.5px;
            color: #64748B;
            margin-top: 2px;
            font-variant-numeric: tabular-nums;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #DCE5F2;
            border-radius: 8px;
            padding: 14px 16px;
            box-shadow: 0 1px 3px rgba(15, 37, 69, 0.05);
        }
        .kpi-card-compact { padding: 11px 14px; }
        .kpi-label {
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 12px;
            font-weight: 500;
            color: #516885;
        }
        .status-dot {
            width: 7px;
            height: 7px;
            border-radius: 999px;
            display: inline-block;
            flex-shrink: 0;
        }
        .kpi-value {
            font-size: 24px;
            font-weight: 700;
            color: #0B2545;
            letter-spacing: -0.02em;
            line-height: 1.25;
            margin-top: 5px;
            font-variant-numeric: tabular-nums;
        }
        .kpi-card-compact .kpi-value {
            font-size: 20px;
            margin-top: 4px;
        }
        .kpi-note {
            font-size: 11.5px;
            color: #64748B;
            margin-top: 3px;
            font-variant-numeric: tabular-nums;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border: 1px solid #DCE5F2 !important;
            border-radius: 8px !important;
            padding: 14px 16px 12px !important;
            box-shadow: 0 1px 3px rgba(15, 37, 69, 0.05) !important;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid #DCE5F2;
            border-radius: 6px;
            font-variant-numeric: tabular-nums;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 3px;
        }
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"] {
            padding: 7px 10px;
            border-radius: 6px;
            border-left: 3px solid transparent;
            width: 100%;
            box-sizing: border-box;
            color: #CBD5E1 !important;
            transition: background 0.12s ease, color 0.12s ease;
        }
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {
            background: rgba(255, 255, 255, 0.06);
            color: #FFFFFF !important;
        }
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {
            background: rgba(56, 189, 248, 0.14);
            border-left: 3px solid #10B981;
            border-radius: 0 6px 6px 0;
            font-weight: 600;
            color: #FFFFFF !important;
        }
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {
            color: inherit !important;
        }
        .ai-mode-label {
            display: inline-flex;
            align-items: center;
            justify-content: flex-end;
            gap: 6px;
            width: 100%;
            font-size: 12px;
            color: #475569;
            white-space: nowrap;
        }
        .answer-meta {
            font-size: 11.5px;
            font-weight: 600;
            color: #1D4ED8;
            margin-bottom: 6px;
        }
        .st-key-ai_global_answer, .st-key-ai_profile_answer {
            background: #F4F7FB;
            border-left: 3px solid #2563EB;
            border-radius: 4px;
            padding: 12px 16px;
            margin-top: 8px;
        }
        </style>""",
        unsafe_allow_html=True,
    )


def _render_sidebar(report: dict) -> str:
    event_range = report.get("event_range", ["", ""])
    start_date = event_range[0][:10] if len(event_range) > 0 else "—"
    end_date = event_range[1][:10] if len(event_range) > 1 else "—"
    with st.sidebar:
        st.markdown(
            "<div class='brand-mark'><span class='brand-dot'></span>用户转化与运营看板</div>"
            "<div class='brand-sub'>RecSys 2025 · 2022 零售日志</div>",
            unsafe_allow_html=True,
        )
        page = st.radio("导航", NAV_PAGES, label_visibility="collapsed")
        st.markdown(
            "<div class='meta-panel'>"
            "<div class='meta-heading'>样本概览</div>"
            f"<div class='meta-row'><span>分析用户</span><span class='meta-val'>{report.get('users', 0):,}</span></div>"
            f"<div class='meta-row'><span>行为事件</span><span class='meta-val'>{report.get('rows', 0):,}</span></div>"
            f"<div class='meta-row'><span>起始日期</span><span class='meta-val'>{html.escape(start_date)}</span></div>"
            f"<div class='meta-row'><span>截止日期</span><span class='meta-val'>{html.escape(end_date)}</span></div>"
            f"<div class='meta-row'><span>测试快照</span><span class='meta-val'>{report.get('business_summary', {}).get('test_rows', 0):,}</span></div>"
            "</div>"
            "<div class='sidebar-foot'>"
            "<div style='color:#93C5FD;font-weight:600;margin-bottom:3px;'>工程化扩展</div>"
            "<div style='color:#CBD5E1;margin-bottom:6px;'>Hive SQL 4/4 实跑 · Linux 批处理调度</div>"
            "历史离线数据，发券或提醒效果需另做线上对照实验。"
            "</div>",
            unsafe_allow_html=True,
        )
    return page


def main() -> None:
    st.html(
        """<script>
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
        </script>""",
        unsafe_allow_javascript=True,
    )
    report = _read_json("growth_metrics.json")
    customers = _read_table("customers.parquet")
    behavior = _read_json("behavior_summary.json")
    quality = _read_json("data_quality.json")
    ab_plan = _read_json("ab_test_plan.json")
    if not report:
        st.warning("找不到 reports/latest/growth_metrics.json，请先跑一遍 python run.py。")
        st.stop()
    _inject_styles()
    page = _render_sidebar(report)
    start, end = report.get("event_range", ["", ""])
    if page == "项目总览":
        summary = report.get("business_summary", {})
        selected_name = report.get("model", {}).get("selected_model", "logistic")
        pr_auc = _finite_number(
            report.get("model", {}).get("models", {}).get(selected_name, {}).get("test", {}).get("pr_auc")
        )
        pr_text = f"{pr_auc:.4f}" if pr_auc is not None else "暂无"
        render_page_header(
            "用户转化分析与运营决策",
            f"{start[:10]} – {end[:10]} UTC · 主选{MODEL_LABELS.get(selected_name, selected_name)}测试 PR-AUC {pr_text}，Top-10% 召回 {format_rate(summary.get('top_k_recall'))}",
        )
        render_overview(report, customers, quality)
    elif page == "行为与留存":
        render_page_header(
            "行为与留存",
            f"{start[:10]} – {end[:10]} UTC · 高意向走势、流转路径与 D7 留存",
        )
        render_behavior(report, behavior)
    elif page == "建模与解释":
        render_page_header(
            "建模与解释",
            "训练、验证、测试按时间顺序切分，中间各隔开 7 天标签窗",
        )
        render_model(report)
    else:
        render_page_header(
            "用户运营与 AI",
            "名单按 7 天购买倾向与 RFM 分层共同排优先级，上线前需做 A/B 验证",
        )
        segment_values = ["全部分层"]
        if not customers.empty and "user_segment" in customers.columns:
            segment_values.extend(sorted(customers.user_segment.dropna().unique()))
        priority_values = ["全部优先级", *PRIORITIES]
        filter_columns = st.columns([1.05, 0.95, 1.25, 0.85], vertical_alignment="bottom")
        with filter_columns[0]:
            segment = st.selectbox("RFM 用户分层", segment_values)
        with filter_columns[1]:
            priority = st.selectbox("触达优先级", priority_values)
        with filter_columns[2]:
            query = st.text_input("搜索客户编号", placeholder="搜脱敏编号")
        filtered_all = customers
        if not filtered_all.empty and segment != "全部分层" and "user_segment" in filtered_all.columns:
            filtered_all = filtered_all.loc[filtered_all.user_segment.eq(segment)]
        if not filtered_all.empty and priority != "全部优先级" and "recommendation_priority" in filtered_all.columns:
            filtered_all = filtered_all.loc[filtered_all.recommendation_priority.eq(priority)]
        if not filtered_all.empty and query.strip() and "customer_id" in filtered_all.columns:
            filtered_all = filtered_all.loc[
                filtered_all.customer_id.astype(str).str.contains(query.strip(), case=False, regex=False)
            ]
        export_columns = [name for name in CUSTOMER_LABELS if name in filtered_all]
        export = filtered_all[export_columns].rename(columns=CUSTOMER_LABELS)
        with filter_columns[3]:
            st.download_button(
                "导出筛选名单 CSV",
                export.to_csv(index=False).encode("utf-8-sig"),
                file_name="anonymized_contact_list.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        st.space(4)
        render_operations(report, customers, behavior, filtered_all, ab_plan)


if __name__ == "__main__":
    main()
