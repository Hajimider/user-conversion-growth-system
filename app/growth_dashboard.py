from __future__ import annotations

import html
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.ai.assistant import AIAPIError, build_growth_strategy_brief, call_growth_ai_api, call_growth_strategy_ai_api, validate_report
from src.ai.config import load_ai_config

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = Path(os.getenv('GROWTH_REPORT_DIR', ROOT / 'reports' / 'evaluation' / 'growth'))
PALETTE = ['#0F766E', '#2563EB', '#D97706', '#C2410C', '#64748B', '#15803D', '#9333EA']
EVENT_LABELS = {
    'view': '浏览', 'search': '搜索', 'add_to_cart': '加购',
    'purchase': '购买', 'remove_from_cart': '移出购物车',
}
st.set_page_config(page_title='栖点 · 用户增长', page_icon=':material/bolt:', layout='wide')


@st.cache_resource(show_spinner=False)
def get_ai_executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix='growth-ai')


def init_ai_state() -> None:
    st.session_state.setdefault('growth_profile_ai_jobs', {})
    st.session_state.setdefault('growth_strategy_ai_job', None)


def submit_profile_ai_job(customer_id: str, evidence: dict, config) -> None:
    init_ai_state()
    st.session_state['growth_profile_ai_jobs'][customer_id] = {
        'status': 'running',
        'model': config.model,
        'future': get_ai_executor().submit(call_growth_ai_api, evidence, config),
    }


def submit_strategy_ai_job(report: dict, config) -> None:
    init_ai_state()
    st.session_state['growth_strategy_ai_job'] = {
        'status': 'running',
        'model': config.model,
        'future': get_ai_executor().submit(call_growth_strategy_ai_api, report, config),
    }


def clean_ai_output(text: str) -> str:
    """Remove a leaked trailing inline list of source-field names from model output."""
    match = re.search(r"\s+`([a-z_]+(?:\s+[a-z_]+)+)`\s*$", text)
    if match and {'page_visit', 'price', 'purchase_count', 'item_id', 'user_id'} & set(match.group(1).split()):
        return text[:match.start()].rstrip()
    return text


@st.fragment(run_every=1)
def render_profile_ai(customer_id: str, evidence: dict) -> None:
    job = st.session_state.get('growth_profile_ai_jobs', {}).get(customer_id)
    if job and job['status'] == 'running' and job['future'].done():
        try:
            job['result'] = job['future'].result()
            job['status'] = 'complete'
        except AIAPIError as exc:
            job['status'] = 'error'
            job['error'] = str(exc)
        except Exception as exc:  # noqa: BLE001 - surface background API failures in the UI.
            job['status'] = 'error'
            job['error'] = f'{type(exc).__name__}: {exc}'

    config = load_ai_config()
    if st.button('生成 AI 画像摘要', icon=':material/auto_awesome:', key=f'ai_{customer_id}',
                 disabled=bool(job and job['status'] == 'running')):
        if not config.ready:
            st.info('外部 AI 未就绪，当前可查看表格中的本地推荐证据。')
        else:
            submit_profile_ai_job(customer_id, evidence, config)
            job = st.session_state['growth_profile_ai_jobs'][customer_id]
    if not job:
        return

    if job['status'] == 'running':
        status = st.status(f'外部模型请求中：{job["model"]}…', state='running', expanded=True)
        status.write('已提交后台任务；切换导航不会中断生成。')
    elif job['status'] == 'complete':
        status = st.status('✅ 生成完成', state='complete', expanded=False)
        status.markdown(clean_ai_output(job['result']))
    else:
        st.error(f'AI 摘要暂不可用：{job["error"]}')
        st.caption('推荐证据仍可在表格中核对；请检查网络代理、接口地址和模型权限。')


@st.fragment(run_every=1)
def render_strategy_ai(report: dict, config) -> None:
    job = st.session_state.get('growth_strategy_ai_job')
    if job and job['status'] == 'running' and job['future'].done():
        try:
            generated = job['future'].result()
            generated_check = validate_report(generated, report)
            if generated_check['all_present'] and generated_check['causal_warning_present']:
                job['status'] = 'complete'
                job['result'] = generated
            else:
                job['status'] = 'rejected'
                missing = generated_check.get('missing_numbers', generated_check['checked_numbers'])
                job['error'] = f'缺少证据数字：{"、".join(missing)}。' if missing else '未明确声明“非因果结论”。'
        except AIAPIError as exc:
            job['status'] = 'error'
            job['error'] = str(exc)
        except Exception as exc:  # noqa: BLE001 - surface background API failures in the UI.
            job['status'] = 'error'
            job['error'] = f'{type(exc).__name__}: {exc}'

    if st.button('调用外部大模型', icon=':material/auto_awesome:', key='growth_strategy_ai',
                 disabled=bool(job and job['status'] == 'running')):
        if not config.ready:
            st.warning('外部模型配置不完整。请在项目 .env 中检查 AI_ENABLED、AI_API_KEY、AI_BASE_URL 和 AI_MODEL。')
        else:
            submit_strategy_ai_job(report, config)
            job = st.session_state['growth_strategy_ai_job']
    if not job:
        return

    if job['status'] == 'running':
        status = st.status(f'外部模型请求中：{job["model"]}…', state='running', expanded=True)
        status.write('已提交后台任务；切换导航不会中断生成。')
    elif job['status'] == 'complete':
        status = st.status('✅ 生成完成并通过校验', state='complete', expanded=False)
        status.markdown(clean_ai_output(job['result']))
    elif job['status'] == 'rejected':
        st.warning(f'外部模型输出未通过数字与因果边界核验，已拒绝展示。{job["error"]}')
    else:
        st.error(f'外部模型请求失败：{job["error"]} 本地简报仍可使用。')


@st.cache_data(ttl=600)
def load_table(name: str, report_revision: int) -> pd.DataFrame:
    return pd.read_parquet(REPORT_DIR / f'{name}.parquet')


@st.cache_data(ttl=600, show_spinner=False)
def load_and_filter_customers(name: str, report_revision: int, segment: str, priority: str, query: str) -> pd.DataFrame:
    """加载并筛选客户数据，返回过滤后的 DataFrame"""
    users = pd.read_parquet(REPORT_DIR / f'{name}.parquet')
    if segment != '全部分群':
        users = users.loc[users.user_segment.eq(segment)]
    if priority != '全部优先级':
        users = users.loc[users.recommendation_priority.eq(priority)]
    if query.strip():
        users = users.loc[users.customer_id.str.contains(query.strip(), case=False, regex=False)]
    return users


@st.cache_data(ttl=600, show_spinner=False)
def load_and_process_events(report_revision: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """加载行为分析缓存，旧报告没有缓存时回退到事件明细计算。"""
    trend_cache = REPORT_DIR / 'behavior_trend.parquet'
    paths_cache = REPORT_DIR / 'behavior_paths.parquet'
    if trend_cache.exists() and paths_cache.exists():
        return pd.read_parquet(trend_cache), pd.read_parquet(paths_cache)

    events = pd.read_parquet(
        REPORT_DIR / 'events.parquet',
        columns=['user_id', 'timestamp', 'event_type'],
    ).assign(
        week=lambda frame: frame.timestamp.dt.tz_localize(None).dt.to_period('W').dt.start_time,
        event_name=lambda frame: frame.event_type.map(EVENT_LABELS).fillna(frame.event_type),
    )

    trend = events.groupby(['week', 'event_name']).user_id.nunique().rename('customers').reset_index()

    if not events.timestamp.is_monotonic_increasing:
        events = events.sort_values('timestamp', kind='stable')
    transitions = events[['user_id', 'timestamp', 'event_name']].copy()
    transitions['next_event'] = transitions.groupby('user_id').event_name.shift(-1)
    transitions = transitions.dropna(subset=['next_event'])
    transitions['path'] = transitions.event_name + ' → ' + transitions.next_event
    transitions['is_same_event'] = transitions.event_name.eq(transitions.next_event)

    return trend, transitions


@st.cache_data(ttl=600, show_spinner=False)
def compute_event_paths(report_revision: int, include_same_event: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按开关状态缓存趋势与 top 12 行为路径。"""
    trend, paths = load_and_process_events(report_revision)
    if 'occurrences' in paths.columns:
        if not include_same_event:
            paths = paths.loc[~paths.is_same_event]
        top_paths = (paths.sort_values(['occurrences', 'path'], ascending=[False, True], kind='stable')
                     .head(12).rename(columns={'path': '行为路径', 'occurrences': '次数'})[['行为路径', '次数']])
        return trend, top_paths.reset_index(drop=True)

    transitions = paths if include_same_event else paths.loc[~paths.is_same_event]
    top_paths = transitions.path.value_counts().head(12).rename_axis('行为路径').reset_index(name='次数')
    return trend, top_paths


def render_table(frame: pd.DataFrame) -> None:
    if frame.empty:
        st.info('当前没有可展示的记录。')
        return
    headers = ''.join(f'<th>{html.escape(str(col))}</th>' for col in frame.columns)
    body = ''.join('<tr>' + ''.join(f'<td>{html.escape(str(value))}</td>' for value in row) + '</tr>' for row in frame.itertuples(index=False, name=None))
    st.markdown(f"<div class='table-wrap'><table translate='no'><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table></div>", unsafe_allow_html=True)


def render_interactive_customer_table(frame: pd.DataFrame, page_label: str) -> None:
    """渲染可交互的客户表格，支持排序和列调整"""
    if frame.empty:
        st.info('当前没有可展示的记录。')
        return

    st.dataframe(
        frame,
        width='stretch',
        hide_index=True,
        column_config={
            '客户编号': st.column_config.TextColumn(width='medium'),
            '首次观测购买': st.column_config.TextColumn(width='small'),
            '近 30 天购买次数': st.column_config.NumberColumn(width='small', format='%d'),
            '距最近一次历史购买天数': st.column_config.TextColumn(width='medium'),
            '价位偏好桶': st.column_config.TextColumn(width='small'),
            '用户分层': st.column_config.TextColumn(width='medium'),
            '7 天购买倾向': st.column_config.TextColumn(width='small'),
        },
        height=400,
    )
    st.caption(page_label)


def style_chart(chart: alt.Chart) -> alt.Chart:
    return chart.configure_view(strokeOpacity=0).configure_axis(
        gridColor='#E3E9EC',
        domainColor='#CBD5DA',
        labelColor='#596B76',
        titleColor='#33434D',
    ).configure_legend(labelColor='#425563', titleColor='#202A33')


def render_overview(data: dict, segment: str, priority: str, query: str) -> None:
    customers = load_table('customers', data['revision'])
    users = load_and_filter_customers('customers', data['revision'], segment, priority, query)
    buyers = int(customers.purchase_count.gt(0).sum())
    returning = int(customers.purchase_count.gt(1).sum())
    top_rate = float(customers.recommendation_priority.eq('优先触达').mean())
    metric_columns = st.columns(4, gap='small')
    for column, label, value, help_text in zip(metric_columns,
        ['观测客户', '曾购买客户', '复购客户', '优先触达'],
        [f"{len(customers):,}", f'{buyers:,}', f'{returning:,}', f'{top_rate:.0%}'],
        ['固定哈希抽样中的客户', '历史窗口至少有一笔购买', '历史窗口超过一笔购买', '购买倾向排名前 10%']):
        column.metric(label, value, help=help_text, border=True)

    st.markdown('### 用户分层')
    with st.container(border=True):
        segments = customers.user_segment.value_counts().rename_axis('分层').reset_index(name='客户数')
        segments['客户数'] = segments['客户数'].astype(int)
        chart = alt.Chart(segments).mark_arc(outerRadius=118, innerRadius=68, stroke='#FFFFFF', strokeWidth=2).encode(
            theta=alt.Theta('客户数:Q', stack=True),
            color=alt.Color('分层:N', scale=alt.Scale(domain=segments['分层'].tolist(), range=PALETTE),
                            legend=alt.Legend(title='用户分层', orient='right', direction='vertical', columns=1, labelLimit=240)),
            tooltip=['分层:N', alt.Tooltip('客户数:Q', format=',')]
        ).properties(height=330)
        st.altair_chart(style_chart(chart), width='stretch')
        st.caption('K-Means 在训练期已购买用户上拟合；新客单独展示。分群为行为代理，不代表已知客户价值。')

    st.markdown('### 购买留存')
    with st.container(border=True):
        retention = data['retention']
        if retention.empty:
            st.info('当前样本没有可计算的购买队列。')
        else:
            if 'cohort_size' not in retention.columns:
                cohort_sizes = retention.groupby('cohort')['retained'].max().rename('cohort_size')
                retention = retention.merge(cohort_sizes, on='cohort', how='left')
            chart = alt.Chart(retention).mark_rect(cornerRadius=2).encode(
                x=alt.X('month_index:O', title='首次购买后的月份', axis=alt.Axis(labelExpr="'M' + datum.label")),
                y=alt.Y('cohort:O', title='首次观测购买月份', sort='descending'),
                color=alt.Color('retention_rate:Q', title='留存比例', scale=alt.Scale(scheme='tealblues', domain=[0, 1])),
                tooltip=[
                    alt.Tooltip('cohort:N', title='首购月份'),
                    alt.Tooltip('month_index:O', title='后第 N 月'),
                    alt.Tooltip('cohort_size:Q', title='队列人数', format=','),
                    alt.Tooltip('retained:Q', title='本月复购', format=','),
                    alt.Tooltip('retention_rate:Q', title='留存率', format='.1%'),
                ]
            ).properties(height=300)
            st.altair_chart(style_chart(chart), width='stretch')
        st.caption('以首次观测购买月份为队列；不完整月份不补零，不把未观测事件视为流失。')

    st.markdown('### 客户')
    controls = st.columns([1, 1, 1, 1], gap='small')
    with controls[0]:
        sort_by = st.selectbox('排序', ['购买倾向', '最近购买', '购买次数'], label_visibility='collapsed', key='audit_customer_sort')
    with controls[1]:
        page_size = st.selectbox('每页', [10, 20, 50], index=1, label_visibility='collapsed', key='audit_customer_page_size')
    sort_column = {'购买倾向': 'purchase_probability_7d', '最近购买': 'days_since_last_purchase', '购买次数': 'rfm_frequency'}[sort_by]
    ascending = sort_by == '最近购买'
    users = users.sort_values(sort_column, ascending=ascending).reset_index(drop=True)
    pages = max(1, (len(users) + page_size - 1) // page_size)
    with controls[2]:
        current_page = st.session_state.get('audit_customer_page', 1)
        if current_page > pages:
            st.session_state['audit_customer_page'] = pages
        page = st.number_input(
            '页码',
            min_value=1,
            max_value=pages,
            value=min(current_page, pages),
            step=1,
            format='%d',
            help=f'共 {pages} 页 · 可直接输入页码跳转',
            label_visibility='collapsed',
            key='audit_customer_page',
        )
    with controls[3]:
        st.markdown(f'<small>第 {page} / {pages} 页</small>', unsafe_allow_html=True)
    table = users.iloc[(page - 1) * page_size:page * page_size]
    view = pd.DataFrame({'客户编号': table.customer_id, '首次观测购买': table.first_purchase.dt.strftime('%Y-%m-%d').fillna('未购买').to_numpy(),
        '近 30 天购买次数': table.rfm_frequency.astype(int).to_numpy(),
        '距最近一次历史购买天数': table.days_since_last_purchase.map(lambda value: f'{value:.1f}' if pd.notna(value) else '暂无购买记录').to_numpy(),
        '价位偏好桶': table.price_bucket_preference.round(0).fillna(-1).astype(int).replace(-1, '暂无购买记录').astype(str).to_numpy(),
        '用户分层': table.user_segment.to_numpy(), '7 天购买倾向': table.purchase_probability_7d.map(lambda value: f'{value:.1%}').to_numpy()})
    render_interactive_customer_table(
        view,
        f'当前筛选 {len(users):,} 位客户 · {data["metrics"]["event_range"][0][:10]} 至 {data["metrics"]["event_range"][1][:10]} UTC'
    )
    if len(users) > 0:
        export_data = users[['customer_id', 'first_purchase', 'rfm_frequency', 'days_since_last_purchase',
                             'price_bucket_preference', 'user_segment', 'purchase_probability_7d']].copy()
        export_data.columns = ['客户编号', '首次观测购买', '近30天购买次数', '距最近购买天数', '价位偏好桶', '用户分层', '7天购买倾向']
        csv = export_data.to_csv(index=False).encode('utf-8-sig')
        st.download_button(
            label=f'导出当前筛选结果 ({len(users):,} 条)',
            data=csv,
            file_name=f'客户名单_{segment}_{priority}_{pd.Timestamp.now():%Y%m%d_%H%M}.csv',
            mime='text/csv',
            icon=':material/download:',
            width='content',
        )
    if len(users):
        page_customer_ids = table.customer_id.tolist()
        saved_customer = st.session_state.get('growth_selected_customer')
        if saved_customer in users.customer_id.values and saved_customer not in page_customer_ids:
            page_customer_ids.append(saved_customer)
        default_index = page_customer_ids.index(saved_customer) if saved_customer in page_customer_ids else 0
        customer_id = st.selectbox(
            '查看客户详情', page_customer_ids, index=default_index,
            format_func=lambda value: f'客户 {value}', key='audit_customer',
        )
        st.session_state['growth_selected_customer'] = customer_id
        row = users.loc[users.customer_id.eq(customer_id)].iloc[0]
        with st.container(border=True):
            st.markdown(f"### 客户 {customer_id}")
            st.write(f"**分层**　{row.user_segment}　 ·　 **策略**　{row.recommendation_priority}")
            st.metric('未来 7 天购买倾向', f'{row.purchase_probability_7d:.1%}')
            st.caption('离线模型分数，不代表干预后的因果增量。')

        with st.container(border=True):
            st.markdown('### 推荐商品与理由')
            recs = data['recommendations'].loc[data['recommendations'].customer_id.eq(customer_id)].sort_values('rank').head(5)
            render_table(recs[['item_id', 'category_id', 'price_bucket', 'reason']].rename(columns={'item_id':'商品编号','category_id':'品类编码','price_bucket':'价格桶','reason':'推荐依据'}))
            rec_evidence = recs[['item_id', 'category_id', 'price_bucket', 'reason']].to_dict(orient='records')
            price_bucket = None if pd.isna(row.price_bucket_preference) else float(row.price_bucket_preference)
            days_since_last_purchase = None if pd.isna(row.days_since_last_purchase) else float(row.days_since_last_purchase)
            evidence = {'segment': row.user_segment, 'purchase_count_30d': int(row.rfm_frequency),
                'days_since_last_purchase': days_since_last_purchase, 'price_bucket_preference': price_bucket,
                'purchase_probability_7d': float(row.purchase_probability_7d), 'recommendations': rec_evidence}
            top_reason = recs.iloc[0]['reason'] if not recs.empty else '当前没有足够的历史商品证据。'
            purchase_recency = f'距最近一次历史购买 {row.days_since_last_purchase:.0f} 天' if pd.notna(row.days_since_last_purchase) else '暂无购买记录'
            st.markdown(f"**画像摘要**　{row.user_segment}；近 30 天购买 {int(row.rfm_frequency)} 次；{purchase_recency}；最高排序商品依据：{top_reason}。")
            render_profile_ai(customer_id, evidence)
            st.caption('可选大模型只接收匿名编号以外的汇总画像及推荐证据；默认不调用外部服务。')


def render_behavior(data: dict) -> None:
    trend, _ = load_and_process_events(data['revision'])
    chart = alt.Chart(trend).mark_line(
        point=alt.OverlayMarkDef(filled=True, size=38), strokeWidth=2.5
    ).encode(
        x=alt.X('week:T', title='周', axis=alt.Axis(format='%m/%d', tickCount=8, labelAngle=-35)),
        y=alt.Y('customers:Q', title='活跃客户', scale=alt.Scale(zero=False), axis=alt.Axis(format='~s', tickCount=5)),
        color=alt.Color('event_name:N', title='行为', sort=list(EVENT_LABELS.values()),
                        scale=alt.Scale(domain=list(EVENT_LABELS.values()), range=PALETTE),
                        legend=alt.Legend(orient='bottom', direction='horizontal', columns=3, title=None)),
        tooltip=[alt.Tooltip('week:T', title='周'), alt.Tooltip('event_name:N', title='行为'),
                 alt.Tooltip('customers:Q', title='客户数', format=',')],
    ).properties(height=340)
    st.subheader('周活跃趋势')
    st.altair_chart(style_chart(chart), width='stretch')
    st.caption('浏览为站点访问 URL，不包含商品 SKU；商品级推荐只使用可观测的加购与购买商品。')
    path_title, path_control = st.columns([1, 0.32], vertical_alignment='bottom')
    with path_title:
        st.subheader('常见行为路径')
    with path_control:
        include_same_event = st.checkbox('包含同类连续事件', key='include_same_event_paths')
    _, top = compute_event_paths(data['revision'], include_same_event)
    if top.empty:
        st.info('当前没有可展示的跨事件行为路径。')
    else:
        chart_height = max(240, min(600, len(top) * 32 + 60))
        chart = alt.Chart(top).mark_bar(cornerRadiusEnd=4, color=PALETTE[0]).encode(
            x=alt.X('次数:Q', title='路径出现次数', axis=alt.Axis(format='~s', tickCount=5)),
            y=alt.Y('行为路径:N', sort='-x', title=None, axis=alt.Axis(labelLimit=240)),
            tooltip=['行为路径:N', alt.Tooltip('次数:Q', format=',')]
        ).properties(height=chart_height)
        st.altair_chart(style_chart(chart), width='stretch')
    st.caption('默认排除同类连续事件，突出浏览、搜索、加购、购买之间的转化路径；打开开关可查看完整相邻事件。')


def percent(value) -> str:
    return f'{value:.2%}' if pd.notna(value) else '暂无正样本'


def render_workflow() -> None:
    st.subheader('从行为信号到运营动作')
    steps = [
        ('01', 'monitoring', '分析行为', '整理浏览、搜索与购买记录'),
        ('02', 'groups', '识别客群', '区分待转化与复购客户'),
        ('03', 'query_stats', '确定优先级', '预测未来 7 天购买倾向'),
        ('04', 'inventory_2', '推荐商品', '根据历史行为给出推荐理由'),
    ]
    workflow = st.container(horizontal=True, vertical_alignment='center', gap='small')
    for index, (number, icon, title, description) in enumerate(steps):
        with workflow.container(key=f'workflow-step-{index}', border=True, height=158):
            st.caption(f'步骤 {number}')
            st.markdown(f':material/{icon}: **{title}**')
            st.caption(description)
        if index < len(steps) - 1:
            workflow.markdown(':material/arrow_forward:')


def render_results(report: dict) -> None:
    init_ai_state()
    model = report['model']
    test = model['models'][model['selected_model']]['test']
    summary = report.get('business_summary', {})
    fraction = summary.get('top_k_fraction', test.get('top_k_fraction', 0.1))
    precision = summary.get('top_k_precision', test.get('precision_at_10'))
    recall = summary.get('top_k_recall', test.get('recall_at_10'))
    lift = summary.get('lift_at_10')
    metric_columns = st.columns(4, gap='small')
    metric_columns[0].metric('测试集随机基准', percent(summary.get('baseline_positive_rate', test.get('positive_rate'))),
                             help=f"最终测试集购买率，样本数 {test.get('n', 0):,}", border=True)
    metric_columns[1].metric(f'Top {fraction:.0%} 转化率', percent(precision),
                             help='购买倾向排名靠前用户中的实际购买比例', border=True)
    metric_columns[2].metric(f'Top {fraction:.0%} 购买召回', percent(recall),
                             help='测试集中实际购买用户被优先名单覆盖的比例', border=True)
    metric_columns[3].metric(f'Lift@Top {fraction:.0%}', f'{lift:.2f}x' if isinstance(lift, (int, float)) else '不可用',
                             help='名单转化率相对测试集购买基准的倍数', border=True)

    st.caption(f"样本规模：{report['users']:,} 位客户 · {report['rows']:,} 条行为记录 · 数据日期 {report['event_range'][0][:10]} 至 {report['event_range'][1][:10]} UTC")

    render_workflow()

    st.subheader('业务解读')
    st.caption(summary.get('evaluation_note', '以上为历史样本离线排序评估，不代表因果增量。'))
    with st.container(border=True):
        if isinstance(lift, (int, float)):
            st.markdown(f"购买倾向排名前 {fraction:.0%} 的名单覆盖了测试集中 **{percent(recall)}** 的实际购买用户；转化率为 **{percent(precision)}**，相对随机排序基准为 **{lift:.2f} 倍**。")
        else:
            st.markdown(f"购买倾向排名前 {fraction:.0%} 的名单召回为 **{percent(recall)}**，名单转化率为 **{percent(precision)}**。")
        st.markdown('按近 30 天行为分层制定触达策略；商品推荐基于加购与购买共现，候选不足时使用热门商品补位。')

    brief = build_growth_strategy_brief(report)
    check = validate_report(brief, report)
    config = load_ai_config()
    st.subheader('AI 运营简报')
    with st.container(border=True):
        st.caption('本地证据模式 · 数字来自当前评估报告')
        if check['all_present'] and check['causal_warning_present']:
            st.markdown(clean_ai_output(brief))
        else:
            st.warning('简报未通过数字与因果边界核验，已隐藏。')

        st.divider()
        st.markdown('**外部大模型**')
        st.badge('配置已就绪' if config.ready else '使用本地模式',
                 icon=':material/check_circle:' if config.ready else ':material/info:',
                 color='green' if config.ready else 'blue')
        st.caption(f'{config.provider} · {config.model or "模型未配置"} · 请求仅在主动点击后发送')
        with st.expander('检查配置项'):
            st.write(f"AI 开关：{'已开启' if config.enabled else '未开启'}")
            st.write(f"API 密钥：{'已加载' if config.api_key else '缺失'}")
            st.write(f"接口地址：{'已配置' if config.base_url else '缺失'}")
            st.write(f"模型名称：{'已配置' if config.model else '缺失'}")
        render_strategy_ai(report, config)

    operating = report.get('operating_snapshot', {})
    event_start, event_end = report.get('event_range', [None, None])
    with st.expander('数据边界与评估口径'):
        if event_start and event_end:
            st.write(f'事件范围：{event_start[:10]} 至 {event_end[:10]} UTC。')
        if operating.get('cutoff'):
            st.write(f"画像演示评分点：{operating['cutoff'][:10]} UTC；预测标签截止：{operating.get('label_end', '')[:10]} UTC。{operating.get('scope', '')}")
        for limitation in report.get('limitations', []):
            st.markdown(f'- {limitation}')


def render_quality(report: dict) -> None:
    st.subheader('数据质量')
    quality = report.get('data_quality', {})
    rows = [('数据来源', report['source']), ('抽样事件数', f"{report['rows']:,}"), ('抽样客户数', f"{report['users']:,}"),
            ('最早事件（UTC）', report['event_range'][0]), ('最晚事件（UTC）', report['event_range'][1])]
    for label, key in [('缺失时间戳', 'missing_timestamp_rows'), ('去重后重复记录', 'duplicate_rows'),
                       ('购物车及购买事件缺失商品编号', 'missing_item_rows')]:
        rows.append((label, quality.get(key, '请重新生成评估产物')))
    quality_df = pd.DataFrame(rows, columns=['检查项目', '结果'])
    quality_df['结果'] = quality_df['结果'].astype(str)
    st.dataframe(
        quality_df,
        width='stretch',
        hide_index=True,
        column_config={
            '检查项目': st.column_config.TextColumn(width='medium'),
            '结果': st.column_config.TextColumn(width='medium'),
        },
        height=280,
    )


def render_model(report: dict) -> None:
    metrics = report['model']
    st.subheader('未来 7 天购买倾向')
    st.caption('每周用过去 30 天的用户行为构建快照；训练集、验证集和测试集按时间分离。')
    cols = st.columns(4)
    model_result = metrics['models'][metrics['selected_model']]
    test = model_result['test']
    for col, label, value in zip(cols, ['选中模型', '测试样本', '正类率', '平均精确率'],
        [metrics['selected_model'], f"{test['n']:,}", f"{test['positive_rate']:.2%}", f"{test['pr_auc']:.4f}" if test.get('pr_auc') is not None else '不适用']):
        col.metric(label, value, border=True)
    rows = []
    for name, result in metrics['models'].items():
        valid, test = result['validation'], result['test']
        rows.append({'模型': '逻辑回归' if name == 'logistic' else 'LightGBM / 树模型',
            '验证集平均精确率': valid.get('pr_auc'), '测试集平均精确率': test.get('pr_auc'),
            '前 10% 精准率': test.get('precision_at_10'), '前 10% 召回率': test.get('recall_at_10'),
            '概率误差': test.get('brier'), '样本数': test.get('n')})
    render_table(pd.DataFrame(rows).round(4))
    if 'validation_label_end' in report:
        render_table(pd.DataFrame([
            ('训练', report['train_cutoff_end'], report['train_label_end']),
            ('验证', report['validation_cutoff_end'], report['validation_label_end']),
            ('测试', report['test_cutoff_end'], report['test_label_end']),
        ], columns=['数据集', '末次预测时点（UTC）', '最晚标签截止（UTC）']))
        st.caption(f"验证开始 {report['validation_cutoff_start']} · 测试开始 {report['test_cutoff_start']}。")
    st.subheader('时间稳定性')
    segments = pd.DataFrame(metrics.get('stability', {}).get('segments', []))
    columns = {'分组': '预测日期', 'n': '样本数', 'positive_rate': '正类率', 'pr_auc': '平均精确率',
               'precision_at_10': '前 10% 精准率', 'recall_at_10': '前 10% 召回率', 'brier': '概率误差'}
    if not segments.empty:
        segments = segments[list(columns)].rename(columns=columns)
    render_table(segments.round(4).fillna('无法计算'))


def render_recommendations(report: dict) -> None:
    st.subheader('商品协同过滤与热门基线')
    st.caption('ItemCF 只使用预测时点之前同一用户的加购和购买商品；未来 7 天实际购买作为离线命中标签。')
    results = report['recommendations']['holdout_windows']
    if not results:
        st.info('当前样本没有可评估的时间窗口。')
        return
    columns = {'cutoff':'预测时点','users':'评估用户','future_buyers':'未来购买用户',
        'itemcf_recall_at_10':'ItemCF 召回@10','popular_recall_at_10':'热门召回@10',
        'itemcf_ndcg_at_10':'ItemCF 排序质量','itemcf_candidate_coverage':'个性化候选覆盖率','recommendation_coverage':'推荐覆盖率'}
    table = pd.DataFrame(results)[list(columns)].rename(columns=columns)
    for col in list(columns.values())[3:]:
        table[col] = table[col].map(percent)
    table['预测时点'] = table['预测时点'].str[:10]
    render_table(table)
    st.subheader('分群召回')
    segment_rows = [
        {'预测日期': window['cutoff'][:10], '历史分群': name, '评估用户': stats['users'],
         '未来购买用户': stats['future_buyers'], '实际购买商品数': stats['target_items'],
         '命中商品数': stats['hits'], 'ItemCF 召回@10': percent(stats['recall_at_10'])}
        for window in results for name, stats in window.get('recall_by_segment', {}).items()
    ]
    if segment_rows:
        render_table(pd.DataFrame(segment_rows))
        st.caption('按预测前是否有加购或购买分群。召回为命中商品数除以实际购买商品数，仅计个性化候选。')
    else:
        st.info('重新运行训练入口后可查看分群召回。')
    st.info('商品标题不可用，商品及品类使用匿名编码；价位为分位桶，不表示实际货币金额。浏览事件没有商品标识，因此不用于商品级个性化。', icon=':material/info:')


st.markdown('''<style>
[data-testid="stAppViewContainer"] { background: #F6F8FA; }
main .block-container { max-width: 1560px; padding-top: 1.8rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: #F0F4F5; border-right: 1px solid #D9E2E6; }
[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #D9E2E6; border-top: 3px solid #0F766E;
  border-radius: 6px; padding: .95rem 1rem; min-height: 108px; box-shadow: 0 3px 12px rgba(23, 33, 43, .05); }
[data-testid="stMetricLabel"] { color: #596B76; font-size: .83rem; }
[data-testid="stMetricValue"] { color: #17212B; font-weight: 650; letter-spacing: 0; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: #D9E2E6; border-radius: 6px; box-shadow: 0 3px 12px rgba(23, 33, 43, .035); }
.st-key-workflow-step-0 { background: #EAF5F3; border-top: 3px solid #0F766E; border-radius: 6px; }
.st-key-workflow-step-1 { background: #EEF3FC; border-top: 3px solid #2563EB; border-radius: 6px; }
.st-key-workflow-step-2 { background: #FFF5E8; border-top: 3px solid #D97706; border-radius: 6px; }
.st-key-workflow-step-3 { background: #FCEFEA; border-top: 3px solid #C2410C; border-radius: 6px; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: .25rem; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding: .45rem .55rem; border-radius: 5px; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #E4ECEE; }
.table-wrap { overflow-x: auto; border: 1px solid #D9E2E6; border-radius: 6px; background: #FFFFFF; }
table { width: 100%; border-collapse: collapse; font-size: 13px; color: #17212B; }
th { background: #E8EEF0; color: #33434D; font-weight: 650; text-align: left; white-space: nowrap; }
th, td { padding: 10px 12px; border-bottom: 1px solid #E8ECEE; }
tbody tr:hover { background: #F2F7F7; }
@media (max-width: 760px) {
  main .block-container { padding: 1rem .8rem 2rem; }
  [data-testid="stMetric"] { min-height: 96px; padding: .75rem; }
}
</style>''', unsafe_allow_html=True)

report_file = REPORT_DIR / 'growth_metrics.json'
if not report_file.exists():
    st.title('用户行为分析与智能增长推荐系统')
    st.warning('还没有生成增长分析结果。请确认 RecSys 数据已解压，然后用指定环境运行 `run_growth.py`。')
    st.stop()

report = json.loads(report_file.read_text(encoding='utf-8'))
revision = report_file.stat().st_mtime_ns
with st.sidebar:
    st.markdown('### 栖点')
    st.caption('用户增长决策台')
    page = st.radio('工作区', ['项目总览', '用户洞察', '数据与模型', '行为分析'], key='growth_page')
    st.caption('真实历史日志 · 离线评估')

if page == '用户洞察':
    data = {name: load_table(name, revision) for name in ('recommendations', 'retention')}
    data['metrics'] = report
    data['revision'] = revision
    with st.sidebar:
        st.markdown('#### 筛选客户')
        all_customers = load_table('customers', revision)
        segment = st.selectbox('用户分层', ['全部分群', *all_customers.user_segment.unique()], key='audit_segment')
        priority = st.selectbox('触达优先级', ['全部优先级', *all_customers.recommendation_priority.unique()], key='audit_priority')
        query = st.text_input('搜索客户编号', placeholder='输入匿名客户编号', key='audit_customer_query')

page_titles = {'项目总览': '用户行为分析与智能增长推荐系统', '用户洞察': '客户分层与留存',
               '数据与模型': '模型评估与推荐效果', '行为分析': '行为趋势与路径'}
st.caption(f"栖点 · 用户增长 / {page}")
st.title(page_titles[page])
previous_page = st.session_state.get('growth_previous_page')
page_changed = previous_page != page
st.session_state['growth_previous_page'] = page
if page_changed:
    components.html('''<script>
const parentWindow = window.parent;
const resetMainScroll = () => parentWindow.document.querySelector('[data-testid="stMain"]')?.scrollTo(0, 0);
resetMainScroll();
const resetTimer = setInterval(resetMainScroll, 50);
setTimeout(() => clearInterval(resetTimer), 3000);
</script>''', height=0)
if page == '项目总览':
    render_results(report)
elif page == '用户洞察':
    render_overview(data, segment, priority, query)
elif page == '行为分析':
    render_behavior({'revision': revision})
else:
    render_quality(report)
    render_model(report)
    render_recommendations(report)
