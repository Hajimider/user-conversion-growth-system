from __future__ import annotations

import json
from threading import Event
import pandas as pd
import pytest
from fastapi import HTTPException
from streamlit.testing.v1 import AppTest

from src.ai import assistant as ai_assistant
from src.ai import config as ai_config
from src.ai.config import AIConfig
from src.growth import _add_rfm, _itemcf, _ranking_metrics, _recommend, _segment_latest, load_growth_events
from src.features.windows import FEATURE_COLUMNS
from src.ai.assistant import build_growth_strategy_brief, validate_report
from app import api


def test_growth_loader_hash_samples_complete_user_events(tmp_path):
    root = tmp_path / 'input'
    root.mkdir()
    frames = {
        'add_to_cart.parquet': pd.DataFrame({'client_id': [11, 11, 22], 'timestamp': pd.to_datetime(['2022-01-01', '2022-01-02', '2022-01-01']), 'sku': [1, 2, 3]}),
        'page_visit.parquet': pd.DataFrame({'client_id': [11, 22], 'timestamp': pd.to_datetime(['2022-01-03', '2022-01-03']), 'url': [7, 8]}),
        'product_buy.parquet': pd.DataFrame({'client_id': [11, 22], 'timestamp': pd.to_datetime(['2022-01-04', '2022-01-04']), 'sku': [2, 3]}),
        'remove_from_cart.parquet': pd.DataFrame({'client_id': [], 'timestamp': pd.to_datetime([]), 'sku': []}),
        'search_query.parquet': pd.DataFrame({'client_id': [], 'timestamp': pd.to_datetime([]), 'query': []}),
    }
    for name, frame in frames.items():
        frame.to_parquet(root / name)
    actual = load_growth_events(tmp_path, sample_modulus=1)
    assert actual.event_type.value_counts().to_dict() == {'add_to_cart': 3, 'view': 2, 'purchase': 2}
    assert actual.loc[actual.event_type.eq('view'), 'item_id'].isna().all()
    assert actual.timestamp.is_monotonic_increasing


def test_itemcf_obeys_cutoff_and_filters_seen_items():
    events = pd.DataFrame({
        'user_id': ['a', 'a', 'b', 'a'],
        'timestamp': pd.to_datetime(['2022-01-01', '2022-01-02', '2022-01-03', '2022-02-01'], utc=True),
        'event_type': ['add_to_cart', 'purchase', 'add_to_cart', 'purchase'],
        'item_id': ['1', '2', '1', '3'],
    })
    cutoff = pd.Timestamp('2022-01-10', tz='UTC')
    neighbors, popular = _itemcf(events, cutoff)
    assert '3' not in neighbors
    recs = _recommend(['1'], neighbors, popular)
    assert recs[0][0] == '2'
    assert '共同出现' in recs[0][2]


def test_itemcf_recall_by_history_excludes_fallback_and_counts_label_boundary():
    cutoff = pd.Timestamp('2022-01-05', tz='UTC')
    label_end = cutoff + pd.Timedelta(days=7)
    frame = pd.DataFrame({'user_id': ['active', 'cold', 'cold-no-purchase'],
                          'cutoff': cutoff, 'label_end': label_end})
    events = pd.DataFrame([
        ('active', cutoff - pd.Timedelta(days=1), 'add_to_cart', '1'),
        ('other', cutoff - pd.Timedelta(days=2), 'add_to_cart', '1'),
        ('other', cutoff - pd.Timedelta(days=1), 'purchase', '2'),
        ('active', cutoff, 'purchase', 'out-of-window'),
        ('active', label_end, 'purchase', '2'),
        ('cold', label_end, 'purchase', '2'),
        ('cold-no-purchase', label_end + pd.Timedelta(seconds=1), 'purchase', '2'),
    ], columns=['user_id', 'timestamp', 'event_type', 'item_id'])

    window = _ranking_metrics(frame, events)['holdout_windows'][0]
    assert window['itemcf_recall_at_10'] == .5
    assert window['popular_recall_at_10'] == 1
    assert window['recall_by_segment'] == {
        '冷启动': {'users': 2, 'future_buyers': 1, 'target_items': 1, 'hits': 0, 'recall_at_10': 0},
        '已活跃': {'users': 1, 'future_buyers': 1, 'target_items': 1, 'hits': 1, 'recall_at_10': 1},
    }
    cold_only = frame.loc[frame.user_id.eq('cold-no-purchase')]
    empty_window = _ranking_metrics(cold_only, events)['holdout_windows'][0]
    assert empty_window['recall_by_segment']['冷启动']['recall_at_10'] is None


def test_popular_recall_excludes_items_already_in_user_history():
    cutoff = pd.Timestamp('2022-01-10', tz='UTC')
    frame = pd.DataFrame({'user_id': ['active'], 'cutoff': [cutoff], 'label_end': [cutoff + pd.Timedelta(days=7)]})
    events = pd.DataFrame([
        ('active', cutoff - pd.Timedelta(days=3), 'add_to_cart', 'seen'),
        ('other', cutoff - pd.Timedelta(days=2), 'purchase', 'seen'),
        ('other', cutoff - pd.Timedelta(days=1), 'purchase', 'alternative'),
        ('active', cutoff + pd.Timedelta(days=1), 'purchase', 'seen'),
    ], columns=['user_id', 'timestamp', 'event_type', 'item_id'])
    events['timestamp'] = pd.to_datetime(events.timestamp, utc=True)

    window = _ranking_metrics(frame, events)['holdout_windows'][0]

    assert window['popular_recall_at_10'] == 0


def test_rfm_keeps_missing_purchase_profile_fields_null():
    cutoff = pd.Timestamp('2022-01-10', tz='UTC')
    snapshots = pd.DataFrame({'user_id': ['buyer', 'never'], 'cutoff': [cutoff, cutoff]})
    events = pd.DataFrame({
        'user_id': ['buyer', 'never'],
        'timestamp': pd.to_datetime([cutoff - pd.Timedelta(days=1), cutoff - pd.Timedelta(days=1)], utc=True),
        'event_type': ['purchase', 'view'], 'item_id': ['1', None],
    })
    catalog = pd.DataFrame({'sku': [1], 'price': [59.0]})

    result = _add_rfm(snapshots, events, catalog).set_index('user_id')

    assert result.loc['never', 'rfm_frequency'] == 0
    assert pd.isna(result.loc['never', 'price_bucket_preference'])
    assert pd.isna(result.loc['never', 'days_since_last_purchase'])
    assert not result.loc['never', 'ever_purchase']


def test_customer_segments_fit_training_rows_only():
    train = pd.DataFrame([[value] * len(FEATURE_COLUMNS) for value in range(1, 10)], columns=FEATURE_COLUMNS)
    train['purchase_count'] = [0, 0, 1, 1, 2, 2, 4, 4, 6]
    train['rfm_frequency'] = train.purchase_count
    train['days_since_last_purchase'] = [31, 31, 25, 20, 14, 10, 7, 3, 1]
    train['price_bucket_preference'] = [float(value) for value in range(9)]
    train['ever_purchase'] = train.rfm_frequency.gt(0)
    latest = train.iloc[:3].copy()
    latest['purchase_count'] = [0, 1, 4]
    latest['rfm_frequency'] = [0, 1, 4]
    latest['add_to_cart_count'] = [0, 1, 4]
    latest.loc[latest.ever_purchase.eq(False), 'price_bucket_preference'] = float('nan')
    latest['ever_purchase'] = [False, True, True]
    result = _segment_latest(train, latest)
    assert result.user_segment.iloc[0] == '浅层浏览访客'
    assert result.user_segment.iloc[1] != '浅层浏览访客'
    assert result.user_segment.iloc[2] != '浅层浏览访客'
    assert result.loc[result.ever_purchase.eq(False), 'price_bucket_preference'].isna().all()


def test_unpurchased_users_are_split_by_behavior_depth():
    latest = pd.DataFrame({
        'ever_purchase': [False, False, False], 'view_count': [0, 3, 4], 'add_to_cart_count': [0, 0, 1],
        'rfm_frequency': [0, 0, 0], 'days_since_last_purchase': [float('nan')] * 3,
        'price_bucket_preference': [float('nan')] * 3,
    })

    result = _segment_latest(pd.DataFrame(), latest)

    assert result.user_segment.tolist() == ['其他行为待转化', '浅层浏览访客', '高意向加购待转化']


def test_growth_user_api_handles_missing_and_returns_only_profile(monkeypatch, tmp_path):
    customers = pd.DataFrame([
        {'customer_id': 'A1B2C3D4', 'user_segment': '高频复购', 'purchase_probability_7d': .25,
         'rfm_frequency': 2, 'days_since_last_purchase': 3.0, 'price_bucket_preference': 12.0},
        {'customer_id': 'B1B2C3D4', 'user_segment': '浅层浏览访客', 'purchase_probability_7d': .05,
         'rfm_frequency': 0, 'days_since_last_purchase': float('nan'), 'price_bucket_preference': float('nan')},
    ])
    recommendations = pd.DataFrame([{'customer_id': 'A1B2C3D4', 'item_id': 'SKU-1', 'rank': 1,
        'category_id': '3', 'price_bucket': '12', 'reason': '共同出现'}])
    customers.to_parquet(tmp_path / 'customers.parquet')
    recommendations.to_parquet(tmp_path / 'recommendations.parquet')
    monkeypatch.setattr(api, 'GROWTH_DIR', tmp_path)
    api.load_growth_tables.cache_clear()
    assert api.growth_user('a1b2c3d4')['segment'] == '高频复购'
    unpurchased = api.growth_user('b1b2c3d4')
    assert unpurchased['price_bucket_preference'] is None
    assert unpurchased['days_since_last_purchase'] is None
    assert json.loads(json.dumps(unpurchased, allow_nan=False))['days_since_last_purchase'] is None
    with pytest.raises(HTTPException) as exc:
        api.growth_user('missing')
    assert exc.value.status_code == 404


def test_local_growth_brief_uses_report_metrics_and_checks_numbers():
    report = {
        'business_summary': {'test_rows': 1200, 'baseline_positive_rate': .004, 'top_k_fraction': .1,
            'top_k_precision': .03, 'top_k_recall': .6, 'lift_at_10': 7.5},
        'segment_counts': {'高意向加购待转化': 42, '浅层浏览访客': 300},
        'recommendation_reason_examples': ['共同出现（ItemCF）'],
    }

    brief = build_growth_strategy_brief(report)
    check = validate_report(brief, report)

    assert check['all_present']
    assert check['causal_warning_present']
    assert '0.40%' in brief and '3.00%' in brief and '60.00%' in brief and '7.50x' in brief
    assert '高意向加购待转化 42 人' in brief
    assert '共同出现（ItemCF）' in brief


def test_growth_report_validation_accepts_equivalent_numeric_formats():
    report = {
        'business_summary': {
            'test_rows': 241300,
            'baseline_positive_rate': .004355,
            'top_k_fraction': .1,
            'top_k_precision': .0306,
            'top_k_recall': .7031,
            'lift_at_10': 7.03,
        },
    }
    generated = '测试样本 241,300 条，基准率 0.44%，精准率 3.06%，召回率 70.31%，Lift 7.03x。以上不代表因果增量。'

    check = validate_report(generated, report)

    assert check['all_present']
    assert check['missing_numbers'] == []
    assert check['causal_warning_present']

    incomplete = validate_report(
        '测试样本 241,300 条，基准率 0.44%，精准率 3.06%，Lift 7.03x。以上不代表因果增量。',
        report,
    )
    assert incomplete['missing_numbers'] == ['70.31%']


def _write_dashboard_fixture(report_dir):
    report_dir.mkdir()
    report = {
        'source': 'test', 'users': 3, 'rows': 8, 'event_range': ['2022-01-01T00:00:00+00:00', '2022-02-01T00:00:00+00:00'],
        'data_quality': {}, 'limitations': ['测试数据边界'],
        'operating_snapshot': {'cutoff': '2022-01-25T00:00:00+00:00', 'label_end': '2022-02-01T00:00:00+00:00', 'overlaps_test': False, 'scope': '测试评分点'},
        'business_summary': {'test_rows': 20, 'baseline_positive_rate': .1, 'top_k_fraction': .1,
            'top_k_precision': .5, 'top_k_recall': .5, 'lift_at_10': 5.0, 'evaluation_note': '离线排序结果，不代表因果增量。'},
        'segment_counts': {'浅层浏览访客': 1, '高意向加购待转化': 1, '高频复购': 1},
        'recommendation_reason_examples': ['共同出现（ItemCF）'],
        'model': {'selected_model': 'tree', 'models': {
            'tree': {'test': {'n': 20, 'positive_rate': .1, 'pr_auc': .2, 'precision_at_10': .5, 'recall_at_10': .5, 'brier': .1, 'log_loss': .3},
                     'validation': {'pr_auc': .2}},
            'logistic': {'test': {'n': 20, 'positive_rate': .1, 'pr_auc': .15, 'precision_at_10': .4, 'recall_at_10': .4, 'brier': .12},
                         'validation': {'pr_auc': .15}},
        }, 'stability': {'segments': []}},
        'recommendations': {'holdout_windows': [{'cutoff': '2022-01-01T00:00:00+00:00', 'users': 3, 'future_buyers': 1,
            'itemcf_recall_at_10': 0.0, 'popular_recall_at_10': 0.0, 'itemcf_ndcg_at_10': 0.0,
            'itemcf_candidate_coverage': 0.0, 'recommendation_coverage': 1.0,
            'recall_by_segment': {'冷启动': {'users': 1, 'future_buyers': 1, 'target_items': 1, 'hits': 0, 'recall_at_10': 0.0}}}]},
    }
    (report_dir / 'growth_metrics.json').write_text(json.dumps(report, ensure_ascii=False), encoding='utf-8')
    customers = pd.DataFrame([
        {'customer_id': 'A1', 'user_segment': '浅层浏览访客', 'recommendation_priority': '优先触达', 'purchase_count': 0,
         'rfm_frequency': 0, 'days_since_last_purchase': float('nan'), 'price_bucket_preference': float('nan'),
         'first_purchase': pd.NaT, 'purchase_probability_7d': .9},
        {'customer_id': 'B2', 'user_segment': '高意向加购待转化', 'recommendation_priority': '持续观察', 'purchase_count': 0,
         'rfm_frequency': 0, 'days_since_last_purchase': float('nan'), 'price_bucket_preference': float('nan'),
         'first_purchase': pd.NaT, 'purchase_probability_7d': .5},
        {'customer_id': 'C3', 'user_segment': '高频复购', 'recommendation_priority': '低频培育', 'purchase_count': 2,
         'rfm_frequency': 2, 'days_since_last_purchase': 5.0, 'price_bucket_preference': 20.0,
         'first_purchase': pd.Timestamp('2022-01-01'), 'purchase_probability_7d': .1},
    ])
    customers.to_parquet(report_dir / 'customers.parquet')
    pd.DataFrame([
        {'customer_id': 'A1', 'item_id': 'SKU-1', 'rank': 1, 'category_id': '1', 'price_bucket': '2', 'reason': '共同出现（ItemCF）'},
        {'customer_id': 'B2', 'item_id': 'SKU-2', 'rank': 1, 'category_id': '2', 'price_bucket': '3', 'reason': '热门商品补位'},
    ]).to_parquet(report_dir / 'recommendations.parquet')
    pd.DataFrame({'cohort': ['2022-01'], 'month_index': [0], 'retained': [1], 'retention_rate': [1.0]}).to_parquet(report_dir / 'retention.parquet')
    pd.DataFrame({'user_id': ['u1', 'u1'], 'timestamp': pd.to_datetime(['2022-01-01', '2022-01-02'], utc=True),
                  'event_type': ['view', 'purchase'], 'item_id': ['1', '1']}).to_parquet(report_dir / 'events.parquet')


def test_growth_dashboard_navigation_and_filters_remain_interactive(monkeypatch, tmp_path):
    report_dir = tmp_path / 'growth'
    _write_dashboard_fixture(report_dir)
    monkeypatch.setenv('GROWTH_REPORT_DIR', str(report_dir))
    app_path = api.ROOT / 'app' / 'growth_dashboard.py'

    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception
    assert app.radio(key='growth_page').value == '项目总览'
    assert '10.00%' in '\n'.join(element.value for element in app.metric)
    assert len(app.metric) >= 4
    assert '从行为信号到运营动作' in '\n'.join(element.value for element in app.subheader)
    assert sum(':material/arrow_forward:' in element.value for element in app.markdown) == 3

    app.radio(key='growth_page').set_value('数据与模型').run()
    assert not app.exception
    assert app.radio(key='growth_page').value == '数据与模型'

    app.radio(key='growth_page').set_value('用户洞察').run()
    assert not app.exception
    assert app.radio(key='growth_page').value == '用户洞察'
    app.selectbox(key='audit_segment').set_value('浅层浏览访客').run()
    app.selectbox(key='audit_segment').set_value('全部分群').run()
    app.selectbox(key='audit_customer').set_value('A1').run()
    app.selectbox(key='audit_customer').set_value('B2').run()
    assert app.session_state['growth_selected_customer'] == 'B2'
    assert len(app.selectbox(key='audit_customer').options) <= 51
    assert not app.exception
    assert app.radio(key='growth_page').value == '用户洞察'

    app.radio(key='growth_page').set_value('行为分析').run()
    assert app.checkbox(key='include_same_event_paths').value is False
    app.checkbox(key='include_same_event_paths').set_value(True).run()
    assert not app.exception
    assert app.checkbox(key='include_same_event_paths').value is True
    assert app.radio(key='growth_page').value == '行为分析'
    app.radio(key='growth_page').set_value('用户洞察').run()
    assert app.selectbox(key='audit_customer').value == 'B2'


@pytest.mark.parametrize('task', ['profile', 'strategy'])
def test_growth_dashboard_ai_jobs_survive_navigation(monkeypatch, tmp_path, task):
    report_dir = tmp_path / 'growth'
    _write_dashboard_fixture(report_dir)
    monkeypatch.setenv('GROWTH_REPORT_DIR', str(report_dir))
    config = AIConfig(
        enabled=True, provider='test', api_key='mock-key', base_url='https://example.invalid',
        model='mock-model', timeout_seconds=1, max_tokens=20,
    )
    monkeypatch.setattr(ai_config, 'load_ai_config', lambda: config)

    started = Event()
    release = Event()
    finished = Event()
    result = 'mock-profile-result' if task == 'profile' else 'mock-strategy-result'

    def mock_api(*_args):
        started.set()
        try:
            assert release.wait(timeout=10)
            return result
        finally:
            finished.set()

    if task == 'profile':
        monkeypatch.setattr(ai_assistant, 'call_growth_ai_api', mock_api)
        target_page, button_key = '用户洞察', 'ai_A1'
    else:
        monkeypatch.setattr(ai_assistant, 'call_growth_strategy_ai_api', mock_api)
        monkeypatch.setattr(ai_assistant, 'validate_report', lambda *_args: {
            'all_present': True, 'causal_warning_present': True,
        })
        target_page, button_key = '项目总览', 'growth_strategy_ai'

    app = AppTest.from_file(str(api.ROOT / 'app' / 'growth_dashboard.py'), default_timeout=30).run()
    assert not app.exception
    if task == 'profile':
        app.radio(key='growth_page').set_value(target_page).run()
        app.selectbox(key='audit_customer').set_value('A1').run()

    app.button(key=button_key).click().run()
    assert started.wait(timeout=5)
    assert not app.exception

    other_page = '数据与模型' if target_page == '项目总览' else '行为分析'
    app.radio(key='growth_page').set_value(other_page).run()
    assert not app.exception
    if task == 'profile':
        assert app.session_state['growth_profile_ai_jobs']['A1']['status'] == 'running'
    else:
        assert app.session_state['growth_strategy_ai_job']['status'] == 'running'

    release.set()
    assert finished.wait(timeout=5)
    app.radio(key='growth_page').set_value(target_page).run()
    assert not app.exception
    assert result in '\n'.join(element.value for element in app.markdown)
    assert not app.button(key=button_key).disabled
