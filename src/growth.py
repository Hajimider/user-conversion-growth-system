from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.features.windows import FEATURE_COLUMNS, build_snapshot_dataset, time_split
from src.models.train import train_models

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data' / 'raw' / 'recsys_2025'
OUTPUT_DIR = ROOT / 'reports' / 'latest'
SAMPLE_MODULUS = 128
FILES = {'add_to_cart.parquet': 'add_to_cart', 'page_visit.parquet': 'view', 'product_buy.parquet': 'purchase',
         'remove_from_cart.parquet': 'remove_from_cart', 'search_query.parquet': 'search'}
EVENT_LABELS = {
    'view': '浏览', 'search': '搜索', 'add_to_cart': '加购',
    'purchase': '购买', 'remove_from_cart': '移出购物车',
}


def load_growth_events(data_dir: str | Path = DATA_DIR, sample_modulus: int = SAMPLE_MODULUS) -> pd.DataFrame:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f'RecSys data directory does not exist: {root}')
    events = []
    for filename, event_type in FILES.items():
        path = root / 'input' / filename
        if not path.exists():
            raise FileNotFoundError(f'Required RecSys event file is missing: {path}')
        for batch in pq.ParquetFile(path).iter_batches(batch_size=250_000):
            frame = batch.to_pandas()
            selected = frame.loc[pd.util.hash_pandas_object(frame.client_id, index=False) % sample_modulus == 0].copy()
            if selected.empty:
                continue
            events.append(pd.DataFrame({'user_id': selected.client_id.astype('int64').astype('string'),
                'timestamp': pd.to_datetime(selected.timestamp, utc=True), 'event_type': event_type,
                'item_id': selected['sku'].astype('Int64').astype('string') if 'sku' in selected else pd.Series(pd.NA, index=selected.index, dtype='string')}))
    clean = pd.concat(events, ignore_index=True).drop_duplicates(['user_id', 'timestamp', 'event_type', 'item_id'])
    return clean.sort_values('timestamp').reset_index(drop=True)


def _add_rfm(snapshots: pd.DataFrame, events: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    snapshots = snapshots.copy()
    snapshots['days_since_last_purchase'] = np.nan
    snapshots['rfm_frequency'] = 0
    snapshots['price_bucket_preference'] = np.nan
    sku_price = catalog.set_index('sku').price
    purchases = events.loc[events.event_type.eq('purchase') & events.item_id.notna()]
    snapshots['ever_purchase'] = False
    for cutoff in snapshots.cutoff.drop_duplicates():
        mask = snapshots.cutoff.eq(cutoff)
        past_users = purchases.loc[purchases.timestamp.le(cutoff), 'user_id'].unique()
        snapshots.loc[mask, 'ever_purchase'] = snapshots.loc[mask, 'user_id'].isin(past_users).to_numpy()
        observed = purchases.loc[purchases.timestamp.gt(cutoff - pd.Timedelta(days=30)) & purchases.timestamp.le(cutoff)].copy()
        if observed.empty:
            continue
        observed['_price_bucket'] = sku_price.reindex(observed.item_id.astype(int).to_numpy()).to_numpy()
        stats = observed.groupby('user_id').agg(last_purchase=('timestamp', 'max'), rfm_frequency=('item_id', 'count'), price_bucket_preference=('_price_bucket', 'median'))
        current = snapshots.loc[mask, ['user_id', 'cutoff']].merge(stats, left_on='user_id', right_index=True, how='left')
        recency = (current['cutoff'] - current['last_purchase']).dt.total_seconds().div(86400).clip(lower=0)
        snapshots.loc[mask, 'days_since_last_purchase'] = recency.to_numpy()
        snapshots.loc[mask, 'rfm_frequency'] = current.rfm_frequency.fillna(0).astype(int).to_numpy()
        snapshots.loc[mask, 'price_bucket_preference'] = current.price_bucket_preference.to_numpy()
    return snapshots


def _segment_latest(train: pd.DataFrame, latest: pd.DataFrame) -> pd.DataFrame:
    features = ['days_since_last_purchase', 'rfm_frequency', 'price_bucket_preference']
    current = latest.copy()
    current['user_segment'] = np.where(current.ever_purchase, '沉睡客户', '其他行为待转化')
    shallow_browsers = ~current.ever_purchase & current.view_count.gt(0)
    current.loc[shallow_browsers, 'user_segment'] = '浅层浏览访客'
    high_intent = ~current.ever_purchase & current.add_to_cart_count.gt(0)
    current.loc[high_intent, 'user_segment'] = '高意向加购待转化'
    if train.empty or not set(features).issubset(train.columns):
        return current
    purchased = train.loc[train.rfm_frequency.gt(0), features].copy()
    purchased['price_bucket_preference'] = purchased.price_bucket_preference.fillna(purchased.price_bucket_preference.median())
    if len(purchased) < 6:
        return current
    scaler = StandardScaler().fit(purchased[features])
    cluster = KMeans(n_clusters=3, random_state=2026, n_init=10).fit(scaler.transform(purchased[features]))
    profile = purchased.assign(cluster=cluster.labels_).groupby('cluster')[features].mean()
    ranked = profile.sort_values(['rfm_frequency', 'days_since_last_purchase'], ascending=[False, True]).index.tolist()
    names = {ranked[0]: '高频复购', ranked[-1]: '待唤醒', ranked[1]: '稳健回购'}
    eligible = current.rfm_frequency.gt(0)
    cluster_features = current.loc[eligible, features].copy()
    cluster_features['days_since_last_purchase'] = cluster_features['days_since_last_purchase'].fillna(purchased['days_since_last_purchase'].median())
    cluster_features['price_bucket_preference'] = cluster_features['price_bucket_preference'].fillna(purchased['price_bucket_preference'].median())
    labels = cluster.predict(scaler.transform(cluster_features))
    current.loc[eligible, 'user_segment'] = pd.Series(labels, index=current.index[eligible]).map(names).fillna('稳健回购')
    return current


def _build_behavior_cache(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    behavior = events[['user_id', 'timestamp', 'event_type']].copy()
    behavior['week'] = behavior.timestamp.dt.tz_localize(None).dt.to_period('W').dt.start_time
    behavior['event_name'] = behavior.event_type.map(EVENT_LABELS).fillna(behavior.event_type)
    trend = behavior.groupby(['week', 'event_name']).user_id.nunique().rename('customers').reset_index()

    transitions = behavior.sort_values(['user_id', 'timestamp'], kind='stable')
    transitions = transitions[['user_id', 'timestamp', 'event_name']].copy()
    transitions['next_event'] = transitions.groupby('user_id').event_name.shift(-1)
    transitions = transitions.dropna(subset=['next_event'])
    transitions['path'] = transitions.event_name + ' → ' + transitions.next_event
    transitions['is_same_event'] = transitions.event_name.eq(transitions.next_event)
    paths = (transitions.groupby(['path', 'is_same_event']).size().rename('occurrences').reset_index()
             .sort_values(['occurrences', 'path'], ascending=[False, True], kind='stable').reset_index(drop=True))
    return trend, paths


def _retention_7d(events: pd.DataFrame) -> pd.DataFrame:
    activity = events.assign(cohort_date=events.timestamp.dt.floor("D"))[["user_id", "cohort_date"]].drop_duplicates()
    activity["first_day"] = activity.groupby("user_id").cohort_date.transform("min")
    activity["retained_7d"] = activity.cohort_date.eq(activity.first_day + pd.Timedelta(days=7))
    return (activity.groupby("first_day").agg(cohort_users=("user_id", "nunique"),
            retained_users_7d=("user_id", lambda users: users[activity.loc[users.index, "retained_7d"]].nunique()))
            .assign(retention_rate_7d=lambda frame: frame.retained_users_7d / frame.cohort_users)
            .reset_index().rename(columns={"first_day": "cohort_date"}))


def build_growth_report(
    data_dir: str | Path = DATA_DIR,
    output_dir: str | Path = OUTPUT_DIR,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict:
    total_steps = 10

    def progress(step: int, label: str) -> None:
        if progress_callback is not None:
            progress_callback(step, total_steps, label)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    progress(0, '加载 RecSys 行为日志')
    events = load_growth_events(data_dir)
    catalog = pd.read_parquet(Path(data_dir) / 'product_properties.parquet', columns=['sku', 'category', 'price'])
    snapshots = _add_rfm(build_snapshot_dataset(events, observation_days=30, prediction_days=7, step_days=7), events, catalog)
    progress(1, '构造时间滑窗与 RFM 特征')
    train, valid, test = time_split(snapshots)
    metrics = train_models(snapshots, output / 'models')
    latest = snapshots.loc[snapshots.cutoff.eq(snapshots.cutoff.max())].copy()
    latest = _segment_latest(train, latest)
    import joblib
    bundle = joblib.load(output / 'models' / f"{metrics['selected_model']}.joblib")
    latest['purchase_probability_7d'] = bundle['model'].predict_proba(latest[FEATURE_COLUMNS])[:, 1]
    purchases = events.loc[events.event_type.eq('purchase')]
    last_purchase = purchases.loc[purchases.timestamp.lt(latest.cutoff.iloc[0])].groupby('user_id').timestamp.max()
    first_purchase = purchases.loc[purchases.timestamp.lt(latest.cutoff.iloc[0])].groupby('user_id').timestamp.min()
    latest['days_since_last_purchase'] = (latest.cutoff - latest.user_id.map(last_purchase)).dt.total_seconds().div(86400).clip(lower=0)
    latest.loc[~latest['ever_purchase'], 'days_since_last_purchase'] = np.nan
    latest['first_purchase'] = latest.user_id.map(first_purchase)
    latest['customer_id'] = latest.user_id.map(lambda value: hashlib.blake2s(value.encode(), digest_size=8).hexdigest().upper())
    latest['recommendation_priority'] = latest.purchase_probability_7d.rank(pct=True).map(lambda value: '优先触达' if value >= .9 else '持续观察' if value >= .5 else '低频培育')

    retention = _retention_7d(events)
    behavior_trend, behavior_paths = _build_behavior_cache(events)
    from src.sql_analysis import run_sql_analysis
    from src.statistics.analysis import (
        behavior_summary,
        compare_add_to_cart,
        logistic_association,
    )
    behavior = behavior_summary(events)
    sql_summary = run_sql_analysis(events)
    regression = logistic_association(snapshots)
    cart_stats = compare_add_to_cart(snapshots)
    progress(7, '完成统计与 SQL 分析')

    events.to_parquet(output / 'events.parquet', index=False)
    snapshots.to_parquet(output / 'snapshots.parquet', index=False)
    latest.to_parquet(output / 'customers.parquet', index=False)
    retention.to_parquet(output / 'retention.parquet', index=False)
    behavior_trend.to_parquet(output / 'behavior_trend.parquet', index=False)
    behavior_paths.to_parquet(output / 'behavior_paths.parquet', index=False)
    (output / 'behavior_summary.json').write_text(json.dumps(behavior, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    (output / 'sql_analysis.json').write_text(json.dumps(sql_summary, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    (output / 'cart_association.json').write_text(json.dumps(cart_stats, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    selected_test = metrics['models'][metrics['selected_model']]['test']
    baseline_rate = selected_test.get('positive_rate')
    top_precision = selected_test.get('precision_at_10')
    lift_at_10 = top_precision / baseline_rate if isinstance(top_precision, (int, float)) and baseline_rate else None
    report = {
        'source': 'Synerise RecSys Challenge 2025',
        'event_range': [events.timestamp.min().isoformat(), events.timestamp.max().isoformat()],
        'rows': len(events), 'users': int(events.user_id.nunique()),
        'event_counts': {str(key): int(value) for key, value in events.event_type.value_counts().items()},
        'snapshot_count': len(snapshots), 'train_cutoff_end': train.cutoff.max().isoformat(),
        'validation_cutoff_start': valid.cutoff.min().isoformat(), 'test_cutoff_start': test.cutoff.min().isoformat(),
        'business_summary': {'test_rows': selected_test.get('n'), 'baseline_positive_rate': baseline_rate,
            'top_k_fraction': selected_test.get('top_k_fraction', .1), 'top_k_precision': top_precision,
            'top_k_recall': selected_test.get('recall_at_10'), 'lift_at_10': lift_at_10},
        'segment_counts': {str(key): int(value) for key, value in latest.user_segment.value_counts().items()},
        'priority_counts': {str(key): int(value) for key, value in latest.recommendation_priority.value_counts().items()},
        'behavior': behavior, 'sql': sql_summary, 'statistics': regression,
        'model': metrics,
        'limitations': ['数据为 2022 年历史行为。', '商品价格为匿名分位桶。', '模型输出是离线预测结果。']
    }
    (output / 'growth_metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    progress(10, '写入 reports/latest')
    return report
