from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.features.windows import FEATURE_COLUMNS, build_snapshot_dataset, time_split
from src.models.train import train_models

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data' / 'raw' / 'recsys_2025'
OUTPUT_DIR = ROOT / 'reports' / 'evaluation' / 'growth'
SAMPLE_MODULUS = 64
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


def _itemcf(events: pd.DataFrame, cutoff: pd.Timestamp, limit: int = 1000):
    history = events.loc[events.timestamp.lt(cutoff) & events.event_type.isin(['add_to_cart', 'purchase']) & events.item_id.notna(), ['user_id', 'item_id']].drop_duplicates()
    baskets = history.groupby('user_id').item_id.agg(lambda values: list(dict.fromkeys(values.tolist()))[-40:])
    pairs: Counter[tuple[str, str]] = Counter()
    popularity: Counter[str] = Counter()
    for basket in baskets:
        popularity.update(basket)
        for left, right in itertools.combinations(basket, 2):
            pairs[left, right] += 1
            pairs[right, left] += 1
    similar: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (left, right), count in pairs.items():
        similar[left].append((right, float(count / np.sqrt(popularity[left] * popularity[right]))))
    neighbors = {item: sorted(values, key=lambda row: (-row[1], row[0]))[:100] for item, values in similar.items()}
    return neighbors, popularity.most_common(limit)


def _recommend(user_history: list[str], neighbors, popular, limit: int = 10):
    history = set(user_history)
    scores: Counter[str] = Counter()
    reasons: dict[str, str] = {}
    for item in history:
        for candidate, score in neighbors.get(item, []):
            if candidate not in history:
                scores[candidate] += score
                reasons.setdefault(candidate, '与你近期加购或购买的商品共同出现（ItemCF）')
    ranked = [(item, score, reasons[item]) for item, score in sorted(scores.items(), key=lambda row: (-row[1], row[0]))[:limit]]
    present = {item for item, _, _ in ranked} | history
    for item, _ in popular:
        if len(ranked) == limit:
            break
        if item not in present:
            ranked.append((item, 0.0, '热门商品补位'))
            present.add(item)
    return ranked


def _ranking_metrics(frame: pd.DataFrame, events: pd.DataFrame) -> dict:
    results = []
    for cutoff in sorted(frame.cutoff.drop_duplicates()):
        part = frame.loc[frame.cutoff.eq(cutoff)]
        neighbors, popular = _itemcf(events, cutoff)
        before = events.loc[events.timestamp.lt(cutoff) & events.event_type.isin(['add_to_cart', 'purchase']) & events.item_id.notna()]
        history = before.groupby('user_id').item_id.agg(lambda values: list(dict.fromkeys(values.tolist()))[-40:]).to_dict()
        after = events.loc[events.timestamp.gt(cutoff) & events.timestamp.le(part.label_end.max()) & events.event_type.eq('purchase') & events.item_id.notna()]
        actual = after.groupby('user_id').item_id.agg(lambda values: set(values)).to_dict()
        hot_hits = 0
        ndcg = []
        segments = {name: Counter() for name in ('冷启动', '已活跃')}
        for raw_user in part.user_id:
            user, target = str(raw_user), actual.get(str(raw_user), set())
            user_history = history.get(user, [])
            group = segments['已活跃' if user_history else '冷启动']
            group['users'] += 1
            if not target:
                continue
            group['future_buyers'] += 1
            rec_items = [item for item, _, _ in _recommend(user_history, neighbors, [])]
            group['hits'] += len(set(rec_items) & target)
            group['target_items'] += len(target)
            history_set = set(user_history)
            filtered_hot_items = [item for item, _ in popular if item not in history_set][:10]
            hot_hits += len(set(filtered_hot_items) & target)
            dcg = sum(1 / np.log2(rank + 2) for rank, item in enumerate(rec_items) if item in target)
            ideal = sum(1 / np.log2(rank + 2) for rank in range(min(len(target), 10)))
            ndcg.append(dcg / ideal if ideal else 0.0)
        denominator = sum(group['target_items'] for group in segments.values())
        hits = sum(group['hits'] for group in segments.values())
        future_buyers = sum(group['future_buyers'] for group in segments.values())
        recall_by_segment = {
            name: {'users': group['users'], 'future_buyers': group['future_buyers'],
                   'target_items': group['target_items'], 'hits': group['hits'],
                   'recall_at_10': group['hits'] / group['target_items'] if group['target_items'] else None}
            for name, group in segments.items()
        }
        personalized_users = sum(any(item in neighbors for item in history.get(str(user), [])) for user in part.user_id)
        complete_fallback = len(popular) >= 10
        results.append({'cutoff': cutoff.isoformat(), 'users': len(part), 'future_buyers': future_buyers,
            'itemcf_recall_at_10': hits / denominator if denominator else None,
            'recall_by_segment': recall_by_segment,
            'popular_recall_at_10': hot_hits / denominator if denominator else None,
            'itemcf_ndcg_at_10': float(np.mean(ndcg)) if ndcg else None,
            'itemcf_candidate_coverage': personalized_users / len(part) if len(part) else 0.0,
            'recommendation_coverage': float(complete_fallback) if len(part) else 0.0})
    return {'holdout_windows': results, 'candidate_scope': 'snapshot users; uncatalogued future items remain misses'}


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


def build_growth_report(
    data_dir: str | Path = DATA_DIR,
    output_dir: str | Path = OUTPUT_DIR,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict:
    total_steps = 12

    def progress(step: int, label: str) -> None:
        if progress_callback is not None:
            progress_callback(step, total_steps, label)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    progress(0, '准备输出目录')
    events = load_growth_events(data_dir)
    progress(1, '加载行为数据')
    catalog = pd.read_parquet(Path(data_dir) / 'product_properties.parquet', columns=['sku', 'category', 'price'])
    progress(2, '读取商品目录')
    snapshots = _add_rfm(build_snapshot_dataset(events, observation_days=30, prediction_days=7, step_days=7), events, catalog)
    progress(3, '构建用户快照')
    train, valid, test = time_split(snapshots)
    progress(4, '切分训练验证测试窗口')
    metrics = train_models(snapshots, output / 'models')
    progress(5, '训练并评估模型')
    latest = snapshots.loc[snapshots.cutoff.eq(snapshots.cutoff.max())].copy()
    latest = _segment_latest(train, latest)
    progress(6, '生成最新用户分层')
    import joblib
    bundle = joblib.load(output / 'models' / f"{metrics['selected_model']}.joblib")
    latest['purchase_probability_7d'] = bundle['model'].predict_proba(latest[FEATURE_COLUMNS])[:, 1]
    past = events.loc[events.timestamp.lt(latest.cutoff.iloc[0]) & events.event_type.isin(['add_to_cart', 'purchase']) & events.item_id.notna()]
    histories = past.groupby('user_id').item_id.agg(lambda values: list(dict.fromkeys(values.tolist()))[-40:])
    users = latest.merge(histories.rename('_history'), left_on='user_id', right_index=True, how='left')
    users['_history'] = users['_history'].map(lambda value: value if isinstance(value, list) else [])
    last_purchase = events.loc[events.event_type.eq('purchase') & events.timestamp.lt(users.cutoff.iloc[0])].groupby('user_id').timestamp.max()
    users['days_since_last_purchase'] = (users.cutoff - users.user_id.map(last_purchase)).dt.total_seconds().div(86400).clip(lower=0)
    users.loc[~users['ever_purchase'], 'days_since_last_purchase'] = np.nan
    purchases = events.loc[events.event_type.eq('purchase') & events.timestamp.lt(users.cutoff.iloc[0])]
    users['first_purchase'] = users.user_id.map(purchases.groupby('user_id').timestamp.min())
    users['customer_id'] = users.user_id.map(lambda value: hashlib.blake2s(value.encode(), digest_size=8).hexdigest().upper())
    users['recommendation_priority'] = users.purchase_probability_7d.rank(pct=True).map(lambda value: '优先触达' if value >= .9 else '持续观察' if value >= .5 else '低频培育')
    progress(7, '生成客户画像')
    neighbors, popular = _itemcf(events, latest.cutoff.iloc[0])
    catalog = catalog.assign(item_key=catalog.sku.astype(str)).set_index('item_key')
    recommendations = []
    for customer_id, history in users[['customer_id', '_history']].itertuples(index=False):
        for rank, (item, score, reason) in enumerate(_recommend(history, neighbors, popular), 1):
            product = catalog.loc[item] if item in catalog.index else None
            recommendations.append({'customer_id': customer_id,
                'item_id': f"SKU-{hashlib.blake2s(item.encode(), digest_size=8).hexdigest().upper()}",
                'rank': rank, 'score': score, 'reason': reason,
                'category_id': str(product.category) if product is not None else '未知',
                'price_bucket': str(product.price) if product is not None else '未知'})
    recommendations = pd.DataFrame(recommendations)
    progress(8, '生成商品推荐')
    rec_metrics = _ranking_metrics(test, events)
    progress(9, '计算推荐评估指标')

    purchases = events.loc[events.event_type.eq('purchase')]
    user_purchase = purchases.assign(month=purchases.timestamp.dt.tz_localize(None).dt.to_period('M').astype(str))
    first_month = user_purchase.groupby('user_id').month.min().rename('cohort')
    cohort = user_purchase[['user_id', 'month']].drop_duplicates().join(first_month, on='user_id')
    month_ordinals = pd.PeriodIndex(cohort.month, freq='M').asi8
    cohort_ordinals = pd.PeriodIndex(cohort.cohort, freq='M').asi8
    cohort['month_index'] = (month_ordinals - cohort_ordinals).astype(int)
    retention = cohort.groupby(['cohort', 'month_index']).user_id.nunique().rename('retained').reset_index()
    cohort_size = cohort.loc[cohort.month_index.eq(0)].groupby('cohort').user_id.nunique()
    retention['cohort_size'] = retention.cohort.map(cohort_size)
    retention['retention_rate'] = retention.retained / retention.cohort_size
    behavior_trend, behavior_paths = _build_behavior_cache(events)

    events.to_parquet(output / 'events.parquet', index=False)
    users.drop(columns='_history').to_parquet(output / 'customers.parquet', index=False)
    recommendations.to_parquet(output / 'recommendations.parquet', index=False)
    retention.to_parquet(output / 'retention.parquet', index=False)
    behavior_trend.to_parquet(output / 'behavior_trend.parquet', index=False)
    behavior_paths.to_parquet(output / 'behavior_paths.parquet', index=False)
    progress(10, '生成行为分析缓存')
    selected_test = metrics['models'][metrics['selected_model']]['test']
    baseline_rate = selected_test.get('positive_rate')
    top_precision = selected_test.get('precision_at_10')
    lift_at_10 = top_precision / baseline_rate if isinstance(top_precision, (int, float)) and isinstance(baseline_rate, (int, float)) and baseline_rate > 0 else None
    report = {'source': 'Synerise RecSys Challenge 2025',
        'event_range': [events.timestamp.min().isoformat(), events.timestamp.max().isoformat()],
        'sampling': {'rule': f'client_id hash modulo {SAMPLE_MODULUS}; all selected users events retained', 'seed': 2026},
        'rows': len(events), 'users': int(events.user_id.nunique()),
        'data_quality': {
            'missing_timestamp_rows': int(events.timestamp.isna().sum()),
            'duplicate_rows': int(events.duplicated(['user_id', 'timestamp', 'event_type', 'item_id']).sum()),
            'missing_item_rows': int(events.loc[events.event_type.isin(['add_to_cart', 'purchase', 'remove_from_cart']), 'item_id'].isna().sum()),
        },
        'event_counts': {str(key): int(value) for key, value in events.event_type.value_counts().items()},
        'snapshot_count': len(snapshots), 'train_cutoff_end': train.cutoff.max().isoformat(),
        'train_label_end': train.label_end.max().isoformat(),
        'validation_cutoff_start': valid.cutoff.min().isoformat(), 'validation_cutoff_end': valid.cutoff.max().isoformat(),
        'validation_label_end': valid.label_end.max().isoformat(),
        'test_cutoff_start': test.cutoff.min().isoformat(), 'test_cutoff_end': test.cutoff.max().isoformat(),
        'test_label_end': test.label_end.max().isoformat(),
        'operating_snapshot': {'cutoff': latest.cutoff.iloc[0].isoformat(), 'label_end': latest.label_end.iloc[0].isoformat(),
                               'overlaps_test': bool(latest.cutoff.isin(test.cutoff).any()),
                               'scope': '历史画像与推荐演示评分点；若与测试期重合，不视为独立线上评分或额外测试证据。'},
        'business_summary': {'test_rows': selected_test.get('n'), 'baseline_positive_rate': baseline_rate,
                             'top_k_fraction': selected_test.get('top_k_fraction', 0.1), 'top_k_precision': top_precision,
                             'top_k_recall': selected_test.get('recall_at_10'), 'lift_at_10': lift_at_10,
                             'evaluation_note': 'Top-K 为历史测试集离线排序指标，不代表因果增量。'},
        'segment_counts': {str(key): int(value) for key, value in users.user_segment.value_counts().items()},
        'priority_counts': {str(key): int(value) for key, value in users.recommendation_priority.value_counts().items()},
        'recommendation_reason_examples': recommendations.reason.dropna().drop_duplicates().head(3).tolist(),
        'model': metrics, 'recommendations': rec_metrics,
        'limitations': ['事件日期为 2022 年历史数据。', 'page_visit 不包含商品 SKU，不能证明具体商品曾被浏览。',
            'price 为匿名分位桶，不能解释为实际金额或收入。', '模型预测与推荐是观察性离线结果，不代表因果增长。']}
    progress(11, '整理评估摘要')
    (output / 'growth_metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    progress(12, '写入评估产物')
    return report
