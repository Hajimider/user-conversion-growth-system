# 数据字典与产物契约

原始数据进流程后，先经过 `src/data/pipeline.py` 对齐成下面这套内部字段，再给 SQL 统计、滑窗特征和模型使用。

## 内部事件字段

| 字段 | 类型 | 含义 | 必需 |
| --- | --- | --- | --- |
| `user_id` | string | 用户或客户端编号 | 是 |
| `timestamp` | UTC datetime | 事件时间 | 是 |
| `event_type` | enum | `view`、`search`、`add_to_cart`、`remove_from_cart`、`purchase` 或 `unknown` | 是 |
| `item_id` | string/null | 商品编号；`page_visit` 与 `search_query` 留空 | 否 |
| `session_id` | string/null | 会话编号；原始日志未提供，全留空 | 否 |
| `event_type_raw` | string | 保留原始事件名，方便核对 | 自动生成 |

`normalize_events()` 兼容常见别名（`client_id`、`customer_id`、`visitorid`、`datetime`、`sku`）。遇到不认识的事件类型，先标成 `unknown` 写进质量报告，再在主流程里去掉并计数，不会直接扔掉不管。

主数据来自 `data/raw/recsys_2025/` 的 Parquet 文件，包括 `product_properties.parquet`（类目与匿名价格分位桶）以及 `input/` 下的 5 份行为日志。抽样按 `client_id` 固定哈希取模（默认 `sample_modulus = 128`，可在 `config.yaml` 或命令行改），被抽中的用户保留全部事件，不按是否下单过滤。去重按 `user_id / timestamp / event_type / item_id / session_id` 去掉完全相同的行。

## 数据质量报告

每次跑 `python run.py` 都会把审计结果写进 [`reports/latest/data_quality.json`](../reports/latest/data_quality.json)。当前这一版的实测数：

- 原始总行数：`175,637,473`（按 `modulus=128` 抽样）
- 清洗前：`1,378,764` 行，其中完全重复 `191,860` 行（`13.92%`）
- 清洗后：`1,186,904` 行、`146,255` 位用户、`33,392` 件去重商品，未知事件 `0`，缺失或异常时间戳 `0`
- 缺失率：`item_id` 为 `94.00%`（大多落在浏览和搜索），`session_id` 为 `100.00%`
- 时间跨度：`2022-06-23T00:26:20+00:00` 至 `2022-11-09T23:58:10+00:00`

## 下游产物

| 文件（位于 `reports/latest/`） | 内容与口径 |
| --- | --- |
| `snapshots.parquet` | 30 天滑窗特征（`conversion_features_v3`，20 维，含 `mean_price_bucket_30d`、`max_price_bucket_30d`、`unique_categories_30d`）、`cutoff`、`label`、`label_end` 及 RFM 代理字段。价格桶缺失保留为 NaN，真实价格桶 `0` 不与缺失混淆。|
| `customers.parquet` | `2022-11-09` 未来 7 天打分表（`44,964` 行，无标签）；已删明文 `user_id`，只留 BLAKE2s 哈希脱敏的 `customer_id`，另含 `user_segment`、`purchase_probability_7d`、`propensity_band`、`recommendation_priority`、`recommended_action`、`frequency_cap_note` |
| `retention.parquet` | D7 活跃留存表（`133` 个队列，末尾观察不满 7 天的已去掉） |
| `sql_analysis.json` | PostgreSQL 顺序漏斗（`view → add_to_cart → purchase`）、5 类行为 UV、日去重 DAU 与不含购买自计数的活跃分层购买率 |
| `cart_association.json` | 训练期每人最后一条快照上的加购卡方检验、Newcombe 95% 区间与 Cramér's V |
| `ab_test_plan.json` | 基于测试集 `0.426%` 购买率的 A/B 样本量与实验规则 |
| `models/metrics.json` | 逻辑回归（`log1p`）与 LightGBM 的验证/测试指标、校准曲线、分窗稳定性及 LightGBM 分裂增益占比 |


### 相邻行为流转口径

`behavior_paths.parquet` 与 `behavior_summary.json` 中的相邻行为流转仅统计同一用户时间严格递增且间隔不超过 24 小时（`0 < delta_seconds <= 86400`）的相邻跨事件对，剔除无法判定先后顺序的同秒并发事件及超过 24 小时的跨天间隔；具体排除数量记录在 `behavior_summary.json` 的 `excluded_same_second_pairs` 与 `excluded_over_gap_pairs` 字段中。

## 统计与趋势口径更新

- LightGBM 保留价格桶 NaN，使用原生缺失路由。逻辑回归仅在训练管道内按训练集条件中位数插补。统计 Logit 删除 `max_price_bucket_30d` 的冗余项，增加 `price_bucket_spread = max - mean`，并记录 `dropped_redundant` 与 VIF。
- `behavior_summary.json` 的周趋势只保留覆盖完整 7 个自然日的周。本次数据剔除首周 `2022-06-20` 和末周 `2022-11-07`，共保留 19 个完整周。
- `growth_metrics.json.retention_summary` 同时记录按用户人数加权的 D7 留存率 `d7_weighted_rate` 和按队列日均的 `d7_unweighted_daily_mean`，并披露首日队列观测窗起点左删失。
- LightGBM 早停只使用训练集末段子集，最终模型选型验证集不参与早停。
