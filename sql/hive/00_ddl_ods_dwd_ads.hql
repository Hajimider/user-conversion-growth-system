-- =============================================================================
-- 00_ddl_ods_dwd_ads.hql
-- RecSys 2025 用户转化预测与智能运营决策系统 - Hive 数仓分层 DDL
-- 引擎兼容：Apache Hive 3.x / Spark SQL（ORC + SNAPPY + 分区 dt）
-- 数据口径：对齐 src/data/pipeline.py、src/features/windows.py、src/growth.py
-- =============================================================================

CREATE DATABASE IF NOT EXISTS recsys_growth
COMMENT 'RecSys 2025 用户转化预测与智能运营数仓';

USE recsys_growth;

-- -----------------------------------------------------------------------------
-- 1. ODS 层：原始行为日志（百万级抽样 / 全量亿级可扩展）
--    原始文件：product_buy / add_to_cart / remove_from_cart / page_visit / search_query
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ods_recsys_events_raw (
    client_id       STRING  COMMENT '原始客户端/用户 ID',
    event_ts        STRING  COMMENT '原始 UTC 时间戳字符串',
    event_type_raw  STRING  COMMENT '原始事件类型（page_visit/search_query/add_to_cart/remove_from_cart/product_buy）',
    sku             STRING  COMMENT '商品 SKU，浏览/搜索场景允许为 NULL',
    session_id      STRING  COMMENT '会话 ID，原始日志未提供，保留 NULL 不造假 ID'
)
COMMENT 'ODS-原始零售用户行为事件日志（按天分区）'
PARTITIONED BY (dt STRING COMMENT 'UTC 业务日期 yyyy-MM-dd')
STORED AS ORC
TBLPROPERTIES (
    'orc.compress' = 'SNAPPY',
    'transactional' = 'false'
);

-- -----------------------------------------------------------------------------
-- 2. DIM 层：商品属性维表（product_properties.parquet）
--    注意：price_bucket 为匿名价格分位桶，缺失保留 NULL，不可与真实桶 0 混淆
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_product_properties (
    sku             STRING  COMMENT '商品 SKU（主键）',
    category        STRING  COMMENT '商品类目 ID',
    price_bucket    DOUBLE  COMMENT '匿名价格分位桶（缺失保留 NULL）'
)
COMMENT 'DIM-商品类目与匿名价格分位桶维表（快照分区）'
PARTITIONED BY (dt STRING COMMENT '维表快照日期 yyyy-MM-dd')
STORED AS ORC
TBLPROPERTIES (
    'orc.compress' = 'SNAPPY'
);

-- -----------------------------------------------------------------------------
-- 3. DWD 层：归一化与去重后的明细事件事实表
--    对齐 CANONICAL_COLUMNS + event_type_raw 契约
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dwd_user_events_di (
    user_id         STRING  COMMENT '统一用户 ID',
    event_ts        TIMESTAMP COMMENT 'UTC 事件时间戳',
    event_unix_ts   BIGINT  COMMENT 'UTC 秒级时间戳（便于窗口间隔与流转排序）',
    event_type      STRING  COMMENT '归一化事件枚举：view/search/add_to_cart/remove_from_cart/purchase',
    item_id         STRING  COMMENT '归一化商品 ID（可为 NULL）',
    session_id      STRING  COMMENT '会话 ID（原始未提供，保持 NULL）',
    event_type_raw  STRING  COMMENT '原始事件名称（便于审计回溯）'
)
COMMENT 'DWD-去重归一化用户行为明细表（按天分区、按用户分桶示例）'
PARTITIONED BY (dt STRING COMMENT 'UTC 业务日期 yyyy-MM-dd')
CLUSTERED BY (user_id) INTO 64 BUCKETS
STORED AS ORC
TBLPROPERTIES (
    'orc.compress' = 'SNAPPY'
);

-- -----------------------------------------------------------------------------
-- 4. DWS 层：30 天滑窗用户行为特征宽表（conversion_features_v3，20 维 + RFM + 标签）
--    分桶说明：按 dt 分区 + 按 user_id 分桶，加速下游训练切分与历史关联
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dws_user_window_features_wf (
    user_id                      STRING    COMMENT '用户 ID',
    cutoff_ts                    TIMESTAMP COMMENT '观测截止时点（特征仅使用 timestamp <= cutoff_ts）',
    cutoff_unix_ts               BIGINT    COMMENT '观测截止秒级时间戳',
    -- 30 天行为计数（5 维）
    view_count                   BIGINT    COMMENT '近 30 天浏览次数',
    search_count                 BIGINT    COMMENT '近 30 天搜索次数',
    add_to_cart_count            BIGINT    COMMENT '近 30 天加购次数',
    remove_from_cart_count       BIGINT    COMMENT '近 30 天移出购物车次数',
    purchase_count               BIGINT    COMMENT '近 30 天购买次数',
    -- 活跃与覆盖（2 维）
    active_days                  BIGINT    COMMENT '近 30 天活跃天数',
    unique_items                 BIGINT    COMMENT '近 30 天去重商品数',
    -- 新鲜度（1 维）
    days_since_last_event        DOUBLE    COMMENT '距最近一次交互天数',
    -- 近 7 天动态（6 维）
    recent_7d_views              BIGINT    COMMENT '近 7 天浏览次数',
    recent_7d_searches           BIGINT    COMMENT '近 7 天搜索次数',
    recent_7d_add_to_cart        BIGINT    COMMENT '近 7 天加购次数',
    recent_7d_remove_from_cart   BIGINT    COMMENT '近 7 天移出购物车次数',
    recent_7d_purchases          BIGINT    COMMENT '近 7 天购买次数',
    recent_7d_activity_ratio     DOUBLE    COMMENT '近 7 天行为量占近 30 天比例',
    -- 转化比率与净加购（3 维）
    cart_to_view_ratio           DOUBLE    COMMENT '加购浏览比',
    purchase_to_view_ratio       DOUBLE    COMMENT '购买浏览比',
    net_add_to_cart              BIGINT    COMMENT '净加购次数（add - remove，仅用于预测模型，统计 Logit 剔除）',
    -- 商品属性（3 维，缺失保留 NULL）
    mean_price_bucket_30d        DOUBLE    COMMENT '近 30 天平均价格桶（缺失为 NULL）',
    max_price_bucket_30d         DOUBLE    COMMENT '近 30 天最高价格桶（缺失为 NULL）',
    unique_categories_30d        BIGINT    COMMENT '近 30 天去重类目数',
    -- 未来 7 天预测标签与隔离标识（打分快照 label_7d 置 NULL）
    label_end_ts                 TIMESTAMP COMMENT '标签窗口结束时间 cutoff_ts + 7d',
    label_7d                     TINYINT   COMMENT '未来 7 天是否购买（0/1；打分快照为 NULL）',
    split_tag                    STRING    COMMENT '时间隔离切分标签：train/embargo_train_valid/valid/embargo_valid_test/test/scoring'
)
COMMENT 'DWS-30 天滑窗用户特征与 7 天标签宽表（conversion_features_v3）'
PARTITIONED BY (dt STRING COMMENT '观测截点日期 yyyy-MM-dd')
CLUSTERED BY (user_id) INTO 64 BUCKETS
STORED AS ORC
TBLPROPERTIES (
    'orc.compress' = 'SNAPPY'
);

-- -----------------------------------------------------------------------------
-- 5. ADS 层：漏斗、流转、RFM 分层与脱敏触达名单
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ads_funnel_daily_stats (
    event_date        STRING  COMMENT '统计日期 yyyy-MM-dd',
    views             BIGINT  COMMENT '当日浏览次数',
    searches          BIGINT  COMMENT '当日搜索次数',
    carts             BIGINT  COMMENT '当日加购次数',
    removes           BIGINT  COMMENT '当日移出购物车次数',
    purchases         BIGINT  COMMENT '当日购买次数',
    active_users      BIGINT  COMMENT '当日去重活跃用户数（DAU）'
)
COMMENT 'ADS-日度行为汇总与 DAU 指标表'
PARTITIONED BY (dt STRING COMMENT '跑批日期 yyyy-MM-dd')
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

CREATE TABLE IF NOT EXISTS ads_behavior_transition_top10 (
    rank_num          INT     COMMENT '流转排名 1-10',
    transition_path   STRING  COMMENT '相邻跨事件路径（如 搜索 -> 浏览）',
    occurrences       BIGINT  COMMENT '有效流转次数（0 < delta_seconds <= 86400）',
    window_start_dt   STRING  COMMENT '统计起始日期',
    window_end_dt     STRING  COMMENT '统计结束日期'
)
COMMENT 'ADS-排除同秒并发与跨天间隔后的 Top-10 行为流转表'
PARTITIONED BY (dt STRING COMMENT '跑批日期 yyyy-MM-dd')
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

CREATE TABLE IF NOT EXISTS ads_rfm_user_segment (
    user_id                       STRING    COMMENT '用户 ID（仅数仓内网使用，导出需脱敏）',
    cutoff_ts                     TIMESTAMP COMMENT '分层截点时间',
    ever_purchase                 BOOLEAN   COMMENT '历史是否曾购买',
    rfm_frequency                 BIGINT    COMMENT '近 30 天购买频次',
    days_since_last_purchase_all  DOUBLE    COMMENT '距历史最近购买天数',
    days_since_last_purchase_30d  DOUBLE    COMMENT '距近 30 天最近购买天数',
    price_bucket_preference       DOUBLE    COMMENT '近 30 天购买价格桶中位数偏好',
    view_count                    BIGINT    COMMENT '近 30 天浏览次数',
    add_to_cart_count             BIGINT    COMMENT '近 30 天加购次数',
    user_segment                  STRING    COMMENT 'RFM+意向混合分层标签'
)
COMMENT 'ADS-用户 RFM 稳健分群结果表'
PARTITIONED BY (dt STRING COMMENT '分层快照日期 yyyy-MM-dd')
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

CREATE TABLE IF NOT EXISTS ads_user_score_snapshot (
    user_id                  STRING    COMMENT '用户 ID（内网打分键）',
    model_name               STRING    COMMENT '打分模型名称（logistic/lightgbm）',
    model_version            STRING    COMMENT '特征/模型版本（如 conversion_features_v3）',
    purchase_probability_7d  DOUBLE    COMMENT '未来 7 天预测购买概率'
)
COMMENT 'ADS-模型离线打分结果表（供下游策略匹配与脱敏导出）'
PARTITIONED BY (dt STRING COMMENT '打分截点日期 yyyy-MM-dd')
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

CREATE TABLE IF NOT EXISTS ads_targeting_contact_list_masked (
    customer_id              STRING    COMMENT 'SHA-256 加盐不可逆脱敏客户编号（16 位大写十六进制）',
    masked_id_hint           STRING    COMMENT 'mask() 二次掩码提示（仅审计展示）',
    user_segment             STRING    COMMENT 'RFM 分层标签',
    purchase_probability_7d  DOUBLE    COMMENT '未来 7 天购买概率',
    propensity_band          STRING    COMMENT '购买倾向分位带：前 10% / 其后 40% / 剩余 50%',
    recommendation_priority  STRING    COMMENT '触达优先级：优先触达 / 持续观察 / 低频培育',
    recommended_action       STRING    COMMENT '建议运营动作',
    frequency_cap_note       STRING    COMMENT '频控提示',
    prediction_end_dt        STRING    COMMENT '预测窗口截止日期'
)
COMMENT 'ADS-脱敏待触达名单导出表（严禁包含明文 user_id）'
PARTITIONED BY (dt STRING COMMENT '导出截点日期 yyyy-MM-dd')
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');
