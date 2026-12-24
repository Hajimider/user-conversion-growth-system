-- =============================================================================
-- 02_sliding_window_features.hql
-- 30 天滑窗用户行为特征聚合 + 未来 7 天标签 + 双过渡周防泄漏隔离
-- 对齐 src/features/windows.py (FEATURE_VERSION = 'conversion_features_v3', 20 维)
--
-- 【数仓调优与防数据倾斜说明】
-- 1. 分区裁剪：观测窗仅扫 (cutoff_dt - 31d, cutoff_dt]，标签窗仅扫 (cutoff_dt, cutoff_dt + 8d]。
--    外加 1 天缓冲兼容 UTC 秒级边界，再用 event_unix_ts 精确卡死半开区间。
-- 2. 小表 MapJoin：dim_product_properties（~3.3 万 SKU）远小于行为事实表，
--    开启 auto.convert.join 后走 Map-side Broadcast Join，彻底避免商品维表 Shuffle。
-- 3. 热点高频用户防倾斜（加盐两阶段聚合）：
--    电商日志中爬虫/超级买家单用户可能贡献数万条事件，直接按 user_id GROUP BY 易拖慢尾节点。
--    对可加指标（SUM/COUNT）可在子查询内追加随机盐 salt = CAST(FLOOR(RAND() * 16) AS INT)，
--    先按 (user_id, salt) 局部预聚合，再去掉 salt 二次汇总；
--    对精确去重指标（COUNT DISTINCT item_id / category / day）保留无盐分组或改用
--    hive.groupby.skewindata=true 拆成两阶段 MR/Tez 任务。
-- 4. 缺失值语义：mean_price_bucket_30d / max_price_bucket_30d 保留原生 NULL，
--    不得使用 COALESCE(..., 0)，避免与真实价格桶 0 混淆（对齐 LightGBM 原生缺失路由）。
--
-- 【时间切分与防标签泄漏隔离（精确对齐 reports/latest/snapshots.parquet 15 个周截点）】
--   - train                 : 2022-07-23 ~ 2022-09-10 (8 周, 317,303 快照)
--   - embargo_train_valid   : 2022-09-17              (1 个过渡周, 41,683 快照; label_end=09-24 触碰 valid 起点)
--   - valid                 : 2022-09-24 ~ 2022-10-01 (2 周, 81,103 快照)
--   - embargo_valid_test    : 2022-10-08              (1 个过渡周, 39,498 快照; label_end=10-15 触碰 test 起点)
--   - test                  : 2022-10-15 ~ 2022-10-29 (3 周, 120,659 快照)
--   注：下游训练/评估必须过滤 WHERE split_tag IN ('train', 'valid', 'test')，严禁将两个过渡周混入。
--
-- 运行参数示例（单截点跑批）：
--   hive -hivevar cutoff_dt=2022-10-29 -hivevar cutoff_ts='2022-10-29 00:26:20' \
--        -hivevar dim_dt=2022-11-09 -f 02_sliding_window_features.hql
-- =============================================================================

USE recsys_growth;

SET hive.exec.dynamic.partition = true;
SET hive.exec.dynamic.partition.mode = nonstrict;
SET hive.auto.convert.join = true;
SET hive.mapjoin.smalltable.filesize = 67108864;
SET hive.optimize.skewjoin = true;
SET hive.skewjoin.key = 100000;
SET hive.groupby.skewindata = false;  -- 仅在精确 COUNT(DISTINCT) 严重长尾时临时置 true

WITH params AS (
    SELECT
        CAST('${hivevar:cutoff_ts}' AS TIMESTAMP)                    AS cutoff_ts,
        unix_timestamp('${hivevar:cutoff_ts}', 'yyyy-MM-dd HH:mm:ss') AS cutoff_unix_ts,
        30 * 86400                                                   AS obs_sec,
        7 * 86400                                                    AS label_sec
),
-- 1. 观测窗明细：严格左开右闭 (cutoff - 30d, cutoff]，并 Broadcast Join 商品属性维表
obs_events AS (
    SELECT /*+ MAPJOIN(p) */
        e.user_id,
        e.event_unix_ts,
        e.event_type,
        e.item_id,
        e.dt AS event_dt,
        p.category,
        p.price_bucket,
        pr.cutoff_ts,
        pr.cutoff_unix_ts,
        IF(e.event_unix_ts > pr.cutoff_unix_ts - pr.label_sec, 1, 0) AS is_recent_7d
    FROM dwd_user_events_di e
    CROSS JOIN params pr
    LEFT JOIN (
        SELECT sku, category, price_bucket
        FROM dim_product_properties
        WHERE dt = '${hivevar:dim_dt}'
    ) p
        ON e.item_id = p.sku
    WHERE e.dt BETWEEN date_sub('${hivevar:cutoff_dt}', 31) AND '${hivevar:cutoff_dt}'
      AND e.event_unix_ts >  pr.cutoff_unix_ts - pr.obs_sec
      AND e.event_unix_ts <= pr.cutoff_unix_ts
),
-- 2A. 可加行为计数：加盐两阶段预聚合（化解超级高频用户数据倾斜）
--     注意：先在 salted_obs 子查询内固定生成 salt，再在 salted_counts 中按 (user_id, salt) 分组
salted_obs AS (
    SELECT
        user_id,
        CAST(FLOOR(RAND(2026) * 16) AS INT) AS salt,
        event_type,
        event_unix_ts,
        is_recent_7d,
        price_bucket
    FROM obs_events
),
salted_counts AS (
    SELECT
        user_id,
        salt,
        SUM(IF(event_type = 'view', 1, 0))                                     AS view_cnt,
        SUM(IF(event_type = 'search', 1, 0))                                   AS search_cnt,
        SUM(IF(event_type = 'add_to_cart', 1, 0))                              AS cart_cnt,
        SUM(IF(event_type = 'remove_from_cart', 1, 0))                         AS remove_cnt,
        SUM(IF(event_type = 'purchase', 1, 0))                                 AS purchase_cnt,
        SUM(IF(is_recent_7d = 1 AND event_type = 'view', 1, 0))                AS r7_view_cnt,
        SUM(IF(is_recent_7d = 1 AND event_type = 'search', 1, 0))              AS r7_search_cnt,
        SUM(IF(is_recent_7d = 1 AND event_type = 'add_to_cart', 1, 0))         AS r7_cart_cnt,
        SUM(IF(is_recent_7d = 1 AND event_type = 'remove_from_cart', 1, 0))    AS r7_remove_cnt,
        SUM(IF(is_recent_7d = 1 AND event_type = 'purchase', 1, 0))            AS r7_purchase_cnt,
        MAX(event_unix_ts)                                                     AS max_event_unix_ts,
        SUM(IF(price_bucket IS NOT NULL, price_bucket, 0.0))                   AS sum_price_bucket,
        SUM(IF(price_bucket IS NOT NULL, 1, 0))                                AS cnt_price_bucket,
        MAX(price_bucket)                                                      AS max_price_bucket
    FROM salted_obs
    GROUP BY user_id, salt
),
user_counts AS (
    SELECT
        user_id,
        SUM(view_cnt)           AS view_count,
        SUM(search_cnt)         AS search_count,
        SUM(cart_cnt)           AS add_to_cart_count,
        SUM(remove_cnt)         AS remove_from_cart_count,
        SUM(purchase_cnt)       AS purchase_count,
        SUM(r7_view_cnt)        AS recent_7d_views,
        SUM(r7_search_cnt)      AS recent_7d_searches,
        SUM(r7_cart_cnt)        AS recent_7d_add_to_cart,
        SUM(r7_remove_cnt)      AS recent_7d_remove_from_cart,
        SUM(r7_purchase_cnt)    AS recent_7d_purchases,
        MAX(max_event_unix_ts)  AS last_event_unix_ts,
        -- 保持缺失为 NULL，避免与真实价格桶 0 混淆
        CASE
            WHEN SUM(cnt_price_bucket) > 0 THEN SUM(sum_price_bucket) / SUM(cnt_price_bucket)
            ELSE CAST(NULL AS DOUBLE)
        END                     AS mean_price_bucket_30d,
        MAX(max_price_bucket)   AS max_price_bucket_30d
    FROM salted_counts
    GROUP BY user_id
),
-- 2B. 精确去重指标（活跃天数 / 去重商品 / 去重类目）
user_distincts AS (
    SELECT
        user_id,
        COUNT(DISTINCT event_dt)  AS active_days,
        COUNT(DISTINCT item_id)   AS unique_items,
        COUNT(DISTINCT category)  AS unique_categories_30d
    FROM obs_events
    GROUP BY user_id
),
-- 3. 未来 7 天购买标签窗：(cutoff, cutoff + 7d]，严禁与观测窗发生重叠
future_buyers AS (
    SELECT DISTINCT
        e.user_id
    FROM dwd_user_events_di e
    CROSS JOIN params pr
    WHERE e.dt BETWEEN '${hivevar:cutoff_dt}' AND date_add('${hivevar:cutoff_dt}', 8)
      AND e.event_type = 'purchase'
      AND e.event_unix_ts >  pr.cutoff_unix_ts
      AND e.event_unix_ts <= pr.cutoff_unix_ts + pr.label_sec
)
INSERT OVERWRITE TABLE dws_user_window_features_wf PARTITION (dt = '${hivevar:cutoff_dt}')
SELECT
    c.user_id,
    pr.cutoff_ts,
    pr.cutoff_unix_ts,
    c.view_count,
    c.search_count,
    c.add_to_cart_count,
    c.remove_from_cart_count,
    c.purchase_count,
    d.active_days,
    d.unique_items,
    (pr.cutoff_unix_ts - c.last_event_unix_ts) / 86400.0 AS days_since_last_event,
    c.recent_7d_views,
    c.recent_7d_searches,
    c.recent_7d_add_to_cart,
    c.recent_7d_remove_from_cart,
    c.recent_7d_purchases,
    COALESCE(
        (c.recent_7d_views + c.recent_7d_searches + c.recent_7d_add_to_cart
         + c.recent_7d_remove_from_cart + c.recent_7d_purchases) * 1.0
        / NULLIF(c.view_count + c.search_count + c.add_to_cart_count
                 + c.remove_from_cart_count + c.purchase_count, 0),
        0.0
    ) AS recent_7d_activity_ratio,
    COALESCE(c.add_to_cart_count * 1.0 / NULLIF(c.view_count, 0), 0.0) AS cart_to_view_ratio,
    COALESCE(c.purchase_count * 1.0 / NULLIF(c.view_count, 0), 0.0)    AS purchase_to_view_ratio,
    (c.add_to_cart_count - c.remove_from_cart_count)                   AS net_add_to_cart,
    c.mean_price_bucket_30d,
    c.max_price_bucket_30d,
    d.unique_categories_30d,
    CAST(from_unixtime(pr.cutoff_unix_ts + pr.label_sec) AS TIMESTAMP) AS label_end_ts,
    CASE
        WHEN '${hivevar:cutoff_dt}' > '2022-10-29' THEN CAST(NULL AS TINYINT)
        WHEN fb.user_id IS NOT NULL THEN CAST(1 AS TINYINT)
        ELSE CAST(0 AS TINYINT)
    END AS label_7d,
    -- 双过渡周隔离标识：保证前一阶段 label_end < 后一阶段 cutoff，消除标签窗口泄漏
    CASE
        WHEN '${hivevar:cutoff_dt}' <= '2022-09-10' THEN 'train'
        WHEN '${hivevar:cutoff_dt}' =  '2022-09-17' THEN 'embargo_train_valid'
        WHEN '${hivevar:cutoff_dt}' BETWEEN '2022-09-24' AND '2022-10-01' THEN 'valid'
        WHEN '${hivevar:cutoff_dt}' =  '2022-10-08' THEN 'embargo_valid_test'
        WHEN '${hivevar:cutoff_dt}' BETWEEN '2022-10-15' AND '2022-10-29' THEN 'test'
        ELSE 'scoring'
    END AS split_tag
FROM user_counts c
INNER JOIN user_distincts d
    ON c.user_id = d.user_id
CROSS JOIN params pr
LEFT JOIN future_buyers fb
    ON c.user_id = fb.user_id;
