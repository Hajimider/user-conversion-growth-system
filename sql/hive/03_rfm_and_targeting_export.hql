-- =============================================================================
-- 03_rfm_and_targeting_export.hql
-- 去重稳健 RFM 分群 + 触达优先级矩阵 + sha2/mask 脱敏待触达名单导出
-- 对齐 src/growth.py (_add_rfm / _segment_latest / _assign_contact_strategy)
--
-- 说明：
--   1. 在 Hive 离线批处理侧用每名用户单条最新活跃快照计算稳健分位数（避免多滑窗重复加权），
--      结合规则层（高意向加购待转化 / 浅层浏览访客 / 沉睡客户 / 其他行为待转化）与
--      购买人群 NTILE(3) / 分位映射产出 7 类 RFM 标签（线上 Python 侧用训练期 KMeans 拟合）。
--   2. 导出表 ads_targeting_contact_list_masked 严格剔除明文 user_id，使用
--      SHA-256 加盐哈希截断 16 位大写十六进制作为 customer_id（与 Python BLAKE2s
--      digest_size=8 脱敏格式一致），并提供 mask() 二次掩码字段供审计展示。
--
-- 运行参数示例：
--   hive -hivevar cutoff_dt=2022-11-09 -hivevar cutoff_ts='2022-11-09 23:58:10' \
--        -hivevar pii_salt='<kms_managed_salt>' -f 03_rfm_and_targeting_export.hql
-- =============================================================================

USE recsys_growth;

SET hive.exec.dynamic.partition = true;
SET hive.exec.dynamic.partition.mode = nonstrict;
SET hive.auto.convert.join = true;

-- -----------------------------------------------------------------------------
-- 1. 去重稳健 RFM 分群（写入 ads_rfm_user_segment）
-- -----------------------------------------------------------------------------
WITH params AS (
    SELECT
        CAST('${hivevar:cutoff_ts}' AS TIMESTAMP)                     AS cutoff_ts,
        unix_timestamp('${hivevar:cutoff_ts}', 'yyyy-MM-dd HH:mm:ss') AS cutoff_unix_ts,
        30 * 86400                                                    AS obs_sec
),
-- 历史全部购买记录（用于判断 ever_purchase 与全量距上次购买天数）
all_purchases AS (
    SELECT /*+ MAPJOIN(p) */
        e.user_id,
        e.event_unix_ts,
        p.price_bucket
    FROM dwd_user_events_di e
    CROSS JOIN params pr
    LEFT JOIN (
        SELECT sku, price_bucket
        FROM dim_product_properties
        WHERE dt = '${hivevar:cutoff_dt}'
    ) p
        ON e.item_id = p.sku
    WHERE e.dt <= '${hivevar:cutoff_dt}'
      AND e.event_type = 'purchase'
      AND e.event_unix_ts <= pr.cutoff_unix_ts
),
rfm_history AS (
    SELECT
        user_id,
        MAX(event_unix_ts) AS last_purchase_all_ts
    FROM all_purchases
    GROUP BY user_id
),
rfm_recent_30d AS (
    SELECT
        ap.user_id,
        MAX(ap.event_unix_ts)                                  AS last_purchase_30d_ts,
        COUNT(1)                                               AS rfm_frequency,
        percentile_approx(ap.price_bucket, 0.5)                AS price_bucket_preference
    FROM all_purchases ap
    CROSS JOIN params pr
    WHERE ap.event_unix_ts > pr.cutoff_unix_ts - pr.obs_sec
    GROUP BY ap.user_id
),
-- 每名用户仅保留最新一条快照，保证 RFM 汇总无重复权重
latest_features AS (
    SELECT
        user_id,
        view_count,
        add_to_cart_count
    FROM (
        SELECT
            user_id,
            view_count,
            add_to_cart_count,
            ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY cutoff_unix_ts DESC) AS rn
        FROM dws_user_window_features_wf
        WHERE dt = '${hivevar:cutoff_dt}'
    ) t
    WHERE rn = 1
),
merged_rfm AS (
    SELECT
        lf.user_id,
        pr.cutoff_ts,
        (rh.last_purchase_all_ts IS NOT NULL)                                         AS ever_purchase,
        COALESCE(rr.rfm_frequency, 0)                                                 AS rfm_frequency,
        (pr.cutoff_unix_ts - rh.last_purchase_all_ts) / 86400.0                       AS days_since_last_purchase_all,
        (pr.cutoff_unix_ts - rr.last_purchase_30d_ts) / 86400.0                       AS days_since_last_purchase_30d,
        rr.price_bucket_preference,
        lf.view_count,
        lf.add_to_cart_count
    FROM latest_features lf
    CROSS JOIN params pr
    LEFT JOIN rfm_history rh
        ON lf.user_id = rh.user_id
    LEFT JOIN rfm_recent_30d rr
        ON lf.user_id = rr.user_id
),
-- 近期有购买用户：先按 99 分位截断极值思想，用 (frequency DESC, recency ASC) 做稳健三档切分
purchased_tiers AS (
    SELECT
        user_id,
        NTILE(3) OVER (
            ORDER BY ln(1.0 + rfm_frequency) DESC, days_since_last_purchase_30d ASC
        ) AS rfm_tier
    FROM merged_rfm
    WHERE rfm_frequency > 0
)
INSERT OVERWRITE TABLE ads_rfm_user_segment PARTITION (dt = '${hivevar:cutoff_dt}')
SELECT
    m.user_id,
    m.cutoff_ts,
    m.ever_purchase,
    m.rfm_frequency,
    m.days_since_last_purchase_all,
    m.days_since_last_purchase_30d,
    m.price_bucket_preference,
    m.view_count,
    m.add_to_cart_count,
    CASE
        WHEN m.rfm_frequency > 0 AND pt.rfm_tier = 1 THEN '高频复购'
        WHEN m.rfm_frequency > 0 AND pt.rfm_tier = 2 THEN '稳健回购'
        WHEN m.rfm_frequency > 0 AND pt.rfm_tier = 3 THEN '待唤醒'
        -- 历史曾购买但近 30 天未购买且产生新加购 -> 归入高意向回流目标
        WHEN m.add_to_cart_count > 0                  THEN '高意向加购待转化'
        WHEN m.ever_purchase                          THEN '沉睡客户'
        WHEN m.view_count > 0                         THEN '浅层浏览访客'
        ELSE '其他行为待转化'
    END AS user_segment
FROM merged_rfm m
LEFT JOIN purchased_tiers pt
    ON m.user_id = pt.user_id;

-- -----------------------------------------------------------------------------
-- 2. 合并预测概率 + 二维触达策略矩阵 + sha2/mask 脱敏导出
--    注意：最终 SELECT 严禁输出明文 user_id
-- -----------------------------------------------------------------------------
WITH scored AS (
    SELECT
        r.user_id,
        r.user_segment,
        s.purchase_probability_7d,
        ROW_NUMBER() OVER (ORDER BY s.purchase_probability_7d DESC, r.user_id ASC) AS rn,
        COUNT(1) OVER () AS total_users
    FROM ads_rfm_user_segment r
    INNER JOIN ads_user_score_snapshot s
        ON r.user_id = s.user_id
       AND s.dt = '${hivevar:cutoff_dt}'
    WHERE r.dt = '${hivevar:cutoff_dt}'
),
banded AS (
    SELECT
        user_id,
        user_segment,
        purchase_probability_7d,
        CASE
            WHEN rn <= CAST(FLOOR(total_users * 0.1) AS BIGINT) THEN '前 10%'
            WHEN rn <= CAST(FLOOR(total_users * 0.5) AS BIGINT) THEN '其后 40%'
            ELSE '剩余 50%'
        END AS propensity_band
    FROM scored
)
INSERT OVERWRITE TABLE ads_targeting_contact_list_masked PARTITION (dt = '${hivevar:cutoff_dt}')
SELECT
    UPPER(SUBSTR(sha2(CONCAT(user_id, '${hivevar:pii_salt}'), 256), 1, 16)) AS customer_id,
    mask(user_id, 'X', 'x', 'n')                                            AS masked_id_hint,
    user_segment,
    ROUND(purchase_probability_7d, 6)                                       AS purchase_probability_7d,
    propensity_band,
    CASE
        WHEN user_segment IN ('高频复购', '稳健回购', '待唤醒', '高意向加购待转化') AND propensity_band = '前 10%' THEN '优先触达'
        WHEN user_segment IN ('高频复购', '稳健回购', '待唤醒', '高意向加购待转化') AND propensity_band = '其后 40%' THEN '持续观察'
        WHEN user_segment = '沉睡客户' AND propensity_band = '前 10%' THEN '持续观察'
        WHEN user_segment = '浅层浏览访客' AND propensity_band IN ('前 10%', '其后 40%') THEN '持续观察'
        WHEN user_segment = '其他行为待转化' AND propensity_band = '前 10%' THEN '持续观察'
        ELSE '低频培育'
    END AS recommendation_priority,
    CASE
        WHEN user_segment = '高频复购' AND propensity_band = '前 10%' THEN '补货提醒或会员权益'
        WHEN user_segment = '高频复购' AND propensity_band = '其后 40%' THEN '推送同类商品补货信息'
        WHEN user_segment = '稳健回购' AND propensity_band = '前 10%' THEN '推荐常购类目与复购权益'
        WHEN user_segment = '稳健回购' AND propensity_band = '其后 40%' THEN '展示与历史订单相关的搭配'
        WHEN user_segment = '待唤醒' AND propensity_band = '前 10%' THEN '小范围回流权益试验'
        WHEN user_segment = '待唤醒' AND propensity_band = '其后 40%' THEN '展示常购类目新品'
        WHEN user_segment = '沉睡客户' AND propensity_band = '前 10%' THEN '观察回访后再试点唤醒'
        WHEN user_segment = '沉睡客户' AND propensity_band = '其后 40%' THEN '保留自然回流入口'
        WHEN user_segment = '沉睡客户' AND propensity_band = '剩余 50%' THEN '暂停唤醒活动露出'
        WHEN user_segment = '高意向加购待转化' AND propensity_band = '前 10%' THEN '购物车提醒并补充商品信息'
        WHEN user_segment = '高意向加购待转化' AND propensity_band = '其后 40%' THEN '回访时展示购物车入口'
        WHEN user_segment = '浅层浏览访客' AND propensity_band = '前 10%' THEN '推荐浏览过的类目或商品'
        WHEN user_segment = '浅层浏览访客' AND propensity_band = '其后 40%' THEN '回访时补充类目推荐'
        WHEN user_segment = '其他行为待转化' AND propensity_band = '前 10%' THEN '按近期交互补充推荐'
        ELSE '自然推荐与内容培育'
    END AS recommended_action,
    CASE
        WHEN user_segment IN ('高频复购', '稳健回购') AND propensity_band = '前 10%' THEN '7 天内最多 1 次主动提醒'
        WHEN user_segment = '高频复购' AND propensity_band = '其后 40%' THEN '7 天内最多 1 次站内提醒'
        WHEN user_segment = '高意向加购待转化' AND propensity_band = '前 10%' THEN '7 天内最多 1 次，购买后停止'
        WHEN user_segment = '待唤醒' AND propensity_band = '前 10%' THEN '14 天内最多 1 次主动触达'
        WHEN user_segment = '待唤醒' AND propensity_band = '其后 40%' THEN '14 天内最多 1 次站内提醒'
        WHEN user_segment = '沉睡客户' THEN '当前不主动触达'
        ELSE '每周至多 1 次站内展示'
    END AS frequency_cap_note,
    date_add('${hivevar:cutoff_dt}', 7) AS prediction_end_dt
FROM banded
ORDER BY purchase_probability_7d DESC, customer_id ASC;
