-- =============================================================================
-- 01_funnel_and_weekly_trend.hql
-- 从 sql/recsys_analysis.sql 与 src/growth.py 迁移的标准 Hive SQL 分析脚本
-- 覆盖内容：
--   1. 顺序转化漏斗（view -> add_to_cart -> purchase）
--   2. 5 类行为独立 UV
--   3. 日度行为汇总与 DAU（写入 ads_funnel_daily_stats）
--   4. 活跃层级（剔除 purchase 自计数）vs 购买率
--   5. 19 个完整自然周趋势（剔除不足 7 日历日的首尾周）
--   6. Top-10 相邻跨事件流转（排除同秒并发与 >24h 长间隔）
-- 运行参数示例：
--   hive -hivevar start_dt=2022-06-23 -hivevar end_dt=2022-11-09 \
--        -hivevar run_dt=2022-11-09 -f 01_funnel_and_weekly_trend.hql
-- =============================================================================

USE recsys_growth;

SET hive.exec.dynamic.partition = true;
SET hive.exec.dynamic.partition.mode = nonstrict;
SET hive.exec.parallel = true;
SET hive.vectorized.execution.enabled = true;

-- -----------------------------------------------------------------------------
-- 1. 顺序转化漏斗：严格要求 view <= add_to_cart <= purchase
--    提示：通过 dt 分区裁剪避免全表扫描；先聚合首步时间再关联可显著降低 Shuffle 数据量
-- -----------------------------------------------------------------------------
WITH scoped_events AS (
    SELECT
        user_id,
        event_type,
        event_unix_ts
    FROM dwd_user_events_di
    WHERE dt BETWEEN '${hivevar:start_dt}' AND '${hivevar:end_dt}'
      AND event_type IN ('view', 'add_to_cart', 'purchase')
),
first_view AS (
    SELECT
        user_id,
        MIN(event_unix_ts) AS viewed_at
    FROM scoped_events
    WHERE event_type = 'view'
    GROUP BY user_id
),
first_cart AS (
    SELECT
        v.user_id,
        MIN(e.event_unix_ts) AS carted_at
    FROM first_view v
    INNER JOIN scoped_events e
        ON e.user_id = v.user_id
    WHERE e.event_type = 'add_to_cart'
      AND e.event_unix_ts >= v.viewed_at
    GROUP BY v.user_id
),
first_purchase AS (
    SELECT
        c.user_id,
        MIN(e.event_unix_ts) AS purchased_at
    FROM first_cart c
    INNER JOIN scoped_events e
        ON e.user_id = c.user_id
    WHERE e.event_type = 'purchase'
      AND e.event_unix_ts >= c.carted_at
    GROUP BY c.user_id
),
funnel_raw AS (
    SELECT 1 AS stage_order, 'view' AS event_type, COUNT(1) AS reached_users FROM first_view
    UNION ALL
    SELECT 2 AS stage_order, 'add_to_cart' AS event_type, COUNT(1) AS reached_users FROM first_cart
    UNION ALL
    SELECT 3 AS stage_order, 'purchase' AS event_type, COUNT(1) AS reached_users FROM first_purchase
)
SELECT
    stage_order,
    event_type,
    reached_users,
    ROUND(
        reached_users * 1.0 / NULLIF(LAG(reached_users, 1) OVER (ORDER BY stage_order), 0),
        4
    ) AS step_cvr,
    ROUND(
        reached_users * 1.0 / NULLIF(FIRST_VALUE(reached_users) OVER (ORDER BY stage_order), 0),
        4
    ) AS overall_cvr
FROM funnel_raw
ORDER BY stage_order;

-- -----------------------------------------------------------------------------
-- 2. 5 类行为独立 UV（使用 Hive 兼容的 UNION ALL 枚举维表，替代 PostgreSQL VALUES）
-- -----------------------------------------------------------------------------
WITH event_dim AS (
    SELECT 'view' AS event_type
    UNION ALL SELECT 'search'
    UNION ALL SELECT 'add_to_cart'
    UNION ALL SELECT 'remove_from_cart'
    UNION ALL SELECT 'purchase'
),
uv_agg AS (
    SELECT
        event_type,
        COUNT(DISTINCT user_id) AS unique_users
    FROM dwd_user_events_di
    WHERE dt BETWEEN '${hivevar:start_dt}' AND '${hivevar:end_dt}'
    GROUP BY event_type
)
SELECT
    d.event_type,
    COALESCE(u.unique_users, 0) AS unique_users
FROM event_dim d
LEFT JOIN uv_agg u
    ON d.event_type = u.event_type
ORDER BY d.event_type;

-- -----------------------------------------------------------------------------
-- 3. 日度行为汇总与 DAU（写入 ADS 分区表，overwrite 保证重跑幂等）
-- -----------------------------------------------------------------------------
INSERT OVERWRITE TABLE ads_funnel_daily_stats PARTITION (dt = '${hivevar:run_dt}')
SELECT
    from_unixtime(event_unix_ts, 'yyyy-MM-dd')                  AS event_date,
    SUM(IF(event_type = 'view', 1, 0))                          AS views,
    SUM(IF(event_type = 'search', 1, 0))                        AS searches,
    SUM(IF(event_type = 'add_to_cart', 1, 0))                   AS carts,
    SUM(IF(event_type = 'remove_from_cart', 1, 0))              AS removes,
    SUM(IF(event_type = 'purchase', 1, 0))                      AS purchases,
    COUNT(DISTINCT user_id)                                     AS active_users
FROM dwd_user_events_di
WHERE dt BETWEEN '${hivevar:start_dt}' AND '${hivevar:end_dt}'
GROUP BY from_unixtime(event_unix_ts, 'yyyy-MM-dd')
ORDER BY event_date;

-- -----------------------------------------------------------------------------
-- 4. 活跃层级 vs 购买率（剔除 purchase 自计数，避免因果倒置）
-- -----------------------------------------------------------------------------
WITH user_activity AS (
    SELECT
        user_id,
        SUM(IF(event_type <> 'purchase', 1, 0)) AS interactions,
        MAX(IF(event_type = 'purchase', 1, 0))  AS purchased
    FROM dwd_user_events_di
    WHERE dt BETWEEN '${hivevar:start_dt}' AND '${hivevar:end_dt}'
    GROUP BY user_id
),
grouped AS (
    SELECT
        purchased,
        CASE
            WHEN interactions = 0 THEN 0
            WHEN interactions = 1 THEN 1
            WHEN interactions BETWEEN 2 AND 5 THEN 2
            ELSE 3
        END AS activity_order
    FROM user_activity
)
SELECT
    activity_order,
    CASE activity_order
        WHEN 0 THEN 'none'
        WHEN 1 THEN 'low'
        WHEN 2 THEN 'medium'
        ELSE 'high'
    END AS activity_group,
    COUNT(1)                 AS users,
    SUM(purchased)           AS buyers,
    ROUND(AVG(purchased * 1.0), 6) AS purchase_rate
FROM grouped
GROUP BY activity_order
ORDER BY activity_order;

-- -----------------------------------------------------------------------------
-- 5. 完整自然周行为趋势（只保留覆盖 7 个完整日历日的周，排除首尾半截周）
--    实测范围 2022-06-23 ~ 2022-11-09 剔除 2022-06-20 与 2022-11-07，共 19 完整周
-- -----------------------------------------------------------------------------
WITH weekly_base AS (
    SELECT
        date_format(date_trunc('WEEK', to_date(from_unixtime(event_unix_ts))), 'yyyy-MM-dd') AS week_start,
        dt,
        event_type,
        user_id
    FROM dwd_user_events_di
    WHERE dt BETWEEN '${hivevar:start_dt}' AND '${hivevar:end_dt}'
),
complete_weeks AS (
    SELECT
        week_start
    FROM weekly_base
    GROUP BY week_start
    HAVING COUNT(DISTINCT dt) = 7
)
SELECT
    b.week_start,
    b.event_type,
    COUNT(DISTINCT b.user_id) AS unique_customers
FROM weekly_base b
INNER JOIN complete_weeks cw
    ON b.week_start = cw.week_start
GROUP BY b.week_start, b.event_type
ORDER BY b.week_start, b.event_type;

-- -----------------------------------------------------------------------------
-- 6. 排除同秒并发与超 24 小时跨天间隔的 Top-10 相邻行为流转
--    口径对齐 src/growth.py：0 < delta_seconds <= 86400 且 event_type <> next_event
--    注意：对超高频用户可先按 (user_id, dt) 粗排过滤极异常爬虫，防止单 Reduce OOM
-- -----------------------------------------------------------------------------
WITH ordered_pairs AS (
    SELECT
        user_id,
        event_type,
        event_unix_ts,
        LEAD(event_type, 1) OVER (
            PARTITION BY user_id
            ORDER BY event_unix_ts ASC, event_type ASC
        ) AS next_event,
        LEAD(event_unix_ts, 1) OVER (
            PARTITION BY user_id
            ORDER BY event_unix_ts ASC, event_type ASC
        ) AS next_unix_ts
    FROM dwd_user_events_di
    WHERE dt BETWEEN '${hivevar:start_dt}' AND '${hivevar:end_dt}'
),
valid_transitions AS (
    SELECT
        CONCAT(event_type, ' -> ', next_event) AS transition_path
    FROM ordered_pairs
    WHERE next_event IS NOT NULL
      AND (next_unix_ts - event_unix_ts) > 0
      AND (next_unix_ts - event_unix_ts) <= 86400
      AND event_type <> next_event
),
counted AS (
    SELECT
        transition_path,
        COUNT(1) AS occurrences
    FROM valid_transitions
    GROUP BY transition_path
),
ranked AS (
    SELECT
        ROW_NUMBER() OVER (ORDER BY occurrences DESC, transition_path ASC) AS rank_num,
        transition_path,
        occurrences
    FROM counted
)
INSERT OVERWRITE TABLE ads_behavior_transition_top10 PARTITION (dt = '${hivevar:run_dt}')
SELECT
    rank_num,
    transition_path,
    occurrences,
    '${hivevar:start_dt}' AS window_start_dt,
    '${hivevar:end_dt}'   AS window_end_dt
FROM ranked
WHERE rank_num <= 10
ORDER BY rank_num;
