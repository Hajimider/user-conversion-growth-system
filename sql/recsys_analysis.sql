DROP VIEW IF EXISTS funnel_summary;
DROP VIEW IF EXISTS daily_behavior;
DROP VIEW IF EXISTS activity_purchase;

CREATE TEMP VIEW funnel_summary AS
WITH first_view AS (
    SELECT user_id, MIN(timestamp) AS viewed_at FROM events WHERE event_type = 'view' GROUP BY user_id
), first_search AS (
    SELECT v.user_id, MIN(e.timestamp) AS searched_at FROM first_view v
    JOIN events e ON e.user_id = v.user_id AND e.event_type = 'search' AND e.timestamp >= v.viewed_at
    GROUP BY v.user_id
), first_cart AS (
    SELECT s.user_id, MIN(e.timestamp) AS carted_at FROM first_search s
    JOIN events e ON e.user_id = s.user_id AND e.event_type = 'add_to_cart' AND e.timestamp >= s.searched_at
    GROUP BY s.user_id
), first_purchase AS (
    SELECT c.user_id, MIN(e.timestamp) AS purchased_at FROM first_cart c
    JOIN events e ON e.user_id = c.user_id AND e.event_type = 'purchase' AND e.timestamp >= c.carted_at
    GROUP BY c.user_id
), stage_counts AS (
    SELECT 1 AS step, 'view' AS event_type, COUNT(*) AS users FROM first_view
    UNION ALL SELECT 2, 'search', COUNT(*) FROM first_search
    UNION ALL SELECT 3, 'add_to_cart', COUNT(*) FROM first_cart
    UNION ALL SELECT 4, 'purchase', COUNT(*) FROM first_purchase
)
SELECT step, event_type, users, users AS event_count FROM stage_counts;

CREATE TEMP VIEW daily_behavior AS
WITH daily AS (
    SELECT date(timestamp) AS event_date, event_type, COUNT(*) AS event_count,
           COUNT(DISTINCT user_id) AS active_users
    FROM events GROUP BY date(timestamp), event_type
)
SELECT event_date,
       SUM(CASE WHEN event_type = 'view' THEN event_count ELSE 0 END) AS views,
       SUM(CASE WHEN event_type = 'search' THEN event_count ELSE 0 END) AS searches,
       SUM(CASE WHEN event_type = 'add_to_cart' THEN event_count ELSE 0 END) AS carts,
       SUM(CASE WHEN event_type = 'purchase' THEN event_count ELSE 0 END) AS purchases,
       MAX(active_users) AS active_users
FROM daily GROUP BY event_date;

CREATE TEMP VIEW activity_purchase AS
WITH user_activity AS (
    SELECT user_id, COUNT(*) AS event_count,
           MAX(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchased
    FROM events GROUP BY user_id
), ranked AS (
    SELECT *, NTILE(3) OVER (ORDER BY event_count, user_id) AS activity_level
    FROM user_activity
)
SELECT CASE activity_level WHEN 1 THEN 'low' WHEN 2 THEN 'medium' ELSE 'high' END AS activity_group,
       COUNT(*) AS users, SUM(purchased) AS buyers, AVG(purchased * 1.0) AS purchase_rate
FROM ranked GROUP BY activity_level;
