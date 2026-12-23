CREATE INDEX IF NOT EXISTS idx_events_type_user_time ON events(event_type, user_id, timestamp);

CREATE TEMP VIEW funnel_summary AS
WITH first_view AS (
    SELECT user_id, MIN(timestamp) AS viewed_at FROM events WHERE event_type = 'view' GROUP BY user_id
), first_cart AS (
    SELECT v.user_id, MIN(e.timestamp) AS carted_at FROM first_view v
    JOIN events e ON e.user_id = v.user_id AND e.event_type = 'add_to_cart' AND e.timestamp >= v.viewed_at
    GROUP BY v.user_id
), first_purchase AS (
    SELECT c.user_id, MIN(e.timestamp) AS purchased_at FROM first_cart c
    JOIN events e ON e.user_id = c.user_id AND e.event_type = 'purchase' AND e.timestamp >= c.carted_at
    GROUP BY c.user_id
)
SELECT 1 AS stage_order, 'view' AS event_type, COUNT(*) AS reached_users FROM first_view
UNION ALL SELECT 2, 'add_to_cart', COUNT(*) FROM first_cart
UNION ALL SELECT 3, 'purchase', COUNT(*) FROM first_purchase;

CREATE TEMP VIEW behavior_uv AS
WITH event_types(event_type) AS (
    VALUES ('view'), ('search'), ('add_to_cart'), ('remove_from_cart'), ('purchase')
)
SELECT t.event_type, COUNT(DISTINCT e.user_id) AS unique_users
FROM event_types t LEFT JOIN events e ON t.event_type = e.event_type GROUP BY t.event_type;

CREATE TEMP VIEW daily_behavior AS
SELECT date(timestamp) AS event_date,
       SUM(event_type = 'view') AS views,
       SUM(event_type = 'search') AS searches,
       SUM(event_type = 'add_to_cart') AS carts,
       SUM(event_type = 'remove_from_cart') AS removes,
       SUM(event_type = 'purchase') AS purchases,
       COUNT(DISTINCT user_id) AS active_users
FROM events GROUP BY date(timestamp);

CREATE TEMP VIEW activity_purchase AS
WITH user_activity AS (
    SELECT user_id, SUM(event_type <> 'purchase') AS interactions,
           MAX(event_type = 'purchase') AS purchased
    FROM events GROUP BY user_id
), grouped AS (
    SELECT purchased, CASE WHEN interactions = 0 THEN 0
                           WHEN interactions = 1 THEN 1
                           WHEN interactions BETWEEN 2 AND 5 THEN 2
                           ELSE 3 END AS activity_order
    FROM user_activity
)
SELECT activity_order, CASE activity_order WHEN 0 THEN 'none' WHEN 1 THEN 'low'
                      WHEN 2 THEN 'medium' ELSE 'high' END AS activity_group,
       COUNT(*) AS users, SUM(purchased) AS buyers, AVG(purchased * 1.0) AS purchase_rate
FROM grouped GROUP BY activity_order;
