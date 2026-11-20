-- Executed directly by src/sql_analysis.py through sqlite3.Connection.executescript.
-- Input table: raw_offer_events, created from the normalized sample by the runner.

CREATE TEMP VIEW duplicate_summary AS
SELECT COALESCE(SUM(group_count - 1), 0) AS duplicate_rows
FROM (
    SELECT user_id, timestamp, item_id, label, COUNT(*) AS group_count
    FROM raw_offer_events
    GROUP BY user_id, timestamp, item_id, label
    HAVING COUNT(*) > 1
);

CREATE TEMP TABLE training_sample AS
SELECT user_id, item_id, timestamp, label,
       var_1, var_2, var_3, var_4, var_5, var_6, var_7, var_8, var_9, var_10,
       var_11, var_12, var_13, var_14, var_15, var_16, var_17, var_18, var_19, var_20,
       var_21, var_22, var_23, var_24, var_25, var_26, var_27, var_28, var_29, var_30,
       var_31, var_32, var_33, var_34, var_35, var_36, var_37, var_38, var_39, var_40,
       var_41, var_42, var_43, var_44, var_45, var_46, var_47, var_48, var_49, var_50
FROM (
    SELECT *, ROW_NUMBER() OVER (
        PARTITION BY user_id, timestamp, item_id, label ORDER BY rowid
    ) AS dedup_rank
    FROM raw_offer_events
)
WHERE dedup_rank = 1;

CREATE TEMP VIEW training_sample_summary AS
SELECT COUNT(*) AS rows,
       SUM(label) AS positive_rows,
       COUNT(*) - SUM(label) AS negative_rows,
       AVG(label) AS positive_rate,
       COUNT(DISTINCT user_id) AS customers,
       COUNT(DISTINCT item_id) AS offers,
       MIN(timestamp) AS start,
       MAX(timestamp) AS end
FROM training_sample;

CREATE TEMP VIEW funnel_summary AS
SELECT COUNT(*) AS exposure_rows, SUM(label) AS click_rows, AVG(label) AS click_rate
FROM training_sample;

CREATE TEMP VIEW daily_trend AS
SELECT substr(timestamp, 1, 10) AS event_date,
       COUNT(*) AS exposure_rows, SUM(label) AS click_rows, AVG(label) AS click_rate
FROM training_sample
GROUP BY substr(timestamp, 1, 10);

CREATE TEMP VIEW weekly_trend AS
SELECT date(timestamp, '-' || ((CAST(strftime('%w', timestamp) AS INTEGER) + 6) % 7) || ' days') AS week_start,
       COUNT(*) AS exposure_rows, SUM(label) AS click_rows, AVG(label) AS click_rate
FROM training_sample
GROUP BY week_start;

CREATE TEMP VIEW customer_rollup AS
SELECT user_id, COUNT(*) AS exposure_rows,
       SUM(label) AS click_rows,
       MAX(label) AS clicked_customer,
       AVG(label) AS exposure_click_rate
FROM training_sample
GROUP BY user_id;

CREATE TEMP TABLE customer_activity (
    user_id TEXT,
    exposure_rows INTEGER,
    click_rows INTEGER,
    clicked_customer INTEGER,
    exposure_click_rate REAL,
    activity_group TEXT
);

CREATE TEMP VIEW user_activity_summary AS
SELECT activity_group,
       COUNT(*) AS customer_count,
       SUM(click_rows) AS click_rows,
       SUM(clicked_customer) AS clicking_customers,
       AVG(clicked_customer) AS customer_click_rate,
       AVG(exposure_click_rate) AS exposure_click_rate
FROM customer_activity
GROUP BY activity_group;

CREATE TEMP VIEW customer_baseline AS
SELECT AVG(clicked_customer) AS customer_click_rate,
       COUNT(*) AS exposed_customers
FROM customer_rollup;
