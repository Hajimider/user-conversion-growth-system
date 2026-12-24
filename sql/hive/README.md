# Hive SQL 迁移包说明（`sql/hive/`）

本目录将项目内用于关系型分析的 [`sql/recsys_analysis.sql`](../recsys_analysis.sql)（PostgreSQL）及 `src/features/windows.py`、`src/growth.py` 中的关键宽表/分群/脱敏逻辑，迁移为生产级 **Hive SQL（Hive 3.x / Spark SQL 兼容）**。

## 文件清单

| 脚本 | 层级与职责 | 对应 Python / PostgreSQL 模块 |
| --- | --- | --- |
| [`00_ddl_ods_dwd_ads.hql`](00_ddl_ods_dwd_ads.hql) | ODS/DIM/DWD/DWS/ADS 全分层建表 DDL（`ORC` + `SNAPPY` + `dt` 分区 + 64 桶） | `src/data/pipeline.py`、`docs/data_dictionary.md` |
| [`01_funnel_and_weekly_trend.hql`](01_funnel_and_weekly_trend.hql) | 顺序漏斗、5 类行为 UV、DAU、剔除购买自计数的活跃层级、19 完整自然周趋势、排除同秒与 >24h 的 Top-10 流转 | `sql/recsys_analysis.sql`、`src/growth.py` |
| [`02_sliding_window_features.hql`](02_sliding_window_features.hql) | 30 天滑窗 20 维特征（`conversion_features_v3`）、未来 7 天标签与 2 个过渡周防泄漏隔离 | `src/features/windows.py` |
| [`03_rfm_and_targeting_export.hql`](03_rfm_and_targeting_export.hql) | 去重稳健 RFM 7 类分群、二维触达矩阵、`sha2`/`mask` 脱敏导出（无明文 `user_id`） | `src/growth.py` |

## PostgreSQL vs Hive SQL 语法迁移对照

| 能力 | PostgreSQL 写法 | Hive SQL 生产写法 |
| --- | --- | --- |
| 日期截取与格式化 | `timestamp::DATE` | `from_unixtime(event_unix_ts, 'yyyy-MM-dd')`、分区字段 `dt` |
| 自然周截断 | Pandas `to_period('W')` / PostgreSQL `date_trunc('week', ...)` | `date_trunc('WEEK', to_date(from_unixtime(event_unix_ts)))` + `HAVING COUNT(DISTINCT dt) = 7` |
| 条件计数 | `COUNT(*) FILTER (WHERE event_type = 'view')` | `SUM(IF(event_type = 'view', 1, 0))`（强类型显式转换） |
| 枚举维表构造 | `VALUES ('view'), ('search'), ...` | `SELECT 'view' AS event_type UNION ALL SELECT 'search' ...` |
| 相邻事件配对 | Pandas `groupby().shift(-1)` | `LEAD(event_type, 1) OVER (PARTITION BY user_id ORDER BY event_unix_ts, event_type)` |
| 排序与分位带 | `argsort` / 切片前 10% | `ROW_NUMBER() OVER (ORDER BY ...)`、`NTILE(3)` |
| 临时中间结果 | `CREATE OR REPLACE TEMP VIEW ...` | `WITH cte AS (...)` + `INSERT OVERWRITE TABLE ... PARTITION (dt=...)` |
| 主键与脱敏 | `CREATE INDEX` + Python `blake2s` | `PARTITIONED BY (dt STRING) CLUSTERED BY (user_id) INTO 64 BUCKETS` + `sha2()` / `mask()` |
| 写入与存储格式 | `COPY FROM STDIN` 导入临时表（行存） | `STORED AS ORC`（`orc.compress=SNAPPY` 列存压缩） |

## 百万级/亿级行为日志数仓调优要点

1. **分区裁剪与增量重跑**：所有查询均显式限定 `dt BETWEEN ... AND ...`（如 30 天滑窗仅扫描前 31 天分区），配合 `INSERT OVERWRITE TABLE ... PARTITION (dt=...)` 实现幂等重跑。
2. **ORC 列存 + SNAPPY 压缩**：行为日志与宽表统一采用 ORC，列裁剪与谓词下推（PPD）可大幅降低宽表扫描 I/O。
3. **小表 Broadcast MapJoin**：`dim_product_properties`（约 3.3 万 SKU）远小于行为日志，在 `02_sliding_window_features.hql` 与 `03_rfm_and_targeting_export.hql` 中启用 `hive.auto.convert.join=true` 与 `/*+ MAPJOIN(p) */`，消除维表 Shuffle。
4. **热点高频用户防倾斜（两阶段加盐）**：对可加计数与求和（`SUM`/`COUNT`）采用 `CONCAT` / `FLOOR(RAND() * 16)` 随机盐预聚合再二次汇总，避免单超级买家或爬虫拖慢 Reduce 尾节点；精确 `COUNT(DISTINCT)` 遇到极端长尾时可按需开启 `hive.groupby.skewindata=true`。
5. **缺失值语义保护**：`mean_price_bucket_30d` 与 `max_price_bucket_30d` 严禁用 `COALESCE(..., 0)` 填补，保持 `NULL` 与真实价格桶 `0` 严格区分。
6. **过渡周防标签泄漏隔离**：`2022-09-17`（41,683 快照）与 `2022-10-08`（39,498 快照）在 `split_tag` 中显式标记为 `embargo_train_valid` / `embargo_valid_test`，下游训练/验证/测试必须过滤这两个过渡周。

## 运行示例

```bash
# 1. 初始化分层表结构
hive -f sql/hive/00_ddl_ods_dwd_ads.hql

# 2. 跑漏斗、完整周趋势与 Top-10 行为流转
hive -hivevar start_dt=2022-06-23 -hivevar end_dt=2022-11-09 -hivevar run_dt=2022-11-09 \
     -f sql/hive/01_funnel_and_weekly_trend.hql

# 3. 跑单个观测截点的 30 天滑窗特征宽表
hive -hivevar cutoff_dt=2022-10-29 -hivevar cutoff_ts='2022-10-29 00:26:20' -hivevar dim_dt=2022-11-09 \
     -f sql/hive/02_sliding_window_features.hql

# 4. 跑 RFM 分群与脱敏触达名单导出（盐值从 KMS/密钥管理服务注入）
hive -hivevar cutoff_dt=2022-11-09 -hivevar cutoff_ts='2022-11-09 23:58:10' -hivevar pii_salt="${PII_SALT}" \
     -f sql/hive/03_rfm_and_targeting_export.hql
```

## 端到端实跑验证

全部 4 份 `.hql`（`00` 分桶分区 DDL、`01` 漏斗/19 完整周/去并发 Top-10 流转、`02` 加盐 30 天滑窗与双过渡周防泄漏、`03` RFM 与 `sha2`/`mask` 脱敏导出）已在本地 Docker `hive-metastore`（`apache/hive:4.0.0`）+ `spark-thrift`（`apache/spark:3.5.6`）共享 `hive-warehouse` 卷环境下通过 **Beeline 端到端实跑验证（4/4 PASS）**，并验证脱敏 `customer_id` 与触达优先级正确落盘。

> 说明：上述验证边界为离线批处理与本地 Docker 集群实跑；GitHub Actions CI 未部署 Hadoop/Hive 集群，仍通过静态规范与残留语法自动化测试（`tests/test_hive_and_ops.py`）保障脚本质量，仓库核心离线评估指标均由 Python/PostgreSQL 管线复现并落盘在 `reports/latest/`。
