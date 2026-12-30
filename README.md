# 用户转化预测与智能运营决策系统

> **个人专题研究｜公开电商用户行为日志｜离线转化排序、触达策略仿真与实验规划原型（静态排序≠因果增量，样本量为设计规划非实跑实验）**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%7C%20psycopg2-336791?logo=postgresql&logoColor=white)](sql/recsys_analysis.sql)
[![Hive SQL](https://img.shields.io/badge/Hive%20SQL-4%2F4%20PASS-D97706?logo=apachehive&logoColor=white)](sql/hive/README.md)
[![Linux](https://img.shields.io/badge/Linux-批处理调度-334155?logo=linux&logoColor=white)](scripts/run_batch_pipeline.sh)
[![Models](https://img.shields.io/badge/Models-Logistic%20%7C%20LightGBM-4F46E5)](requirements.txt)
[![Live Portal](https://img.shields.io/badge/Live%20Portal-GitHub%20Pages-222222?logo=githubpages&logoColor=white)](https://hajimider.github.io/user-conversion-growth-system/)
[![Pytest](https://img.shields.io/badge/Pytest-48%20tests-2EA043?logo=pytest&logoColor=white)](tests/test_outreach_sensitivity.py)

## 一、业务痛点与 KPI 口径

电商增长与 CRM 运营在触达预算、频控额度和渠道成本均受限的条件下，需要回答三个实际问题：固定配额内优先触达哪批用户、重复打扰与盲目扩量在何处开始亏损、以及启动线上因果实验需要多大的流量池与止损机制。本仓库名称沿用历史命名，实际定位为基于 Synerise RecSys Challenge 2025 公开零售事件日志（原始 `175,637,473` 条按 `1/128` 哈希抽样得 `1,186,904` 条清洗事件 / `146,255` 名用户）的**公开事件日志专题研究与运营触达策略原型**，不包含雇主/校企背书、真实营销触达回传或已上线的自动决策引擎。口径上严格区分**北极星业务指标**（7 日增量净毛利、ITT 实际触达增量转化率，均缺失且须由线上随机对照实验验证）与**离线技术代理指标**（Holdout 静态购买率 `0.4260%`、PR-AUC `0.0824`、Top-10% Lift `6.69x`、Wilson 95% 置信区间，仅反映历史观察相关性）。

## 二、核心业务发现：策略对照、频控、样本缺口与亏损边界

以下分析全部基于时间隔离留出测试集（`120,659` 条客户-周快照、`55,291` 名独立用户、`514` 个正样本；快照级基线 `0.4260%`，用户级去重基线 `0.2821%`），详细推导与完整矩阵见 [`reports/outreach_strategy_report.md`](reports/outreach_strategy_report.md) 与 [`docs/business_review_memo.md`](docs/business_review_memo.md)。

### 2.1 固定 10% 容量四策略对照与扩容稀释

在 10% 容量上限（`12,065` 条快照）下，两种排序模型均明显优于业务规则启发式与随机基线：

| 策略 | 触达快照数 | 覆盖独立用户数 | 观察 7 日购买率 | 95% Wilson CI | Lift vs 基线 | 正样本捕获率 (Recall) |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Baseline A：随机触达（Random） | 12,065 | 11,179 | 0.5139% | [0.4011%, 0.6582%] | 1.21x | 12.06% |
| Strategy B：业务高意向规则（近 7 天加购/净加购/复购/活跃） | 12,065 | 6,228 | 2.4202% | [2.1608%, 2.7100%] | 5.68x | 56.81% |
| Strategy C1：逻辑回归选定模型（Selected Model） | 12,065 | 6,314 | 2.8512% | [2.5689%, 3.1635%] | 6.69x | 66.93% |
| Strategy C2：LightGBM 挑战者模型（Challenger） | 12,065 | 7,000 | 2.9507% | [2.6634%, 3.2679%] | 6.93x | 69.26% |

**扩容稀释效应（选定模型 Logistic）**：配额从 5% 放宽到 30% 时，转化密度显著下降，后段人群成为高成本渠道亏损主因：

| 容量上限 | 触达快照数 | 覆盖独立用户数 | 观察 7 日购买率 | Lift vs 基线 | 正样本捕获率 (Recall) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | 6,032 | 3,480 | 4.6253% | 10.86x | 54.28% |
| 10% | 12,065 | 6,314 | 2.8512% | 6.69x | 66.93% |
| 20% | 24,131 | 14,045 | 1.6949% | 3.98x | 79.57% |
| 30% | 36,197 | 23,237 | 1.2045% | 2.83x | 84.82% |

### 2.2 跨周重复快照核查与频控必选依据

10% 容量下，非随机策略存在 **`41.98%–48.38%`** 的跨周重复快照（业务规则 `48.38%` / 人均 `1.94` 次；Logistic `47.67%` / 人均 `1.91` 次，`12,065` 快照仅对应 `6,314` 名独立用户；LightGBM `41.98%` / 人均 `1.72` 次）。按用户去重（每用户保留最新切面）复核后，Logistic 在 10% 容量下用户级 Lift 仍稳在 **`7.12x`**（用户级购买率 `2.0076%`，用户-快照 Jaccard 重合度 `71.22%`，用户级目标包含率 `89.09%`）。这一结果说明排序本身稳健，但线上执行**必须强制启用用户级频控与冷却期**（如 7 天最多触达 1 次、购买即停），严禁直接以快照行数代表独立触达规模。

### 2.3 A/B 实验样本池可行性缺口

| 评估对象 | 独立用户数 | 占单组规划 (`385,191`) | 占双臂总规划 (`770,382`) | 可行性结论 |
| --- | ---: | ---: | ---: | --- |
| 规划实验规模（`ab_test_plan.json`，`design_only`） | 385,191 / 组 | 100.00% | 50.00% | 双侧 α=0.05、Power=80%、组级相对 MDE=10% |
| 当前 1/128 抽样 Holdout 独立用户池 | 55,291 | 14.35% | 7.18% | 缺口 `715,091` 人 |
| 最新单期可打分客户池（`2022-11-09`） | 44,964 | 11.67% | 5.84% | 缺口 `725,418` 人 |
| 全量未抽样推算单期活跃池（×128） | 5,755,392 | 1,494.17% | 747.08% | 满足全功率入组前提 |

当前 1/128 抽样池远不足以支撑 `770,382` 人规模的双臂实验（缺口超 71 万）。正式实跑必须切回全量未抽样生产流量，或结合多周滚动入组与 CUPED 方差缩减。

### 2.4 负收益失效边界（离线参数化情景，非因果实测）

在 `4` 策略 × `4` 容量 × `3` 渠道 × `3` 档单均毛利（`¥30` / `¥80` / `¥150`）× `3` 档假设相对因果提升（`+5%` / `+10%` / `+20%`）构成的 **`432` 个离线情景**中，共有 **`294 / 432`（`68.1%`）落入负收益亏损区间**（`sms_plus_coupon` 全网格 `0/144` 盈利，`sms_standard` 仅 `35/144` 盈利，`app_push_low_cost` `103/144` 盈利）。

在基准情景（选定模型 `logistic`、单均毛利 **`¥80`**、假设相对提升 **`+10%`**）下：

| 渠道（单次成本） | 5% 净收益 / 盈亏平衡提升 | 10% 净收益 / 盈亏平衡提升 | 20% 净收益 / 盈亏平衡提升 | 30% 净收益 / 盈亏平衡提升 | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| `app_push_low_cost` (`¥0.05`) | ¥1,930.40 / 1.4% | **¥2,148.75** / 2.2% | ¥2,065.45 / 3.7% | ¥1,678.15 / 5.2% | 全容量正向，10% 达净利峰值 |
| `sms_standard` (`¥0.25`) | ¥724.00 / 6.8% | **-¥264.25** / 11.0% | -¥2,760.75 / 18.4% | -¥5,561.25 / 25.9% | 10% 即转亏，不宜盲目扩量 |
| `sms_plus_coupon` (`¥1.50`) | -¥6,816.00 / 40.5% | -¥15,345.50 / 65.8% | -¥32,924.50 / 110.6% | -¥50,807.50 / 155.7% | 全容量亏损 |

## 三、运营交付物与评审文档索引

| 交付物 | 说明 | 关键内容 |
| --- | --- | --- |
| [`docs/business_review_memo.md`](docs/business_review_memo.md) | 业务评审备忘录（BRD + 预注册设计稿） | 业务 KPI 口径、四策略与亏损边界复核、CRM 字段契约、灰度放量与 SRM/退订/预算熔断回滚设计（**设计方案，未真实上线**） |
| [`reports/outreach_strategy_report.md`](reports/outreach_strategy_report.md) | 固定容量策略与成本敏感性分析报告 | 5%–30% 全量对照、用户级去重核查、样本池缺口与 `432` 情景汇总 |
| [`outputs/ops_campaign_target_list_sample.csv`](outputs/ops_campaign_target_list_sample.csv) | CRM 脱敏触达名单分层样例（80 户） | 含 `score_decile`、`intent_tier`、`recommended_channel`、`cooldown_rule_tag`；4 个闭环回传字段（`sent_flag`、`clicked_flag`、`converted_7d_flag`、`unsubscribed_flag`）全部留空待回写 |
| [`outputs/outreach_strategy_comparison.csv`](outputs/outreach_strategy_comparison.csv) | 策略与成本敏感性全量矩阵（432 行） | 供运营/财务测算不同渠道单价、毛利与提升假设下的盈亏平衡阈值 |
| [`docs/ab_test_plan.md`](docs/ab_test_plan.md) | A/B 实验样本量规划说明 | `385,191/组`（`770,382` 总量）双侧比例检验参数与局限（`status: design_only`） |

## 四、静态交互门户预览

对外展示层采用零后端 Apache ECharts 静态交互门户（[在线访问](https://hajimider.github.io/user-conversion-growth-system/)，源码 [`portal/index.html`](portal/index.html)，由 [`scripts/build_portal.py`](scripts/build_portal.py) 编译），直读离线汇总产物即可预览。

![离线转化预测与运营策略静态交互门户总览（Apache ECharts）：核心指标、顺序转化漏斗与 RFM 分层分布](docs/images/portal_overview.png)

<table width="100%">
  <tr>
    <td width="100%" valign="top">
      <img src="docs/images/portal_behavior.png" alt="行为趋势与留存：19 个完整自然周高意向 UV 趋势、活跃层级购买率与卡方检验、相邻行为流转 Top-10 及 D7 留存曲线" width="100%" style="height: auto;" />
      <p align="center"><b>行为趋势与留存</b>：19 个完整自然周高意向 UV 趋势、剔除购买自计数的活跃层级购买率（合并基线 <code>2.84%</code>）、排除同秒并发与跨天长间隔的相邻行为流转 Top-10 及 133 个完整队列 D7 留存曲线。</p>
    </td>
  </tr>
  <tr>
    <td width="100%" valign="top">
      <img src="docs/images/portal_modeling.png" alt="建模评估与统计解释：时间隔离切分、模型对比表、指标对比、十分位校准曲线、分窗稳定性、特征重要性 Top-12 与聚类稳健 Logit OR/VIF" width="100%" style="height: auto;" />
      <p align="center"><b>建模评估与统计解释</b>：时间隔离三段切分、逻辑回归与 LightGBM 离线评估表、十分位校准曲线、测试期 3 个 7 天窗口稳定性、特征重要性 Top-12 与聚类稳健 Logit OR / 95% CI / VIF 诊断。</p>
    </td>
  </tr>
  <tr>
    <td width="100%" valign="top">
      <img src="docs/images/portal_operations.png" alt="运营分层与 A/B 规划：触达优先级分布、RFM 交叉堆叠图与聚合汇总、A/B 样本量规划卡片及数据质量审计摘要" width="100%" style="height: auto;" />
      <p align="center"><b>运营分层与 A/B 规划</b>：44,964 位脱敏客户触达优先级分布、RFM 交叉堆叠与聚合汇总、待执行 A/B 样本量规划卡片（每组 <code>385,191</code> 人）及清洗前后质量审计摘要。</p>
    </td>
  </tr>
</table>

## 五、技术实现与离线验证（方法与工程底座）

### 5.1 核心实测摘要与防泄漏设计

| 维度 | 实测结果 | 口径与来源 |
| --- | --- | --- |
| 数据规模 | 1,186,904 条事件 / 146,255 位用户 | 原始 175,637,473 条按 `client_id` 哈希 `1/128` 抽样，去重 191,860 条（`2022-06-23` 至 `2022-11-09` UTC） |
| 历史滑窗快照 | 600,246 条 | 30 天观察窗、7 天预测窗、步长 7 天；`20` 维特征（`conversion_features_v3`，含 3 个匿名商品属性桶） |
| 时间隔离切分 | 训练 317,303 / 验证 81,103 / 测试 120,659 | 按 `cutoff` 升序切分，段间各隔开 7 天避免标签窗口重叠 |
| 主选模型表现 | PR-AUC `0.0824` / ROC-AUC `0.8612` / Lift@10% `6.69×` | 逻辑回归（按验证 PR-AUC `0.0770` 选定；Precision@10% `2.85%`、Recall@10% `66.93%`、Brier `0.0041`） |
| 顺序转化漏斗 | 144,244 → 14,457（10.02%）→ 3,464（2.40%） | PostgreSQL 顺序漏斗 `浏览 → 加购 → 购买` |
| 未来 7 天打分 | 44,964 位脱敏客户 | 截点 `2022-11-09`，预测至 `2022-11-16`；优先触达 3,806、持续观察 18,247、低频培育 22,911 |

```mermaid
flowchart LR
    A["RecSys 2025 抽样日志"] --> B["清洗去重 + 质量审计"]
    B --> C["PostgreSQL 漏斗/留存/流转"]
    B --> D["30 天观察窗 + 商品属性 (20 维)"]
    D --> E["时间隔离切分 (间隔 7 天)"]
    E --> F["Logit/VIF & 卡方检验 (仅训练集)"]
    E --> G["Logistic (log1p) vs LightGBM"]
    G --> H["固定容量对照与成本敏感性仿真"]
    H --> I["脱敏名单样例 & 静态门户"]
```

- **防泄漏约束**：`build_snapshot_dataset()` 仅聚合 `timestamp <= cutoff` 的历史记录，标签取 `(cutoff, cutoff + 7 天]` 内是否发生 `purchase`；`time_split()` 强制前一阶段 `label_end` 早于后一阶段 `cutoff`；LightGBM 早停仅使用训练集末段（拟合 `235,073` / 早停 `82,230`，停在第 `15` 轮），验证集与测试集完全不参与早停。
- **20 维特征分组**：30 天 5 类行为计数、活跃天数与去重商品数、距上次交互天数、近 7 天动态（6 维）、转化比率与净加购（3 维）、匿名商品属性（`mean_price_bucket_30d`、`max_price_bucket_30d`、`unique_categories_30d`，保留原生缺失）。

### 5.2 SQL 口径、聚类稳健 Logit 与 VIF 诊断

- **行为与留存统计**：DAU 日均 `2,084.1`（140 天，`1,350–3,256`）；周度趋势剔除首末半截周，保留 `19` 个完整自然周（`2022-06-27` 至 `2022-10-31`）；剔除 `purchase` 自计数后，低/中/高活跃购买率为 `0.12%` → `0.46%` → `10.62%`（合并基线 `2.84%`，另 `1,749` 名无前置交互直接购买者单独剥离）；133 个完整队列 D7 留存为用户加权 `2.29%`、队列日均 `2.25%`；相邻行为流转仅保留 `0 < delta_seconds <= 86400`，排除同秒并发 `64,090` 对与超 24 小时 `121,874` 对，Top-3 为 `搜索 → 浏览`（`60,934`）、`浏览 → 加购`（`35,997`）、`加购 → 浏览`（`25,587`）。
- **卡方检验（训练集去重 `n = 88,462`）**：有加购购买率 `1.32%` vs 无加购 `0.09%`（差 `+1.22` 个百分点，Newcombe 95% CI `[0.97%, 1.53%]`，`χ² = 491.68`，`p = 6.15e-109`，Cramér's V `0.0746`），仅反映相关性。
- **聚类稳健 Logit 与共线性处理**：在 `317,303` 条训练快照上按客户聚类（`88,462` 簇）拟合 `statsmodels.Logit`；剔除完全共线净加购与冗余最高价格桶，改用价差 `price_bucket_spread`（OR `1.039`，VIF `2.07`）。19 个保留特征全部收敛并获得有限置信区间，显著变量包括 `purchase_to_view_ratio`（OR `4.95`，`[2.15, 11.43]`）、`unique_categories_30d`（OR `1.26`）、`active_days`（OR `1.16`）、`days_since_last_event`（OR `0.94`）。最大 VIF 为 `13.88`（`unique_items`），其余 5 个 VIF≥5 的计数项为 `5.78–9.87`；为避免遗漏交互广度混杂控制而保留 `unique_items`，同时不对其系数符号作机械因果解读。

### 5.3 模型对比与选型依据

| 模型 | 验证 ROC-AUC | 验证 PR-AUC | 测试 ROC-AUC | 测试 PR-AUC | 测试 Top-10% 精确率 | 测试 Top-10% 召回率 | 测试 Lift@10% | 测试 Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 逻辑回归（选定） | 0.8733 | 0.0770 | 0.8612 | 0.0824 | 2.85% | 66.93% | 6.69× | 0.0041 |
| LightGBM（备选） | 0.8811 | 0.0751 | 0.8680 | 0.0810 | 2.95% | 69.26% | 6.93× | 0.0041 |

预设唯一选型口径为**验证集 PR-AUC**（极不平衡下对头部误报更敏感）：逻辑回归经 `log1p` 变换后在验证集（`0.0770` vs `0.0751`）、测试集 PR-AUC（`0.0824` vs `0.0810`）及 LogLoss（`0.022016` vs `0.022183`）均占优，且在 3 个 7 天测试截点窗中的后两窗（`10-22`、`10-29`）保持领先（整体 PR-AUC 范围 `0.0754–0.0917`）。若运营目标改为固定 10% 容量下的全局召回最大化，LightGBM（`69.26%` / `6.93×`）具备备选价值。主选模型标准化系数权重前五为 `days_since_last_event`（`19.4%`）、`unique_categories_30d`（`17.3%`）、`purchase_count`（`10.6%`）、`mean_price_bucket_30d`（`9.6%`）、`max_price_bucket_30d`（`9.5%`）。

### 5.4 未来打分与 RFM 二维触达矩阵

在 `2022-11-09` 对 `44,964` 位活跃客户完成脱敏打分（BLAKE2s 摘要生成 `customer_id`，删除明文 `user_id`），结合 RFM+KMeans 分层与预测分位带生成二维策略矩阵（全量结果见 `reports/latest/customers.parquet`）：

| RFM 分层 | 总人数 | 优先触达 | 持续观察 | 低频培育 |
| --- | ---: | ---: | ---: | ---: |
| 浅层浏览访客 | 39,332 | 0 | 17,285 | 22,047 |
| 高意向加购待转化 | 3,142 | 2,315 | 801 | 26 |
| 沉睡客户 | 927 | 0 | 103 | 824 |
| 稳健回购 | 754 | 754 | 0 | 0 |
| 待唤醒 | 547 | 492 | 55 | 0 |
| 高频复购 | 249 | 245 | 2 | 2 |
| 其他行为待转化 | 13 | 0 | 1 | 12 |
| **合计** | **44,964** | **3,806** | **18,247** | **22,911** |

### 5.5 工程验证与复现

- **关系型分析（PostgreSQL）**：[`sql/recsys_analysis.sql`](sql/recsys_analysis.sql) 经 `psycopg2` + `COPY FROM STDIN` 批量导入后执行顺序漏斗、UV 与 DAU；GitHub Actions CI 启动 `postgres:16-alpine` 服务容器执行核对。
- **Hive SQL 迁移包（离线本地集群 4/4 PASS）**：[`sql/hive/`](sql/hive/README.md) 含分层建表、漏斗与完整周趋势、30 天滑窗防泄漏与防倾斜聚合、脱敏 RFM 导出 4 份 `.hql`，已在本地 Docker `hive-metastore`（`apache/hive:4.0.0`）+ `spark-thrift`（`apache/spark:3.5.6`）环境通过 Beeline 实跑验证（未接入线上调度）。
- **Linux 批处理与兼容脚本**：[`scripts/run_batch_pipeline.sh`](scripts/run_batch_pipeline.sh) 支持 `--dry-run` 前置校验与关键产物非空检查；[`scripts/crontab.example`](scripts/crontab.example) 给出 `flock` 防重入调度示例；`dashboard.py` 保留本地回归兼容。

```bash
# 安装依赖与运行主流程（需在 .env 中配置 DATABASE_URL 并放置 RecSys 2025 原始数据）
python -m pip install -r requirements.txt
python run.py --config config.yaml

# 生成策略对比、成本敏感性报告与 CRM 脱敏名单样例
python scripts/run_outreach_sensitivity.py

# 编译静态交互门户并执行检查
python scripts/build_portal.py
bash scripts/run_batch_pipeline.sh --config config.yaml --dry-run
python -m ruff check .
python -m pytest tests/test_outreach_sensitivity.py -q
```

测试套件共收集 48 项用例（原 42 项核心/PostgreSQL/Hive/批处理/看板回归测试 + 新增 6 项 [`tests/test_outreach_sensitivity.py`](tests/test_outreach_sensitivity.py) 策略仿真与交付物校验）。可选 AI 解读模块支持通过 `.env` 配置 `AI_*` 或 `OPENAI_*` 前缀，未配置或调用失败时自动回退至本地摘要。

## 六、局限与边界说明

- **观察性数据与缺失回传**：仅含 2022 年静态公开日志抽样与匿名价格分位桶，无真实金额、触达成本、退订或转化回传；离线排序（`PR-AUC 0.0824`、`Lift@10% 6.69×`）不等价于因果增量（uplift）。
- **规划值与实跑差距**：`385,191/组` 为历史快照基线下的 `design_only` 样本量规划，当前 1/128 抽样池存在超 71 万缺口，未执行任何线上 A/B 实验；上线前须切回全量流量并用去重合格用户的 ITT 购买率重算。
- **统计与工程范围**：聚类稳健 Logit 中仍有 6 个计数特征 VIF 处于 `5.78–13.88`；Hive SQL 迁移包与批处理脚本均属离线工程验证，未接入线上生产调度。

## 七、目录结构

```text
├── config.yaml                               # 抽样模数、A/B 相对 MDE 配置
├── pyproject.toml / requirements.txt         # 依赖、Ruff 与 Pytest 配置
├── run.py                                    # 主流程 CLI 入口
├── portal/index.html                         # Apache ECharts 静态交互门户
├── dashboard.py                              # 本地兼容保留，供回归测试
├── src/
│   ├── data/pipeline.py                      # 事件契约、去重与质量审计
│   ├── features/windows.py                   # 20 维特征、时间滑窗与打分快照
│   ├── models/train.py                       # 逻辑回归 / LightGBM 训练与解释
│   ├── statistics/analysis.py                # 训练期卡方检验、聚类稳健 Logit 与 VIF
│   ├── decision/                             # 固定容量策略对照、重叠核查与成本敏感性仿真
│   ├── experiments.py                        # A/B 样本量规划
│   ├── growth.py                             # 主流程编排、RFM+KMeans 与触达矩阵
│   ├── sql_analysis.py                       # PostgreSQL 分析封装
│   └── ai/                                   # 可选双前缀 AI 解读与本地回退
├── sql/
│   ├── recsys_analysis.sql                   # PostgreSQL 漏斗、DAU 与活跃分层
│   └── hive/                                 # 离线验证 Hive SQL 迁移包（4/4 PASS）
├── scripts/
│   ├── run_outreach_sensitivity.py           # 策略对比与 CRM 名单样例生成脚本
│   ├── build_portal.py                       # 静态交互门户编译脚本
│   ├── run_batch_pipeline.sh                 # Linux 批处理脚本（支持 --dry-run）
│   └── crontab.example                       # 定时调度示例
├── outputs/
│   ├── outreach_strategy_comparison.csv      # 策略与成本敏感性全量矩阵（432 行）
│   └── ops_campaign_target_list_sample.csv   # CRM 脱敏触达名单分层样例（80 户）
├── reports/
│   ├── outreach_strategy_report.md           # 固定容量策略与负收益边界报告
│   └── latest/                               # 离线指标 JSON 与汇总 Parquet
├── docs/
│   ├── business_review_memo.md               # 业务评审备忘录（BRD + 预注册设计稿）
│   ├── ab_test_plan.md                       # A/B 样本量规划文档
│   ├── data_dictionary.md                    # 数据字典
│   └── images/                               # 静态门户截图
└── tests/
    ├── test_core.py                          # 核心契约、PostgreSQL 与看板测试
    ├── test_pipeline_and_models.py           # 缺失值、早停、完整周与 RFM 测试
    ├── test_hive_and_ops.py                  # Hive SQL 与批处理脚本校验
    └── test_outreach_sensitivity.py          # 策略仿真、负 ROI 与交付物契约测试
```
