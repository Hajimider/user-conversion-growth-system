# 用户转化预测与智能运营决策系统

> 基于 Synerise RecSys 2025 公开零售行为日志的**离线转化排序、统计分析与 A/B 样本量规划**（不含线上实时运营引擎、真实触达回传或因果增益验证）。

运营触达预算有限，单靠历史购买记录很难判断哪些用户在近期真正有下单倾向。本项目完成从字段对齐、去重与质量审计、漏斗及留存统计，到训练期卡方检验、聚类稳健 Logit、商品属性特征工程、模型选型、脱敏名单导出与 A/B 样本量规划的离线分析流程。尽管仓库名称沿用“智能运营决策系统”，实际定位为本科应用统计与数据挖掘范畴的离线实验仓库，不构成线上自动决策或已验证的转化提升系统。

对外展示层采用零后端 Apache ECharts 静态交互门户（[在线访问](https://hajimider.github.io/user-conversion-growth-system/)，源码 [`portal/index.html`](portal/index.html)，由 [`scripts/build_portal.py`](scripts/build_portal.py) 编译），直读离线汇总产物即可预览。关系型分析 SQL 引擎采用 PostgreSQL（`psycopg2` + `COPY FROM STDIN` 百万级批量导入，CI 通过 `postgres:16-alpine` service 容器核对口径）；数仓与工程侧已配套通过本地 Docker Hive/Spark Beeline 实跑验证的 **Hive SQL 分桶分区迁移包（4/4 PASS）** 与 **Linux 定时批处理脚本**（均属离线验证，未接入线上生产调度）。

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Pandas](https://img.shields.io/badge/Data-Pandas%20%7C%20PyArrow-150458?logo=pandas&logoColor=white)](requirements.txt)
[![Hive SQL](https://img.shields.io/badge/Hive%20SQL-4%2F4%20PASS-D97706?logo=apachehive&logoColor=white)](sql/hive/README.md)
[![Linux](https://img.shields.io/badge/Linux-批处理调度-334155?logo=linux&logoColor=white)](scripts/run_batch_pipeline.sh)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%7C%20psycopg2-336791?logo=postgresql&logoColor=white)](sql/recsys_analysis.sql)
[![Models](https://img.shields.io/badge/Models-Logistic%20%7C%20LightGBM-4F46E5)](requirements.txt)
[![Live Portal](https://img.shields.io/badge/Live%20Portal-GitHub%20Pages-222222?logo=githubpages&logoColor=white)](https://hajimider.github.io/user-conversion-growth-system/)
[![Tests](https://img.shields.io/badge/Pytest-42%20passed-2EA043?logo=pytest&logoColor=white)](tests/test_core.py)

## 角色视角导读（数挖主力 vs 数分切片）

| 视角 | 关注主线 | 核心模块与指标 |
| --- | --- | --- |
| **数据挖掘 / 算法工程（主力）** | 30 天滑窗防标签泄漏、时间隔离双过渡周、极不平衡 PR-AUC 选型与共线性取舍、Hive 数仓宽表迁移、Linux 批处理 | `src/features/windows.py`、`src/models/train.py`、`src/statistics/analysis.py`、[`sql/hive/02_sliding_window_features.hql`](sql/hive/02_sliding_window_features.hql)、[`scripts/run_batch_pipeline.sh`](scripts/run_batch_pipeline.sh)；测试 PR-AUC `0.0824` / ROC-AUC `0.8612` / Lift@10% `6.69×` |
| **数据分析 / 运营策略（切片）** | 百万级顺序漏斗、排除同秒并发的 Top-10 行为流转、19 完整自然周趋势、D7 留存、RFM 分层与 A/B 实验样本量规划 | [`sql/recsys_analysis.sql`](sql/recsys_analysis.sql)、[`sql/hive/01_funnel_and_weekly_trend.hql`](sql/hive/01_funnel_and_weekly_trend.hql)、[`sql/hive/03_rfm_and_targeting_export.hql`](sql/hive/03_rfm_and_targeting_export.hql)、[`docs/ab_test_plan.md`](docs/ab_test_plan.md)；漏斗 `144,244 → 14,457 → 3,464`，A/B 每组 `385,191` 人 |

## 分析目标

项目围绕四个具体的运营与建模问题展开：

1. 用户在浏览、加购、购买三步中主要流失于哪个环节，不同活跃层级的购买率差异有多大？
2. 未来 7 天内哪些用户更有可能下单，触达前 10% 人群时的命中率相对随机投放提升多少倍？
3. 控制其余特征及同一用户多条快照的相关性后，哪些行为与商品属性仍与购买显著相关？
4. 如何将购买概率与历史 RFM 分层合并导出脱敏名单，并同步完成拟上线 A/B 实验的样本量规划（尚未执行）？

### 主线实测结果

| 维度 | 实测结果 | 口径与来源 |
| --- | --- | --- |
| 数据规模 | 1,186,904 条事件 / 146,255 位用户 | 原始 175,637,473 条日志按 `client_id` 哈希取模（`sample_modulus=128`），保留抽中用户全部事件，去重 191,860 条 |
| 时间范围 | 2022-06-23 至 2022-11-09 UTC | 共 140 天，DAU 在 1,350 到 3,256 之间，日均 2,084 |
| 历史滑窗快照 | 600,246 条 | 30 天观察窗、7 天预测窗，步长 7 天 |
| 时间隔离测试集 | 120,659 条快照 | 训练、验证、测试按 `cutoff` 升序切分，段间各隔开 7 天；测试集基准购买率 `0.426%`（514 个正样本） |
| 购买排序表现 | Precision@10% `2.85%` / Recall@10% `66.93%` / Lift@10% `6.69×` | 逻辑回归（按验证 PR-AUC 选定：`0.0770`；测试 PR-AUC `0.0824`，ROC-AUC `0.8612`，Brier `0.0041`） |
| 主转化漏斗 | 144,244 → 14,457（10.0%）→ 3,464（2.4%） | PostgreSQL 顺序漏斗 `浏览 → 加购 → 购买`，另有 5 类行为独立 UV |
| 未来 7 天打分 | 44,964 位脱敏客户 | 截止 `2022-11-09`，预测至 `2022-11-16`，已删明文 `user_id`；优先触达 3,806、持续观察 18,247、低频培育 22,911 |
| A/B 样本量规划 | 每组 385,191 / 合计 770,382 人 | 基准 `0.426%`、组级相对提升 10%、双侧 α=0.05、功效 80%（仅规划，未执行线上实验） |

> 这批数字全部来自 2022 年静态公开事件日志的离线评估。测试集 `PR-AUC 0.0824`、`Precision@10% 2.85%`、`Recall@10% 66.93%`、`Lift@10% 6.69×` 均为**离线排序指标**，仅说明模型是否把历史上发生购买的快照排在前面，不代表因果转化提升；每组 `385,191` 人仅属于 **A/B 样本量规划**（未执行线上对照实验），仓库不含真实营销触达或成本回传数据。要验证触达增量，必须按 [docs/ab_test_plan.md](docs/ab_test_plan.md) 开展线上随机对照实验。

## 静态门户界面

![用户转化预测与智能运营决策系统静态交互门户总览（Apache ECharts）：核心指标、顺序转化漏斗与 RFM 分层分布](docs/images/portal_overview.png)

对外静态交互门户（[在线访问](https://hajimider.github.io/user-conversion-growth-system/)，源码 [`portal/index.html`](portal/index.html)）基于 Apache ECharts 构建，直读离线汇总产物，分为项目总览与漏斗、行为趋势与留存、建模评估与统计解释、运营分层与 A/B 规划 4 个视图。其余 3 个视图如下：

<table width="100%">
  <tr>
    <td width="100%" valign="top">
      <img src="docs/images/portal_behavior.png" alt="行为趋势与留存：19 个完整自然周高意向 UV 趋势、活跃层级购买率与卡方检验、相邻行为流转 Top-10 及 D7 留存曲线" width="100%" style="height: auto;" />
      <p align="center"><b>行为趋势与留存</b><br>展示 19 个完整自然周高意向行为 UV 趋势（可切换至全量日趋势双轴视图）；中部并排呈现剔除购买自计数的活跃层级购买率（含合并基线 <code>2.84%</code> 与训练期加购关联卡方检验摘要）以及排除同秒并发与跨天长间隔后的相邻行为流转 Top-10；底部为 133 个完整队列的 D7 活跃留存曲线（用户加权 <code>2.29%</code>、队列日均 <code>2.25%</code>）。</p>
    </td>
  </tr>
  <tr>
    <td width="100%" valign="top">
      <img src="docs/images/portal_modeling.png" alt="建模评估与统计解释：时间隔离切分、模型对比表、指标对比、十分位校准曲线、分窗稳定性、特征重要性 Top-12 与聚类稳健 Logit OR/VIF" width="100%" style="height: auto;" />
      <p align="center"><b>建模评估与统计解释</b><br>上方展示按时间隔离切分的三段快照量与逻辑回归、LightGBM 离线评估明细表（附早停隔离说明）；中部并排给出核心排序指标对照与测试集十分位校准曲线，以及测试期 3 个 7 天窗口的 PR-AUC 稳定性走势；下方呈现主选模型特征重要性 Top-12 与聚类稳健 Logit 的调整后 OR、95% CI 及 VIF 诊断表。</p>
    </td>
  </tr>
  <tr>
    <td width="100%" valign="top">
      <img src="docs/images/portal_operations.png" alt="运营分层与 A/B 规划：触达优先级分布、RFM 交叉堆叠图与聚合汇总、A/B 样本量规划卡片及数据质量审计摘要" width="100%" style="height: auto;" />
      <p align="center"><b>运营分层与 A/B 规划</b><br>展示 44,964 位待运营客户的触达优先级概览、优先级与 RFM 分层交叉堆叠图及聚合汇总表（无明文用户标识）；下方集中呈现待执行 A/B 上线实验样本量规划卡片（每组 <code>385,191</code> 人，基准 <code>0.426%</code>、相对 MDE <code>10%</code>）与清洗前后数据质量审计摘要。</p>
    </td>
  </tr>
</table>

## 技术栈

| 环节 | 工具与做法 |
| --- | --- |
| 数据读取与配置 | Python 3.10+、Pandas、NumPy、PyArrow、Parquet、PyYAML、固定哈希抽样、字段对齐与去重 |
| SQL 与统计 | PostgreSQL（`psycopg2` + `COPY FROM STDIN`、临时视图与 `FILTER (WHERE ...)` CTE）、SciPy 卡方检验、Newcombe 95% 区间、Cramér's V、`statsmodels.Logit`（客户级聚类稳健标准误与 VIF） |
| 特征工程 | 30 天与近 7 天计数、活跃天数、去重商品/类目数、价格分位桶统计（缺失保留 NaN）、距上次交互天数、转化比率、RFM 代理与 KMeans |
| 模型与解释 | scikit-learn LogisticRegression（`log1p` + 训练集条件中位数插补）、LightGBM（原生缺失路由 + 训练集末段早停隔离）、校准曲线与精确截点分窗稳定性 |
| 门户与 AI | Apache ECharts 零后端静态交互门户（GitHub Pages 部署，由 `scripts/build_portal.py` 编译，直读离线汇总产物，含 4 个交互视图、数据质量/A/B 卡片与聚合汇总表）；可选双前缀 `.env` AI 解读模块（标准库 `urllib`）与本地摘要回退 |
| 工程检查 | `pyproject.toml`、`config.yaml`、`run.py` CLI 与 `logging`、Ruff、Pytest、GitHub Actions CI（`postgres:16-alpine` service 容器） |

## 流程架构

```mermaid
flowchart LR
    A["RecSys 2025 Parquet"] --> B["哈希抽样、字段对齐与去重"]
    B --> C["data_quality.json"]
    B --> D["PostgreSQL 漏斗、UV 与 DAU"]
    B --> E["30 天滑窗特征 + 商品属性"]
    E --> F["时间隔离切分: 训练/验证/测试"]
    F --> G["逻辑回归 (log1p)"]
    F --> H["LightGBM (早停正则化)"]
    G --> I["按验证集 PR-AUC 选模"]
    H --> I
    F --> J["训练期卡方检验与聚类稳健 Logit"]
    I --> K["未来 7 天打分 (44,964 人脱敏)"]
    E --> L["RFM 分层与二维触达矩阵"]
    K --> L
    I --> M["ab_test_plan.json"]
    D --> N["Apache ECharts 静态门户"]
    L --> N
    J --> N
    M --> N
```

入口是 [`run.py`](run.py)，默认读 [`config.yaml`](config.yaml)。各模块分工很简单：字段归一化和质量审计在 [`src/data/pipeline.py`](src/data/pipeline.py)，滑窗特征与时间切分在 [`src/features/windows.py`](src/features/windows.py)，模型训练与解释在 [`src/models/train.py`](src/models/train.py)，统计检验和聚类稳健 Logit 在 [`src/statistics/analysis.py`](src/statistics/analysis.py)，A/B 样本量计算在 [`src/experiments.py`](src/experiments.py)，全流程编排和名单导出在 [`src/growth.py`](src/growth.py)，SQL 写在 [`sql/recsys_analysis.sql`](sql/recsys_analysis.sql)。

## 数据清洗与特征

### 来源与质量检查

主线读的是 Synerise RecSys Challenge 2025 官方预处理数据集（`data/raw/recsys_2025/` 下的 `product_properties.parquet` 和 `input/` 里的 5 份行为日志）。读入后统一收口为 `user_id`、`timestamp`、`event_type`、`item_id`、`session_id` 和 `event_type_raw`。`page_visit` 与 `search_query` 的 `item_id` 本来就为空，原始日志也没提供会话编号，所以 `session_id` 全留空，不塞占位假 ID。

每次执行 `run.py`，清洗前后对照会写入 [`reports/latest/data_quality.json`](reports/latest/data_quality.json)：

| 审计项 | 清洗前 | 清洗后 |
| --- | --- | --- |
| 抽样行数 | 1,378,764 | 1,186,904 |
| 完全重复行 | 191,860（13.92%） | 0 |
| 未知事件 / 缺失时间戳 | 0 / 0 | 0 / 0 |
| 独立用户 / 去重商品 | 146,255 / 33,392 | 146,255 / 33,392 |
| `item_id` / `session_id` 缺失率 | 94.56% / 100.00% | 94.00% / 100.00% |

清洗后 5 类事件分布：浏览 `1,042,109`、搜索 `73,588`、加购 `44,646`、移出购物车 `14,890`、购买 `11,671`。

### 滑窗与防泄漏

```mermaid
flowchart LR
    A["历史事件流 + 商品表"] --> B["预测时点 cutoff"]
    B --> C["过去 30 天观察窗"]
    B --> D["未来 7 天标签窗"]
    C --> E["20 维特征"]
    D --> F["label: 是否购买"]
    E --> G["按 cutoff 排序，隔开 7 天"]
    F --> G
    G --> H["训练集 317,303"]
    G --> I["验证集 81,103"]
    G --> J["测试集 120,659"]
```

- `build_snapshot_dataset()` 只看 `timestamp <= cutoff` 的记录，标签取 `(cutoff, cutoff + 7 天]` 内有没有 `purchase`。
- `time_split()` 按 `cutoff` 升序切分，并强制约束前一阶段的 `label_end` 早于后一阶段的 `cutoff`，避免标签窗口重叠。
- `build_scoring_snapshot()` 在最后一个观测时点 `2022-11-09` 生成无标签特征，用于预测到 `2022-11-16`。

### 20 维特征（`conversion_features_v3`）

在原来的 17 个行为特征上，关联 `product_properties.parquet` 补了 3 个商品属性字段（`mean_price_bucket_30d`、`max_price_bucket_30d`、`unique_categories_30d`）：

| 分组 | 数量 | 字段 |
| --- | --- | --- |
| 30 天行为计数 | 5 | `view_count`、`search_count`、`add_to_cart_count`、`remove_from_cart_count`、`purchase_count` |
| 活跃与覆盖 | 2 | `active_days`、`unique_items` |
| 新鲜度 | 1 | `days_since_last_event` |
| 近 7 天动态 | 6 | 5 类 `recent_7d_*` 计数、`recent_7d_activity_ratio` |
| 转化率与净加购 | 3 | `cart_to_view_ratio`、`purchase_to_view_ratio`、`net_add_to_cart` |
| 商品属性 | 3 | `mean_price_bucket_30d`、`max_price_bucket_30d`、`unique_categories_30d` |

## SQL 漏斗、留存与统计检验

### 漏斗、独立 UV 和 DAU

搜索不是下单必经步骤，所以 [`sql/recsys_analysis.sql`](sql/recsys_analysis.sql) 把顺序漏斗定在 `浏览 → 加购 → 购买`：

- 顺序漏斗：浏览 `144,244` → 加购 `14,457`（折算浏览 `10.02%`）→ 购买 `3,464`（折算加购 `23.96%`，相对浏览 `2.40%`）。
- 5 类行为各自 UV：浏览 `144,244`、加购 `14,744`、搜索 `9,964`、购买 `5,853`、移出购物车 `4,276`。
- DAU：140 天里每天在 `1,350` 至 `3,256` 人波动，均值 `2,084.1`。
- 周度趋势口径：只保留覆盖自然周完整 7 个日历日的周，已剔除首周 `2022-06-20` 与末周 `2022-11-07`，`behavior_trend.parquet` 共保留 **`19` 个完整自然周**（`2022-06-27` 至 `2022-10-31`），防止半截周被误读成流量骤降。

### 活跃分层与 D7 留存

为避免已购买用户因购买日志较多而被归入高活跃组，分桶时剔除 `purchase` 本身，仅按非购买交互次数划分：

| 分层 | 非购买交互次数 | 用户数 | 购买人数 | 购买率 |
| --- | --- | --- | --- | --- |
| 低活跃（low） | 1 次 | 62,258 | 76 | 0.12% |
| 中活跃（medium） | 2–5 次 | 46,310 | 213 | 0.46% |
| 高活跃（high） | 6 次及以上 | 35,938 | 3,815 | 10.62% |
| 无前置交互直接购买（none） | 0 次 | 1,749 | 1,749 | 100.00%（单独剥离） |

三个常规层级的购买率一路往上涨（`0.12% → 0.46% → 10.62%`），看板虚线标的是按人数加权的合并购买率 **`2.84%`**（`4,104 / 144,506`），不是三组比率的简单平均（`3.73%`）。剩下 `1,749` 个没有任何浏览/搜索/加购却直接下单的人，如果放进柱图，那根 `100%` 的柱子会把前三个层级全压成地平线，所以只在图表副注里单独交代人数。

D7 留存的右删失处理放在 `src/growth.py:_retention_7d` 落盘前做完：末尾 7 天观察窗不足的队列直接剔除，写入 `retention.parquet` 的是 `133` 个完整队列（`2022-06-23` 至 `2022-11-02`）。`growth_metrics.json.retention_summary` 同时记录两个口径：**按用户人数加权留存率 `2.29%`**（`3,195 / 139,413`）和**按队列日均留存率 `2.25%`**；另外首日队列受观测窗起点左删失影响，已在看板留存图底部明确披露。

### 相邻行为流转 Top-10

流转统计按用户时间升序配对，仅保留 `0 < delta_seconds <= 86400` 的相邻事件对，避免把同秒并发日志或跨天长间隔误当成连续行为。当前这批数据共排除同秒并发 `64,090` 对、超过 24 小时跨天间隔 `121,874` 对（口径与剔除数同步写在 [`reports/latest/behavior_summary.json`](reports/latest/behavior_summary.json)，看板动态读取展示）。

排除同类连续重复后的 Top-10 流转：

| 排名 | 相邻流转路径 | 有效次数 |
| --- | --- | --- |
| 1 | `搜索 → 浏览` | 60,934 |
| 2 | `浏览 → 加购` | 35,997 |
| 3 | `加购 → 浏览` | 25,587 |
| 4 | `浏览 → 搜索` | 12,609 |
| 5 | `浏览 → 移出购物车` | 7,037 |
| 6 | `移出购物车 → 浏览` | 5,966 |
| 7 | `浏览 → 购买` | 4,873 |
| 8 | `购买 → 浏览` | 4,481 |
| 9 | `加购 → 移出购物车` | 1,961 |
| 10 | `搜索 → 加购` | 1,393 |

### 卡方检验与聚类稳健 Logit

这部分只在训练集上跑，不碰验证集和测试集：

- **加购关联卡方检验**：每个训练期用户只留最后一条快照（`n = 88,462`），免得同一人重复计数。有加购记录的购买率 `1.32%`（`n = 6,532`），没有的 `0.09%`（`n = 81,930`），差 `+1.22` 个百分点（Newcombe 95% CI `[0.97%, 1.53%]`），Pearson `χ² = 491.68`，`p = 6.15e-109`，Cramér's V 为 `0.0746`。这只能说明“加过购的人更容易买”，不是因果证据。
- **多变量 `statsmodels.Logit`**：在 `317,303` 条训练快照上拟合（标准误按客户聚类，`cov_type="cluster"`，`88,462` 簇）。建模前删去了完全共线项（净加购次数，即加购减去移出）和冗余项（最高价格桶），改用价差特征 `price_bucket_spread`（最高 − 平均，OR `1.039`，VIF `2.07`），缺失值仅在训练快照范围内按中位数插补。调整后较明显的几个变量：`purchase_to_view_ratio`（OR `4.95`，95% CI `[2.15, 11.43]`）、`unique_categories_30d`（OR `1.26`，`[1.09, 1.45]`）、`active_days`（OR `1.16`，`[1.13, 1.20]`）、`purchase_count`（OR `1.16`，`[1.04, 1.30]`）、`days_since_last_event`（OR `0.94`，`[0.92, 0.95]`）。保留的 19 个特征全部拿到有限置信区间，迭代 VIF 剔除上限设为 `20.0`（见 `src/statistics/analysis.py`）。当前报告中**最大 VIF 为 `13.88`**（精确值 `13.8829`，对应特征 **`unique_items`**）；其余 5 个 VIF≥5 的特征为 `add_to_cart_count`（`9.87`）、`remove_from_cart_count`（`9.06`）、`unique_categories_30d`（`7.68`）、`view_count`（`6.24`）、`recent_7d_add_to_cart`（`5.78`）。

  **为什么保留 `unique_items`（VIF `13.88`）而非一刀切删除？** `unique_items` 与浏览/加购/移出/去重类目共同度量用户 30 天内的交互广度与商品探索规模，属于关键混杂控制变量；在聚类稳健 Logit（`88,462` 个客户簇）下所有 19 个特征均已收敛并取得有限置信区间，因此按“VIF>5 需关注但不单独作为删变量依据”的原则保留，避免遗漏行为规模控制；同时明确提示不要对单个高度相关计数项的符号做机械因果解读。

## 模型训练与对比

价格桶特征保留原生缺失（`NaN` 与真实价格桶 `0` 严格区分）。逻辑回归标准化前给右偏计数列做 `log1p`，仅在训练管道内按训练集条件中位数插补，随机种子固定 `2026`。LightGBM 直接使用原生缺失路由，并设较温和正则化（`max_depth=4`、`num_leaves=15`、`min_child_samples=60`、`subsample=0.8`、`colsample_bytree=0.8`、`reg_lambda=2`、`learning_rate=0.05`）；**早停只使用训练集末段子集**（拟合 `235,073` 条 / 早停 `82,230` 条，停在第 `15` 轮），最终选型验证集完全不参与早停。

| 模型 | 验证 ROC-AUC | 验证 PR-AUC | 测试 ROC-AUC | 测试 PR-AUC | 测试 Top-10% 精确率 | 测试 Top-10% 召回率 | 测试 Lift@10% | 测试 Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 逻辑回归（选定） | 0.8733 | 0.0770 | 0.8612 | 0.0824 | 2.85% | 66.93% | 6.69× | 0.0041 |
| LightGBM（备选） | 0.8811 | 0.0751 | 0.8680 | 0.0810 | 2.95% | 69.26% | 6.93× | 0.0041 |

按验证集 PR-AUC 选出**逻辑回归**（`0.0770` vs LightGBM `0.0751`），在测试集 PR-AUC 上也略高于 LightGBM（`0.0824` vs `0.0810`）；LightGBM 在测试集 Top-10% 精确率（`2.95%` vs `2.85%`）、召回率（`69.26%` vs `66.93%`）、ROC-AUC（`0.8680` vs `0.8612`）和 Brier（`0.004081` vs `0.004118`）上仍有微弱优势，属于典型的排序指标权衡。

#### 为什么最终主选逻辑回归而非 LightGBM？（实证归因）

1. **预设唯一选型口径**：测试集基准购买率仅 `0.426%`（`120,659` 条快照中 `514` 个正样本），极不平衡场景下 PR-AUC 对头部误报更敏感，因此 `src/models/train.py` 提前锁定以**验证集 PR-AUC** 唯一选模（测试集仅做报告）。验证集 LR 为 `0.0770` vs LightGBM `0.0751`（领先 `+0.0019`），测试集复现 LR `0.0824` vs `0.0810`（领先 `+0.0014`），测试 LogLoss 同样是 LR 更低（`0.022016` vs `0.022183`）。
2. **领域特征变换 + 极稀疏早停约束**：逻辑回归前序已做 `log1p` 压缩右偏计数、比率构造与 `StandardScaler`，能拟合出平滑单调的 10 分位概率排序（测试校准均值跨度 `0.0008`–`0.0241`）。相反，LightGBM 在训练集末段早停仅迭代了 **`15` 轮**（`max_depth=4`、`num_leaves=15`、`reg_lambda=2`），在极低正类密度下树分裂受限：2 个特征（`remove_from_cart_count`、`recent_7d_remove_from_cart`）分裂增益为 `0`，测试校准曲线仅合并出 `7` 个有效分箱（预测概率集中在 `0.0021`–`0.0164`），头部极高意向拉开的颗粒度反而不如正则化线性模型。
3. **跨时间窗口稳定性与权衡**：测试期 3 个截点窗口中，LR 在后两个窗口（`10-22`、`10-29`）PR-AUC 均高于 LightGBM（`0.0866` vs `0.0835`；`0.0917` vs `0.0899`），仅在首窗 `10-15` 略低（`0.0754` vs `0.0783`）。但必须客观说明：如果运营目标改为固定前 10% 触达配额的全局召回最大化（`Recall@10%` / `Lift@10%`）而非 PR-AUC 综合精准度，LightGBM（`69.26%` / `6.93×` vs LR `66.93%` / `6.69×`）具备可讨论的备选价值。

测试期按 7 天拆成 3 个精确截点窗口看波动（只做检查，不参与选模）：`2022-10-15`、`2022-10-22`、`2022-10-29`，主选逻辑回归的 PR-AUC 在 `0.0754`–`0.0917`，ROC-AUC 在 `0.8522`–`0.8779`，Brier 在 `0.0037`–`0.0048`。

### 特征重要性

主选模型（逻辑回归）按标准化系数绝对值占比，前五如下：

1. 距最近交互天数 `days_since_last_event`（`19.4%`）
2. 近 30 日去重类目数 `unique_categories_30d`（`17.3%`）
3. 近 30 日购买次数 `purchase_count`（`10.6%`）
4. 近 30 日平均价格桶 `mean_price_bucket_30d`（`9.6%`）
5. 近 30 日最高价格桶 `max_price_bucket_30d`（`9.5%`）

补进来的 3 个商品属性特征全部进入前五。作为对比参考，LightGBM 分裂增益占比前五为：`purchase_to_view_ratio`（`24.7%`）、`purchase_count`（`18.0%`）、`mean_price_bucket_30d`（`15.8%`）、`max_price_bucket_30d`（`13.2%`）、`days_since_last_event`（`10.1%`）。

## 未来打分与触达名单

在 `2022-11-09` 给 `44,964` 位活跃客户打了未来 7 天（至 `2022-11-16`）购买分。导出前用 BLAKE2s（8 字节摘要）生成脱敏 `customer_id`，原 `user_id` 直接删掉。

已买过的人用训练期 KMeans 分成高频复购、稳健回购、待唤醒；没买过的人走规则分层。再结合购买倾向分位带（前 10% / 接着 40% / 后 50%），生成触达优先级、建议动作（`recommended_action`）和频控提示（`frequency_cap_note`）：

| RFM 分层 | 总人数 | 优先触达 | 持续观察 | 低频培育 |
| --- | --- | --- | --- | --- |
| 浅层浏览访客 | 39,332 | 0 | 17,285 | 22,047 |
| 高意向加购待转化 | 3,142 | 2,315 | 801 | 26 |
| 沉睡客户 | 927 | 0 | 103 | 824 |
| 稳健回购 | 754 | 754 | 0 | 0 |
| 待唤醒 | 547 | 492 | 55 | 0 |
| 高频复购 | 249 | 245 | 2 | 2 |
| 其他行为待转化 | 13 | 0 | 1 | 12 |
| 合计 | 44,964 | 3,806 | 18,247 | 22,911 |

静态门户「运营分层与 A/B 规划」视图（[在线访问](https://hajimider.github.io/user-conversion-growth-system/)）展示 44,964 位待运营客户的触达优先级概览、优先级与 RFM 交叉分布及聚合汇总表（无明文用户标识），以及 `ab_test_plan.json` 线上 A/B 实验样本量规划卡片。`reports/latest/customers.parquet` 保留全量脱敏打分结果，包含 `购买倾向分位带`（`propensity_band`）、`建议动作`（`recommended_action`）与 `频控提示`（`frequency_cap_note`）策略列。

## 运行与复现

### 安装依赖

```bash
python -m pip install -r requirements.txt
```

统计检验显式声明 `scipy>=1.10,<2`；已清理未使用的 `requests` 依赖，全部依赖同步维护在 `requirements.txt` 与 `pyproject.toml`。

### 跑主流程与构建静态门户

仅预览结果可直接访问 [GitHub Pages 在线门户](https://hajimider.github.io/user-conversion-growth-system/)，或执行 `python scripts/build_portal.py` 编译并在浏览器打开 [`portal/index.html`](portal/index.html)。

完整复现需先准备 PostgreSQL 实例，把 [`.env.example`](.env.example) 复制为 `.env` 并填写 `DATABASE_URL`（也可直接通过环境变量传入，格式见 `.env.example`）；流程通过 `psycopg2` 与 `COPY FROM STDIN` 导入事件后执行 `sql/recsys_analysis.sql`。把官方数据集解压到 `data/raw/recsys_2025/` 后执行：

```bash
python run.py --config config.yaml
# 需要改抽样比例时：python run.py --sample-modulus 128

# 编译零后端 Apache ECharts 静态交互门户（输出 portal/index.html）
python scripts/build_portal.py
```

`run.py` 用标准库 `logging` 输出 5 段进度，产物全写在 `reports/latest/`：`data_quality.json`、`ab_test_plan.json`、`growth_metrics.json`、`behavior_summary.json`、`sql_analysis.json`、`cart_association.json`、`customers.parquet`（脱敏）、`retention.parquet`、`behavior_paths.parquet`、`behavior_trend.parquet`、`events.parquet`、`snapshots.parquet` 和 `models/metrics.json`。

### 可选 AI 解读

把 [`.env.example`](.env.example) 复制成 `.env`，填好 `AI_API_KEY`、`AI_BASE_URL`、`AI_MODEL` 并把 `AI_ENABLED` 设成 `true`（也兼容 `OPENAI_*`，默认关掉思维链参数以适配 Qwen/DashScope）。没配或调用失败会自动退回本地摘要，预设问题只填入输入框，确认后再调用模型。

### Hive SQL 迁移包与 Linux 定时批处理

为验证离线数仓宽表迁移与定时批处理写法，仓库补充了两套可直接审查的辅助工程验证件（核心离线指标仍由 Python/PostgreSQL 管线复现，未接入线上生产调度）：

- **Hive SQL 迁移包（[`sql/hive/`](sql/hive/README.md)）**：
  - [`00_ddl_ods_dwd_ads.hql`](sql/hive/00_ddl_ods_dwd_ads.hql)：ODS/DIM/DWD/DWS/ADS 分层建表（`PARTITIONED BY (dt STRING)`、`CLUSTERED BY (user_id) INTO 64 BUCKETS`、`STORED AS ORC` + `SNAPPY` 压缩）。
  - [`01_funnel_and_weekly_trend.hql`](sql/hive/01_funnel_and_weekly_trend.hql)：使用 `from_unixtime` / `date_trunc` / `ROW_NUMBER()` / `LEAD()` 与 `dt` 分区裁剪迁移顺序漏斗、DAU、19 完整自然周趋势及排除同秒并发与 >24h 间隔的 Top-10 行为流转。
  - [`02_sliding_window_features.hql`](sql/hive/02_sliding_window_features.hql)：30 天滑窗 20 维特征聚合 + 2 个过渡周防泄漏隔离（显式标记 `2022-09-17` 41,683 快照与 `2022-10-08` 39,498 快照），含 `MAPJOIN` 维表广播与热点高频用户两阶段加盐防倾斜实现。
  - [`03_rfm_and_targeting_export.hql`](sql/hive/03_rfm_and_targeting_export.hql)：去重稳健 RFM 分群与 `sha2()` / `mask()` 脱敏触达名单导出（严禁投影明文 `user_id`）。
  - **本地集群实跑验证（4/4 PASS）**：全部 4 份 `.hql` 已在本地 Docker `hive-metastore`（`apache/hive:4.0.0`）+ `spark-thrift`（`apache/spark:3.5.6`）共享 `hive-warehouse` 卷环境下通过 Beeline 端到端实跑验证，并确认脱敏 `customer_id` 与触达优先级字段正确落盘。整体仍属离线批处理与本地集群实跑验证，未接入线上生产调度平台。
- **Linux 定时批处理（[`scripts/`](scripts/)）**：
  - [`scripts/run_batch_pipeline.sh`](scripts/run_batch_pipeline.sh)：LF 换行、`set -euo pipefail`、配置与原始数据前置检查、支持 `--dry-run` 安全校验模式、调用 `run.py` 并校验 `reports/latest/` 16 项关键产物非空、UTC 时间戳日志归档。
  - [`scripts/crontab.example`](scripts/crontab.example)：带 `flock` 防重入锁的每日/每周跑批与日志清理调度示例。

```bash
# 安全校验模式（仅校验配置、输入与待执行命令，不触发重型训练）
bash scripts/run_batch_pipeline.sh --config config.yaml --dry-run
```

### Lint 与测试

仓库配了 [`pyproject.toml`](pyproject.toml) 和 [`.github/workflows/ci.yml`](.github/workflows/ci.yml)，CI 在 Python 3.10 上启动 `postgres:16-alpine` service 容器并注入 `DATABASE_URL`，然后运行 Ruff 和 Pytest：

```bash
python -m ruff check .
python -m pytest -q
```

目前 42 项测试覆盖时间滑窗防泄漏、无标签打分契约、质量审计、PostgreSQL 漏斗与 `DATABASE_URL` 配置校验、流转口径排除同秒与超 24 小时间隔、完整自然周趋势截断、D7 加权与日均留存口径、价格桶原生缺失与早停隔离、聚类稳健 Logit 共线剔除/冗余处理与带截距 VIF、原生特征重要性、A/B 功效计算、全量同分层基准、AI 双前缀配置与回退、看板专项校验（4 页冒烟渲染、策略列 CSV 导出、数据质量与 A/B 规划卡片、最新披露校验），以及 Hive SQL 迁移规范、无非 Hive/历史驱动语法残留、脱敏导出校验和批处理脚本 LF/CLI 兼容性校验（`tests/test_hive_and_ops.py`）。

## 局限

- 数据来自 2022 年静态公开比赛日志的哈希抽样，价格只有匿名分位桶，算不出真实 GMV、客单价或毛利；仓库也不包含任何真实营销触达记录或成本回传数据。
- 测试集 `PR-AUC 0.0824`、`Lift@10% 6.69×` 等指标均为静态公开事件日志上的**离线排序表现**，而非因果转化提升（uplift）或线上运营收益；历史快照会多次扫到同一用户，离线排序和卡方检验都只反映相关性。
- 每组 `385,191` 人（合计 `770,382` 人）仅为 **A/B 样本量规划**测算，并未执行线上随机对照实验；真要上线触达策略，样本量要按 [`docs/ab_test_plan.md`](docs/ab_test_plan.md) 用去重合格用户的 ITT 购买率重算。
- 聚类稳健 Logit 已剔除完全共线项与冗余最高价格桶，最大 VIF 降至 `13.88`，但 `unique_items`、`add_to_cart_count` 等 6 个计数特征 VIF 仍在 `5.78`–`13.88` 之间，解读单变量系数方向时别太机械。
- Hive SQL 迁移包（本地 Docker Beeline 4/4 PASS）与 Linux 批处理脚本均为辅助离线工程验证，未接入线上生产调度平台。

## 目录结构

```text
├── config.yaml                  # 抽样模数、A/B 相对 MDE 配置
├── pyproject.toml               # 项目元信息、Ruff 与 Pytest 配置
├── .github/workflows/ci.yml     # GitHub Actions CI（postgres:16-alpine + Ruff + Pytest）
├── run.py                       # CLI 入口（--config / --sample-modulus）
├── portal/index.html            # Apache ECharts 静态交互门户（GitHub Pages 部署）
├── dashboard.py                 # 本地兼容保留，供回归测试
├── src/
│   ├── data/pipeline.py         # 事件契约、去重与质量报告
│   ├── features/windows.py      # 20 维特征、训练滑窗与打分快照
│   ├── models/train.py          # 逻辑回归(log1p) / LightGBM 训练与解释
│   ├── statistics/analysis.py   # 训练期卡方检验、聚类稳健 Logit 与 VIF
│   ├── experiments.py           # 两样本比例检验与 A/B 规划
│   ├── growth.py                # 主流程编排、RFM+KMeans 与触达矩阵
│   ├── sql_analysis.py          # PostgreSQL 漏斗、UV、DAU 与活跃分层（psycopg2 + COPY）
│   └── ai/                      # 双前缀 .env 配置与全局/单客解读
├── sql/
│   ├── recsys_analysis.sql      # PostgreSQL 顺序漏斗、DAU 与活跃分层 SQL
│   └── hive/                    # 离线验证 Hive SQL 迁移包（DDL/漏斗/滑窗/RFM 脱敏）
├── scripts/
│   ├── build_portal.py          # 静态交互门户编译脚本
│   ├── download_recsys.py       # 数据下载脚本
│   ├── run_batch_pipeline.sh    # Linux 批处理跑批脚本（支持 --dry-run）
│   └── crontab.example          # 每日/每周定时调度示例
├── notebooks/                   # RecSys 2025 分析与 RFM Notebook
├── docs/                        # 数据字典、A/B 方案与门户截图
├── tests/
│   ├── test_core.py             # 核心契约、PostgreSQL 与看板测试（34 项）
│   ├── test_pipeline_and_models.py  # 缺失值、早停、完整周与 RFM 测试（4 项）
│   └── test_hive_and_ops.py     # Hive SQL 迁移、驱动规范与批处理脚本校验（4 项）
```
