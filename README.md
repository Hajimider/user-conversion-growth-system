# 用户转化预测与智能运营决策系统

> 面向电商运营的离线用户增长分析与购买预测项目：从 Synerise RecSys 2025 零售行为日志出发，完成字段归一化与去重、SQLite 顺序漏斗统计、统计检验与逻辑回归 OR/VIF 诊断、未来 7 天购买倾向排序、RFM 用户分层和双模式 AI 运营解读。

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Pandas](https://img.shields.io/badge/Data-Pandas%20%7C%20PyArrow-150458?logo=pandas&logoColor=white)](requirements.txt)
[![Models](https://img.shields.io/badge/Models-Logistic%20%7C%20LightGBM-4F46E5)](requirements.txt)
[![App](https://img.shields.io/badge/App-Streamlit%20%7C%20Altair-2563EB?logo=streamlit&logoColor=white)](dashboard.py)
[![Tests](https://img.shields.io/badge/Pytest-17%20passed-2EA043?logo=pytest&logoColor=white)](tests/test_core.py)

## 项目简介

### 业务问题

电商运营不能只看“谁买过”，在触达预算有限的情况下需要回答四个实际问题：

1. 浏览、搜索、加购到购买的每一步流失在哪里，不同活跃层级用户的购买率差多少？
2. 哪些用户在未来 7 天更可能下单，按排序名单触达前 10% 能比随机触达集中多少？
3. 哪些行为特征在多变量控制下与购买相关，特征之间有没有共线性隐患？
4. 怎么把购买倾向分数和 RFM 历史分层结合，整理成可以直接筛选的运营人群名单？

### 当前主线的可核验结果

| 维度 | 结果 | 口径与证据 |
| --- | ---: | --- |
| 数据规模 | **1,186,904 条事件 / 146,255 位用户** | Synerise RecSys Challenge 2025；对 `client_id` 做固定哈希取模抽样，保留抽中用户全部事件 |
| 时间范围 | **2022-06-23 至 2022-11-09 UTC** | 由 Parquet 文件时间戳核验 |
| 用户快照 | **600,246 条** | 30 天观察窗、7 天预测窗，按 7 天滚动生成 |
| 测试集 | **120,659 条快照** | 按 cutoff 升序切分，训练/验证/测试间设 7 天隔离窗口（Embargo），基准购买率 `0.426%` |
| 购买排序 | **Precision@10% 2.88% / Recall@10% 67.51% / Lift@10% 6.75×** | 选定 LightGBM（验证 PR-AUC `0.0628`，测试 PR-AUC `0.0521`，测试 ROC-AUC `0.8564`） |
| 顺序漏斗 | **144,244 → 9,792 → 3,747 → 1,340** | SQLite 统计按 `浏览 → 搜索 → 加购 → 购买` 顺序到达的用户数 |

> **结果边界：** 以上为历史样本上的观察性离线结果。`Precision@10%`、`Recall@10%` 和 `Lift@10%` 衡量排序富集程度，不代表线上转化提升或因果增量；验证实际触达收益需要执行随机对照实验。

## 看板页面展示

看板基于 Streamlit + Altair 构建，共 4 个页面：项目总览、行为与留存、建模与解释、用户运营与 AI。

<table>
  <tr>
    <td width="100%" valign="top">
      <img src="docs/images/dashboard_overview.png" alt="项目总览：核心 KPI、分析流程、SQLite 顺序转化漏斗与 RFM 分层" width="100%" style="height: auto;" />
      <p align="center"><b>项目总览</b><br>汇总样本规模与核心排序指标，左侧按 浏览 → 搜索 → 加购 → 购买 业务顺序展示 SQLite 漏斗，右侧按人数降序展示 RFM 分层分布。</p>
    </td>
  </tr>
  <tr>
    <td width="100%" valign="top">
      <img src="docs/images/dashboard_behavior.png" alt="行为与留存：高意向周度趋势、活跃分层购买率、行为流转与 D7 留存" width="100%" style="height: auto;" />
      <p align="center"><b>行为与留存</b><br>分开展示高意向周趋势与全量日趋势，避免浏览量级盖过其他事件；下方呈现活跃层级购买率与卡方检验、相邻行为流转路径，以及剔除末尾 7 天右删失队列后的 D7 活跃留存曲线。</p>
    </td>
  </tr>
  <tr>
    <td width="100%" valign="top">
      <img src="docs/images/dashboard_modeling.png" alt="建模与解释：模型对比、校准可靠性、测试期时间稳定性、LightGBM 特征重要性与 OR/VIF" width="100%" style="height: auto;" />
      <p align="center"><b>建模与解释</b><br>上半部分是时间隔离快照切分、逻辑回归与 LightGBM 对比、带 y=x 参考线的测试集十分位校准可靠性曲线和测试期 7 天分段稳定性；下半部分左侧是 LightGBM 特征重要性 Top-12（分裂增益占比），右侧是标出共线边界的逻辑回归调整后 OR 与带截距项 VIF 表。</p>
    </td>
  </tr>
  <tr>
    <td width="100%" valign="top">
      <img src="docs/images/dashboard_operations_ai.png" alt="用户运营与 AI：人群分布、高意向名单、单客画像与双模式 AI 助手" width="100%" style="height: auto;" />
      <p align="center"><b>用户运营与 AI</b><br>支持按 RFM 分层、触达优先级和客户编号筛选高意向名单，查看单客行为画像，并用双模式 AI 助手做全局策略问答或单客解读。</p>
    </td>
  </tr>
</table>

## 技术栈

| 层级 | 实际使用 |
| --- | --- |
| 数据读取与处理 | Python、Pandas、NumPy、PyArrow、Parquet、固定哈希抽样、去重与字段映射 |
| 统计与 SQL 分析 | SQLite 窗口与 CTE 查询、SciPy 卡方检验、statsmodels Logit OR 与带截距项 VIF |
| 特征工程 | 30 天行为聚合、近 7 天窗口行为、活跃天数、去重商品数、时间新鲜度、转化比例、RFM 代理特征与 KMeans 分群 |
| 机器学习与解释 | scikit-learn LogisticRegression、LightGBM、原生特征重要性（分裂增益占比）、十分位校准与测试期 7 天分段稳定性 |
| 看板与 AI 辅助 | Streamlit + Altair 4 页交互看板、双前缀 `.env` 兼容的 OpenAI 接口与本地摘要回退 |

## 系统架构

```mermaid
flowchart LR
    A[RecSys 2025 Parquet] --> B[字段映射与去重]
    B --> C[SQLite 漏斗与活跃分层]
    B --> D[30 天滑窗特征与 7 天标签]
    B --> E[RFM 代理分层]
    D --> F[Logistic 基线]
    D --> G[LightGBM]
    F --> H[验证集 PR-AUC 选模]
    G --> H
    H --> I[测试集排序评估与特征重要性]
    E --> J[运营人群与触达优先级]
    I --> J
    C --> K[Streamlit + Altair 4 页看板]
    J --> K
    I --> L[全局/单客 AI 运营解读]
```

**代码入口**：主流程在 [`run.py`](run.py)；增长分析与 RFM 分层见 [`src/growth.py`](src/growth.py)；时间滑窗见 [`src/features/windows.py`](src/features/windows.py)；模型训练与解释见 [`src/models/train.py`](src/models/train.py)；统计检验与 VIF 见 [`src/statistics/analysis.py`](src/statistics/analysis.py)；SQL 分析见 [`src/sql_analysis.py`](src/sql_analysis.py) 与 [`sql/recsys_analysis.sql`](sql/recsys_analysis.sql)。

## 数据处理与特征工程

### 数据来源与事件契约

主线使用 Synerise RecSys Challenge 2025 官方预处理数据集：

```text
data/raw/recsys_2025/
├── product_properties.parquet
└── input/
    ├── add_to_cart.parquet
    ├── page_visit.parquet
    ├── product_buy.parquet
    ├── remove_from_cart.parquet
    └── search_query.parquet
```

内部统一映射为 `user_id`、`timestamp`、`event_type`（`view` / `search` / `add_to_cart` / `remove_from_cart` / `purchase`）与 `item_id`；`page_visit` 和 `search_query` 保留 `item_id` 为空，不伪造商品编号。

### 快照、标签与时间切分

```mermaid
flowchart LR
    A[历史事件流] --> B[预测时点 cutoff]
    B --> C[过去 30 天观察窗口]
    B --> D[未来 7 天标签窗口]
    C --> E[17 维行为特征]
    D --> F[label: 是否购买]
    E --> G[按 cutoff 排序]
    F --> G
    G --> H[训练集 317,303]
    G --> I[验证集 81,103]
    G --> J[测试集 120,659]
```

- `build_snapshot_dataset()` 只统计 `timestamp <= cutoff` 的历史行为，标签只看 `(cutoff, cutoff + 7 天]` 内是否发生 `purchase`。
- `time_split()` 按 `cutoff` 升序切分，并在训练、验证、测试之间设置 7 天隔离窗口（Embargo），保证前一阶段的标签窗口完全结束后再开始下一阶段，避免未来信息泄漏。

### 特征设计

转化模型使用 `conversion_features_v2` 的 17 个特征：

| 特征组 | 具体特征 | 用途 |
| --- | --- | --- |
| 行为计数 | `view/search/add_to_cart/remove_from_cart/purchase_count` | 衡量 30 天行为强度与漏斗位置 |
| 活跃与覆盖 | `active_days`、`unique_items` | 区分持续活跃与单次访问 |
| 新鲜度 | `days_since_last_event` | 反映距最近一次交互的天数 |
| 近 7 天 | 5 类 `recent_7d_*` 计数、`recent_7d_activity_ratio` | 捕捉近期活跃变化 |
| 行为效率 | `cart_to_view_ratio`、`purchase_to_view_ratio`、`net_add_to_cart` | 表达从浏览到加购/购买的转化效率 |

## 用户行为分析与统计建模

- **SQLite 漏斗与活跃分层**：[`sql/recsys_analysis.sql`](sql/recsys_analysis.sql) 统计按顺序到达的用户数（浏览 144,244 → 搜索 9,792 → 加购 3,747 → 购买 1,340）。按事件量三分位划分活跃度时，高活跃组购买率为 **8.33%**，低活跃组为 **2.06%**，中活跃组为 **1.62%**。
- **D7 留存与 RFM 分层**：按首次活跃日跟踪 7 日活跃留存，剔除末尾 7 天尚不足完整观察窗的右删失队列（133 个队列，平均 D7 留存率 2.2%）。未购买用户按行为分为「浅层浏览访客」（35,379 人）、「高意向加购待转化」（2,691 人）等，已购买用户由训练期拟合的 KMeans 分为「高频复购」（67 人）、「稳健回购」（763 人）和「待唤醒」（782 人），再结合购买倾向分为「优先触达 / 持续观察 / 低频培育」（4,066 / 16,325 / 20,304 人）。
- **统计关联与 VIF 诊断**：用卡方检验比较有加购与无加购快照的购买率差异（2.18% vs 0.20%，`χ² = 5213.02`，`p < 1e-300`）；用 `statsmodels.Logit` 输出调整后 OR 与 95% 区间，并在含截距项的设计矩阵（`sm.add_constant`）上计算 VIF。由于 `净加购次数 = 加购次数 − 移出购物车次数` 构成线性组合，这 3 项 VIF 为 ∞，单变量 OR 区间发散（看板中标为“共线不稳”）；其余 14 个特征 VIF 均不超过 5.43。

## 购买倾向预测与模型评估

### 模型对比

| 模型 | 验证 ROC-AUC | 验证 PR-AUC | 测试 ROC-AUC | 测试 PR-AUC | 测试 Precision@10% | 测试 Recall@10% | 测试 Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 逻辑回归 | 0.8325 | 0.0573 | 0.8225 | **0.0649** | 2.65% | 62.26% | **0.00427** |
| **LightGBM（选定）** | **0.8787** | **0.0628** | **0.8564** | 0.0521 | **2.88%** | **67.51%** | 0.00463 |

选模规则是按验证集 PR-AUC 比较。LightGBM 在验证集 PR-AUC（0.0628 vs 0.0573）、测试集 ROC-AUC（0.8564 vs 0.8225）和 Top-10% 排序指标（精确率 2.88%、召回率 67.51%、Lift@10% **6.75×**）上高于逻辑回归；不过逻辑回归在测试集整体 PR-AUC（0.0649 vs 0.0521）和 Brier 分数（0.00427 vs 0.00463）上表现更好，说明树模型在头部排序上占优，而概率校准和全量排序仍有改进空间。

测试期按 7 天切片观察稳定性（仅作报告，不参与选模）：`2022-10-15`、`10-22`、`10-29` 三个窗口（看板按 7 天取整显示为 `10-13`、`10-20`、`10-27`）中，LightGBM 的 PR-AUC 在 `0.0512` 至 `0.0583` 之间，ROC-AUC 在 `0.8508` 至 `0.8635` 之间。

树模型解释采用 LightGBM 原生特征重要性（分裂增益占比），与右侧逻辑回归调整后 OR 和 VIF 并列对照。排名前五的特征是：

1. 距最近交互天数（`17.1%`）
2. 购买/浏览比率（`17.1%`）
3. 近 30 日加购次数（`12.0%`）
4. 近 30 日去重商品数（`11.2%`）
5. 近 30 日浏览次数（`8.4%`）

## 项目运行与复现

### 1. 安装依赖

```bash
python -m pip install -r requirements.txt
```

### 2. 运行主流程与启动看板

解压官方数据集至 `data/raw/recsys_2025/` 后，在根目录执行：

```bash
python run.py
python -m streamlit run dashboard.py
```

结果输出至 `reports/latest/`，包含 `growth_metrics.json`、`behavior_summary.json`、`sql_analysis.json`、`cart_association.json`、`customers.parquet`、`retention.parquet`、`behavior_paths.parquet`、`behavior_trend.parquet` 与 `models/metrics.json`。

### 3. 可选 AI 运营解读

复制 [`.env.example`](.env.example) 为本机 `.env`，填写 `AI_API_KEY`、`AI_BASE_URL`、`AI_MODEL` 并将 `AI_ENABLED` 设为 `true`（同时兼容 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL` 兜底，默认关闭思维链参数兼容 Qwen/DashScope 接口）。未启用或接口异常时，看板自动退回本地结构化摘要，且不把 `.env` 提交到版本库。

### 4. Notebook 与单元测试

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_recsys_conversion_and_rfm.ipynb
python -m ruff check .
python -m pytest -q
```

17 项自动化测试覆盖时间滑窗防泄漏、SQLite 顺序漏斗、带截距项 VIF、RFM 与预测字段、原生特征重要性（LightGBM、逻辑回归与直方图提升树）、AI 双前缀配置与降级，以及 4 页看板渲染。

## 局限性

- 样本来自 2022 年公开比赛日志的固定哈希抽样，商品价格为匿名分位桶，不能换算成真实成交额或毛利。
- 同一用户在不同预测时点会生成多个快照，离线排序表现不等同线上转化增量，实际触达需按 [`docs/ab_test_plan.md`](docs/ab_test_plan.md) 设计随机对照实验验证。

## 项目结构

```text
├── run.py                  # 主流程入口（输出至 reports/latest/）
├── dashboard.py            # 4 页 Streamlit + Altair 运营看板
├── src/
│   ├── data/pipeline.py    # 统一事件契约与 Parquet 抽样加载
│   ├── features/windows.py # 30 天观察窗口、7 天标签与防泄漏切分
│   ├── models/train.py     # 逻辑回归 / LightGBM 训练、评估与原生特征重要性
│   ├── statistics/         # 卡方检验、Logit OR 与带截距项 VIF
│   ├── growth.py           # 漏斗、D7 留存、RFM+KMeans 分层与报告汇总
│   ├── sql_analysis.py     # SQLite 漏斗与活跃度查询执行器
│   └── ai/                 # config.py 双前缀配置与 assistant.py 全局/单客 AI 助手
├── sql/recsys_analysis.sql # RecSys 2025 顺序漏斗与活跃分层 SQL
├── notebooks/              # RecSys 2025 分析与 RFM 建模 Notebook（含运行输出）
├── docs/                   # 数据字典、线上 A/B 实验方案与 4 页看板截图
└── tests/test_core.py      # 17 项核心防泄漏、SQLite、VIF、AI 与看板测试
```
