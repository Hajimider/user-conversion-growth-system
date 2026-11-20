# 栖点 · 用户行为分析与智能增长推荐系统

> 面向电商运营的**离线用户增长决策系统**：从零售行为日志出发，完成数据质量核验、用户行为分析、统计建模、未来 7 天购买倾向排序、用户分层、商品推荐和证据约束的运营摘要。
>
> 这是一个应用统计与数据挖掘结合的可复现项目，不是单纯的 Streamlit 可视化 Demo：看板只是结果呈现层，核心产物是可追溯的数据契约、时间窗口特征、模型评估、推荐对照和实验边界。

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Data-Pandas%20%7C%20PyArrow-150458?logo=pandas)](https://pandas.pydata.org/)
[![Models](https://img.shields.io/badge/Models-Logistic%20%7C%20LightGBM-2f6f4e)](https://lightgbm.readthedocs.io/)
[![App](https://img.shields.io/badge/App-Streamlit%20%7C%20FastAPI-ff4b4b?logo=streamlit)](https://streamlit.io/)

## 项目简介与核心亮点

### 业务问题

电商运营不能只回答“谁买过”，还需要在有限触达预算下回答：

1. 哪些用户在未来 7 天更可能购买，应该优先进入触达名单？
2. 浏览、搜索、加购、移出购物车和购买之间的行为路径有什么差异？
3. 用户应该如何分层，推荐结果来自什么证据？
4. 离线排序和推荐结果是否稳定，是否真的优于简单基线？

### 当前主线的可核验结果

| 维度 | 结果 | 口径与证据 |
| --- | ---: | --- |
| 数据规模 | **2,381,281 条事件 / 292,392 位用户** | Synerise RecSys Challenge 2025；对 `client_id` 做固定哈希取模 64，保留抽中用户全部事件 |
| 时间范围 | **2022-06-23 至 2022-11-09 UTC** | 由 Parquet 文件元数据核验；属于历史公开数据 |
| 用户快照 | **1,202,608 条** | 30 天观察窗口、7 天预测窗口、按 7 天滚动生成 |
| 测试集 | **241,300 条快照** | 按时间切分，用户可能在多个预测时点重复出现 |
| 购买排序 | **PR-AUC 0.0735 / Precision@10% 3.06% / Recall@10% 70.31% / Lift@10% 7.03×** | 选中 LightGBM；测试集基准购买率 0.436% |
| 推荐对照 | **ItemCF Recall@10：0%–0.32%** | 3 个历史留出窗口；与热门商品基线持平或低于基线 |

> **结果边界：** 以上是历史样本上的观察性离线结果。`Precision@10%`、`Recall@10%` 和 `Lift@10%` 描述排序质量，不代表线上转化提升、因果增量或真实收入增长；要证明业务价值，仍需在同期客户池上执行随机实验。

### 项目亮点

- **行为分析 + 统计建模：** 事件漏斗、趋势、活跃度分组、留存和行为路径；补充卡方关联检验、差异置信区间、Logistic/GLM 优势比及 VIF 诊断。
- **面向不平衡转化的模型评估：** 逻辑回归作为可解释基线，LightGBM 作为非线性模型；按验证集 PR-AUC 选模，测试集同时报告 PR-AUC、Top-K、Brier、Log Loss 和按时间稳定性。
- **时间因果顺序约束：** 每个快照只使用截止时点之前的行为，标签只看之后 7 天；训练、验证、测试之间隔离标签窗口，降低未来信息泄漏风险。
- **用户分层到运营名单：** RFM 代理特征 + 训练期 KMeans 分层，结合购买倾向形成“优先触达 / 持续观察 / 低频培育”名单。
- **推荐结果不回避失败：** ItemCF 仅使用加购/购买共现，冷启动组当前没有召回；看板用热门商品补位，但评估仍单独展示纯 ItemCF，避免把补位结果包装成个性化收益。
- **证据约束的 AI 应用：** 本地先生成结构化证据和运营简报；外部兼容 API 只作为可选摘要层，默认不需要密钥，且对返回数字与因果边界进行核验。

## 技术栈

| 层级 | 实际使用 |
| --- | --- |
| 数据读取与处理 | Python、Pandas、NumPy、PyArrow、Parquet、固定哈希抽样、规范化字段映射、完全重复事件去重 |
| 统计分析 | SciPy、statsmodels；比例/卡方检验、95% 置信区间、Logistic/二项 GLM、优势比、VIF、校准指标 |
| 特征工程 | 30 天窗口聚合、近 7 天行为、活跃天数、去重商品数、时间新鲜度、行为比例、净加购、RFM 代理特征 |
| 机器学习 | scikit-learn LogisticRegression、LightGBM；不可加载 LightGBM 时回退 HistGradientBoosting |
| 解释与评估 | SHAP；不可用时置换重要性回退；PR-AUC、ROC-AUC、Precision@K、Recall@K、Lift@K、Brier、Log Loss |
| 推荐与展示 | ItemCF、热门商品基线、Streamlit、FastAPI、Altair |
| 工程与质量 | `joblib` 模型产物、JSON 证据报告、pytest 回归测试、SQLite/SQL 对照分析 |

## 业务问题与解决方案

| 业务问题 | 数据挖掘方案 | 输出 |
| --- | --- | --- |
| 行为日志字段、日期和重复是否可靠？ | 建立统一事件契约；映射 `client_id/timestamp/sku` 等字段；记录 manifest、质量报告和去重前后行数 | `data_quality.json`、`recsys_manifest.json` |
| 如何识别用户行为阶段？ | 事件漏斗、周趋势、相邻事件路径、活跃度分组、月度 cohort 留存 | `behavior_trend.parquet`、`behavior_paths.parquet`、`retention.parquet` |
| 如何在预算约束下找到高意向用户？ | 30 天观察特征预测未来 7 天购买，输出用户概率排序和 Top-K 名单 | `customers.parquet`、模型 `metrics.json` |
| 如何避免把相关性写成因果？ | 统计模型输出关联结果和置信区间；离线评估与 A/B 方案分离；报告明确实验尚未执行 | `evidence.json`、[`docs/ab_test_plan.md`](docs/ab_test_plan.md) |
| 推荐是否优于简单热门基线？ | 加购/购买共现 ItemCF，按历史留出窗口、冷启动/已活跃分组与热门基线对照 | `growth_metrics.json` 中的 `recommendations` |

## 系统架构

```mermaid
flowchart LR
    A[RecSys 2025 Parquet] --> B[字段映射与数据契约]
    B --> C[抽样 / 时间过滤 / 完全重复去重]
    C --> D[统一事件表]
    D --> E[行为分析与统计检验]
    D --> F[30 天快照特征]
    F --> G[Logistic 基线]
    F --> H[LightGBM / HGB 回退]
    G --> I[验证集 PR-AUC 选模]
    H --> I
    I --> J[测试集与稳定性评估]
    D --> K[RFM 代理分层]
    D --> L[ItemCF + 热门商品基线]
    J --> M[客户画像与优先级]
    K --> M
    L --> N[推荐明细与理由]
    M --> O[Streamlit 看板]
    N --> O
    J --> P[结构化证据]
    P --> Q[本地简报 / 可选外部 AI]
    M --> R[FastAPI 用户画像接口]
```

**代码入口：** 数据处理与增长流程见 [`src/growth.py`](src/growth.py)；窗口特征和时间切分见 [`src/features/windows.py`](src/features/windows.py)；模型训练见 [`src/models/train.py`](src/models/train.py)；统计分析见 [`src/statistics/analysis.py`](src/statistics/analysis.py)。

## 数据处理与特征工程

### 数据来源与事件契约

主线使用 Synerise RecSys Challenge 2025 官方预处理数据，数据目录为：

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

项目内部统一为：

| 内部字段 | 含义 |
| --- | --- |
| `user_id` | 原始 `client_id` |
| `timestamp` | UTC 事件时间 |
| `event_type` | `view`、`search`、`add_to_cart`、`remove_from_cart`、`purchase` |
| `item_id` | 商品事件的 `sku`；`page_visit` 和 `search_query` 不强行伪造商品 ID |

主线加载器按 `client_id` 做确定性哈希取模抽样，每类事件分批读取；训练前按 `user_id/timestamp/event_type/item_id/session_id` 去除完全重复记录。真实数据的来源、文件哈希、字段、行数和日期范围见 [`docs/recsys_2025_verification.md`](docs/recsys_2025_verification.md) 与产物 [`reports/evaluation/recsys_subset/recsys_manifest.json`](reports/evaluation/recsys_subset/recsys_manifest.json)。

### 快照、标签与时间切分

```mermaid
flowchart LR
    A[历史事件流] --> B[预测时点 cutoff]
    B --> C[过去 30 天观察窗口]
    B --> D[未来 7 天标签窗口]
    C --> E[用户行为特征]
    D --> F[label: 是否发生 purchase]
    E --> G[按 cutoff 排序]
    F --> G
    G --> H[训练集]
    G --> I[验证集]
    G --> J[测试集]
    H -. 标签窗口结束早于验证起点 .-> I
    I -. 标签窗口结束早于测试起点 .-> J
```

- `build_snapshot_dataset()` 只聚合 `timestamp <= cutoff` 的历史事件，标签是 `(cutoff, cutoff + 7 天]` 是否出现购买。
- 快照每 7 天生成一次；`time_split()` 按 cutoff 排序，并确保前一集合的标签窗口不跨入后一集合。
- 当前主线产物中：训练集 636,596 条、验证集 162,286 条、测试集 241,300 条。
- 需要注意：同一用户可能在不同 cutoff 生成多个快照，因此测试行数不是去重客户数。

### 特征设计

当前转化模型使用 `conversion_features_v2` 的 17 个特征：

| 特征组 | 具体特征 | 目的 |
| --- | --- | --- |
| 行为计数 | `view/search/add_to_cart/remove_from_cart/purchase_count` | 衡量 30 天行为强度与漏斗位置 |
| 活跃与覆盖 | `active_days`、`unique_items` | 区分持续活跃、探索范围与单次访问 |
| 新鲜度 | `days_since_last_event` | 反映最近一次行为距离预测时点的时间 |
| 近 7 天 | 5 类 `recent_7d_*` 计数、`recent_7d_activity_ratio` | 捕捉近期行为变化，避免只看累计量 |
| 行为效率 | `cart_to_view_ratio`、`purchase_to_view_ratio`、`net_add_to_cart` | 表达从浏览到加购/购买的相对转化与购物车净变化 |

RFM 代理分层额外使用最近购买时间、近 30 天购买频次和匿名价格分位桶；价格字段是匿名桶，不能解释为实际金额或收入。

## 用户行为分析与统计建模

增长报告会缓存以下分析结果：

- **漏斗与趋势：** 浏览、搜索、加购、移出购物车、购买的事件量与周活跃用户趋势。
- **行为路径：** 对用户按时间排序，统计相邻事件路径；可在看板中切换是否计入同类连续事件。
- **留存：** 按首次活动月份构建 cohort，输出月度留存率；结果是历史行为描述，不是留存策略的因果评估。
- **用户分层：** 未购买用户按浏览/加购行为区分；有购买历史用户使用训练期拟合的标准化 KMeans 三类画像，再映射为“高频复购 / 稳健回购 / 待唤醒”。
- **统计关联：** 通过加购与后续购买的比例/卡方比较，给出差异和 95% 置信区间；通过 statsmodels Logit，必要时回退二项 GLM，输出系数、Odds Ratio、95% OR 区间、校准和 VIF。

> **统计解释边界：** Odds Ratio 表示在当前观察性样本和控制特征下的调整关联，不是“某个行为导致购买”的因果效应。共线性、重复快照、历史选择偏差和未观测混杂都需要在面试中主动说明。

## 购买倾向预测与模型评估

### 训练流程

```mermaid
flowchart TD
    A[30 天特征 + 7 天 purchase 标签] --> B[时间切分]
    B --> C[LogisticRegression + 标准化]
    B --> D[LightGBM]
    D -. LightGBM 不可用 .-> E[HistGradientBoosting 回退]
    C --> F[滚动验证 / 验证集比较]
    D --> F
    E --> F
    F --> G[按验证集 PR-AUC 选模]
    G --> H[最终测试集: PR-AUC / Top-K / 校准]
    H --> I[按日期稳定性]
    H --> J[SHAP 全局重要性]
    H --> K[离线优先触达名单]
```

### 模型对比

| 模型 | 验证 PR-AUC | 测试 PR-AUC | 测试 Precision@10% | 测试 Recall@10% | 测试 Brier | 选模角色 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 逻辑回归 | 0.0634 | 0.0697 | 2.74% | 62.99% | 0.00434 | 可解释基线 |
| LightGBM | **0.0655** | **0.0735** | **3.06%** | **70.31%** | **0.00428** | 按验证 PR-AUC 选中 |

滚动验证的 3 个开发窗口中，LightGBM 的 PR-AUC 分别为 0.0521、0.0607、0.0793；逻辑回归分别为 0.0509、0.0606、0.0703。测试集按 3 个日期窗口拆分后，LightGBM PR-AUC 为 0.0667–0.0842，Recall@10% 为 69.25%–71.60%，说明当前样本内排序表现存在时间波动，但没有只报告单一聚合数字。

### 为什么使用这些指标

| 指标 | 在本项目中的含义 |
| --- | --- |
| **PR-AUC** | 购买正类稀少时，比 ROC-AUC 更关注正类排序质量；适合衡量“高意向用户是否被排到前面”。 |
| **Precision@10%** | 只能触达前 10% 用户时，其中实际购买快照的比例；对应触达名单的资源利用效率。 |
| **Recall@10%** | 前 10% 名单覆盖全部购买快照的比例；对应有限预算下能覆盖多少潜在购买。 |
| **Lift@10%** | `Precision@10% / 测试集基准购买率`；本项目为 7.03×，表示相对随机排序的历史排序富集，不是增量收益。 |
| **Brier / Log Loss** | 评价概率误差和概率预测质量，避免只追求排序而忽视分数是否可用于分层。 |
| **按时间稳定性** | 检查模型是否依赖某一个时间段；当前产物按测试 cutoff 输出分段 PR-AUC、Top-K 和 Brier。 |

### 模型解释

当前选中模型的 SHAP 全局重要性靠前特征为：`active_days`、`unique_items`、`days_since_last_event`、`purchase_count`、`view_count`。这只能说明模型在当前样本中使用了哪些变量来排序，不等于行为的因果重要性；当前项目没有把单用户 SHAP 解释包装为个体因果结论。

## 商品推荐与实验对照

### 推荐逻辑

- 只从历史 `add_to_cart` 与 `purchase` 中构建商品共现，不将不带 SKU 的 `page_visit` 冒充商品浏览。
- 对每个用户保留最近最多 40 个历史商品，使用共现相似度进行 ItemCF 排序。
- 用户没有可用共现候选时，使用热门商品补位；每条推荐保留“ItemCF 共现”或“热门商品补位”的理由。
- 评估按 3 个历史 cutoff 留出窗口，并拆分冷启动/已活跃用户；未来未出现在当前商品目录的商品计为 miss。

### 当前结果与诚实解读

| 留出窗口 | 纯 ItemCF Recall@10 | 热门基线 Recall@10 | 结论 |
| --- | ---: | ---: | --- |
| 2022-10-15 | 0.319% | 0.319% | 持平 |
| 2022-10-22 | 0.000% | 0.282% | 低于基线 |
| 2022-10-29 | 0.197% | 0.197% | 持平 |

- 冷启动组在 3 个窗口的纯 ItemCF 召回均为 0%；已活跃组为 0%–0.37%。
- 推荐覆盖率达到 100% 是因为热门商品会补位，不代表个性化候选覆盖率或命中率高。
- 这个结果暴露了当前方案对稀疏共现、冷启动和匿名商品目录的局限；后续若要增强，应优先补充更严格的候选召回、商品内容/类别特征、时间衰减和独立线上实验，而不是只增加推荐理由文案。

项目提供 [`docs/ab_test_plan.md`](docs/ab_test_plan.md) 作为待执行设计：以客户为随机化单位，固定处理/对照触达预算，按 ITT 口径统计点击响应，并监控覆盖率、重复触达率、投诉/退订率。当前没有真实线上 A/B 结果，也不能从离线 Lift 推出因果提升。

## AI 智能增长应用

AI 层的职责是把**已经核验的证据**转成运营可读的摘要，而不是替代数据处理或模型评估：

1. 从 `growth_metrics.json`、用户画像和推荐理由构造结构化证据。
2. 默认使用本地规则生成摘要；启用外部兼容 API 后，才发送脱敏后的结构化画像/汇总证据。
3. 对返回内容中的关键指标进行数字核验，并保留“离线观察结果 / 待实验验证”的因果边界。
4. API 或模型不可用时，保留本地推荐证据，不影响主流程和看板浏览。

可选配置见 [`.env.example`](.env.example)。默认 `AI_ENABLED=false`，不要把真实密钥提交到版本库。

## 项目运行与复现

### 1. 安装依赖

项目已在 Python 3.10 环境验证；建议在 PyCharm 或 VS Code 中选择同一项目解释器。

```bash
python -m pip install -r requirements.txt
```

### 2. 无数据下载：合成数据演示

用于验证特征、训练、评估、证据报告和历史看板路径；**合成数据不作为真实业务结果**。

```bash
python run_demo.py
python run_dashboard.py --legacy
```

运行后在看板侧边栏选择“合成数据演示”。

### 3. 主线：RecSys 真实数据增长流程

从 [官方数据页](https://recsys.synerise.com/data-set) 下载预处理包并解压到上面的目录结构。原始数据默认不应提交到公开仓库；数据使用需遵守官方下载页和赛事条款。

```bash
python run_growth.py
python run_dashboard.py
```

`run_growth.py` 会分批读取事件、生成 30 天快照、训练模型、生成画像/分层/推荐和行为分析缓存，结果写入：

```text
reports/evaluation/growth/
├── growth_metrics.json
├── models/metrics.json
├── models/logistic.joblib
├── models/tree.joblib
├── customers.parquet
├── recommendations.parquet
├── events.parquet
├── behavior_trend.parquet
├── behavior_paths.parquet
└── retention.parquet
```

若只想复核当前已生成的指标，优先读取 `growth_metrics.json` 和 `models/metrics.json`，不要从看板截图手工抄数。

### 4. API 入口

先完成主线增长流程，再启动用户画像接口：

```bash
python -m uvicorn app.api:app --reload
```

主要接口为 `GET /growth/users/{customer_id}`；返回离线购买倾向、分层、购买历史代理特征、推荐明细和解释边界。

### 5. 回归测试与 SQL 对照

```bash
python -m pytest -q
python scripts/run_sql_analysis.py
```

测试覆盖数据契约、时间边界、未来信息隔离、特征窗口、模型训练/评估、推荐过滤、API 输入校验和 AI 证据核验。SQL 对照入口面向历史 Amex 数据，用于核对曝光、点击、去重和趋势结果。

## 实验结果与局限性

### 已完成且可复核

- 真实 RecSys 数据的字段、日期范围、文件哈希和使用边界有记录。
- 固定哈希抽样、完整用户事件保留、统一事件契约和完全重复去重可由代码与测试复核。
- 30 天观察 / 7 天标签 / 时间切分 / 标签窗口隔离可由 `tests/test_pipeline.py` 和 `tests/test_growth.py` 复核。
- 逻辑回归与 LightGBM 的验证/测试对比、滚动验证、Top-K、概率误差、按时间稳定性和 SHAP 全局重要性已写入 JSON 产物。
- 推荐已单独对照热门基线，并保留 ItemCF 较弱、冷启动为 0 的负向结果。
- Streamlit 看板、FastAPI 用户画像接口、离线运营摘要和 pytest 回归路径已实现。

### 仍然存在的限制

1. **数据时效性：** 主数据事件发生于 2022 年，不应包装为近期线上业务数据。
2. **抽样外推性：** 当前主线是全事件用户池上的固定哈希 1/64 抽样，不等于全量业务效果。
3. **标签与样本相关性：** 同一用户可以生成多个快照；离线购买倾向是观察性排序，不是 uplift 或因果模型。
4. **推荐召回较弱：** 当前 ItemCF 对冷启动无召回，在一个窗口低于热门基线；尚无线上推荐点击/购买实验。
5. **商品语义有限：** `page_visit` 没有 SKU；商品、类别和价格是匿名字段，价格为分位桶，不支持收入分析。
6. **运营快照与测试期重合：** 当前最新画像快照与测试期存在重合，适合展示和复核，不应当当作额外独立测试集。
7. **实验尚未执行：** [`docs/ab_test_plan.md`](docs/ab_test_plan.md) 是实验设计，不是线上 A/B 结果；正式实验需要同期完整客户池、随机化、样本量和 ITT 分析。
8. **发布治理：** 当前项目根目录没有 `LICENSE` 文件；代码公开发布前需要明确代码许可证，并继续遵守数据下载页和竞赛条款。不要把官方仓库的 MIT 代码许可推断成数据集许可。

## 项目结构与证据索引

```text
src/data/          数据读取、字段规范化、质量报告、数据 manifest
src/features/      30 天快照、7 天标签、时间切分
src/statistics/    行为统计、比例/卡方分析、Logistic/GLM、VIF
src/models/        基线/树模型训练、评估、校准、SHAP/置换重要性
src/ai/            结构化证据、本地简报、可选外部 AI 与数字核验
app/               Streamlit 看板与 FastAPI 接口
scripts/           训练、SQL 对照、数据下载辅助入口
reports/           JSON/Parquet/模型/图表等离线证据产物
tests/             数据、时间窗口、训练、推荐、API 和 AI 回归测试
docs/              数据字典、数据核验、A/B 设计和简历表述
```

| 复核问题 | 首选文件 |
| --- | --- |
| 数据从哪里来、日期和许可是什么？ | [`docs/recsys_2025_verification.md`](docs/recsys_2025_verification.md)、[`data/raw/README.md`](data/raw/README.md) |
| 指标到底怎么计算？ | [`src/models/train.py`](src/models/train.py)、[`reports/evaluation/growth/models/metrics.json`](reports/evaluation/growth/models/metrics.json) |
| 30 天/7 天窗口是否正确？ | [`src/features/windows.py`](src/features/windows.py)、[`tests/test_pipeline.py`](tests/test_pipeline.py) |
| 推荐是否优于基线？ | [`src/growth.py`](src/growth.py)、[`reports/evaluation/growth/growth_metrics.json`](reports/evaluation/growth/growth_metrics.json) |
| AI 是否会编造指标或因果结论？ | [`src/ai/assistant.py`](src/ai/assistant.py)、[`tests/test_ai_config.py`](tests/test_ai_config.py)、[`tests/test_growth.py`](tests/test_growth.py) |

## 历史对照入口：优惠点击响应预测

项目保留一条独立的 American Express Campus Challenge 历史流程，用于展示另一种“曝光 → 点击”标签的建模与 SQL 对照，不与主线 RecSys 购买预测混用：

```bash
python run_amex.py
python run_dashboard.py --legacy
```

当前产物口径为：2023-11-01 至 2023-11-15，清洗后约 29.5 万条曝光、9,913 位客户、19,634 条点击记录；树模型测试 PR-AUC 0.175、Precision@10% 17.7%、Recall@10% 34.7%。这是历史数据的离线方法基准，实验设计和离线排序不能证明线上增量点击。

详细说明见 [`docs/resume_project_bullets.md`](docs/resume_project_bullets.md) 和 [`reports/evaluation/amex_offer_click/`](reports/evaluation/amex_offer_click/)。

---

**面试建议：** 先讲清数据契约、时间窗口和标签边界，再讲模型指标；主动承认推荐召回弱、数据历史、没有线上实验，反而能体现对统计推断、离线评估和业务风险的理解。