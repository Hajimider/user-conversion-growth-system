# RecSys Challenge 2025 真实数据核验

核验日期：2026-10-24。核验来源为官方数据页、官方 Synerise GitHub 仓库及其仓库 LICENSE。官方预处理包已下载并解压到 `data/raw/recsys_2025/`；文件级哈希、行数和字段清单见 `reports/evaluation/recsys_subset/recsys_manifest.json`。

## 已核验事实

| 项目 | 结论 | 证据 |
| --- | --- | --- |
| 原始数据 | Synerise 真实在线零售行为日志，官方页面描述覆盖六个月；官网列出原始包约 1.9 GB，HTTP 头核验大小为 2,062,884,710 bytes | [官方数据页](https://recsys.synerise.com/data-set) |
| 预处理数据 | 官方页面列出约 1.3 GB；HTTP 头核验大小为 1,441,649,865 bytes | [官方数据页](https://recsys.synerise.com/data-set) |
| 预处理时间切分 | pre-training 为前五个月；training 为其后两周；evaluation 为再后两周 | [官方数据页](https://recsys.synerise.com/data-set) |
| 精确日历日期 | 从官方 Parquet 文件元数据核验为 2022-06-23 00:10:00 至 2022-11-09 23:59:59 | `recsys_manifest.json` |
| 代码许可 | 官方仓库 LICENSE 为 MIT，版权声明为 Synerise 2025 | [官方 LICENSE](https://github.com/RecSys2025-AGH/recsys2025-original/blob/main/LICENSE) |
| 数据许可 | 官方数据页没有声明数据集采用 MIT；本项目不把代码许可证推断为数据许可证，使用前需遵守官方下载页和竞赛条款 | 官方数据页未见数据许可声明 |

## 字段映射

| 官方文件 | 官方字段 | 项目内部字段 | 处理说明 |
| --- | --- | --- | --- |
| `product_buy.parquet` | `client_id`, `timestamp`, `sku` | `user_id`, `timestamp`, `item_id` | `event_type=product_buy`，规范化为 `purchase` |
| `add_to_cart.parquet` | `client_id`, `timestamp`, `sku` | `user_id`, `timestamp`, `item_id` | `event_type=add_to_cart` |
| `remove_from_cart.parquet` | `client_id`, `timestamp`, `sku` | `user_id`, `timestamp`, `item_id` | `event_type=remove_from_cart` |
| `page_visit.parquet` | `client_id`, `timestamp`, `url` | `user_id`, `timestamp` | `event_type=page_visit`，规范化为 `view`；`url` 不冒充商品 ID |
| `search_query.parquet` | `client_id`, `timestamp`, `query` | `user_id`, `timestamp` | `event_type=search_query`，规范化为 `search`；查询向量暂不当作商品 ID |
| `product_properties.parquet` | 实际文件为 `sku`, `category`, `price`, `name` | 商品属性表 | 作为后续商品特征输入，不混入事件表；当前下载版本没有 `embedding` 列 |

`src/data/pipeline.py` 中的 `load_recsys_directory()` 会读取解压目录下五个事件 Parquet 文件，为每个文件补充事件类型，再复用统一规范化逻辑。无法解析的时间戳会显式报错；未知事件会保留为 `unknown` 并进入质量报告。

## 使用边界

`reports/evaluation/recsys_subset/` 是从全部事件用户中确定性抽取最多 1,000 个用户、每个事件文件最多 20,000 行的可控真实子集；训练前按统一事件契约去除完全重复事件，质量报告记录抽样规则、种子、清洗前后行数和重复率。该规模用于让验证集和测试集出现购买正类，指标仍不能代表全量业务效果。完整文件的哈希、行数、字段和时间范围已写入 manifest。官方数据页仍未声明数据集采用 MIT，项目继续保留数据许可需遵守官方下载页和竞赛条款的限制。
