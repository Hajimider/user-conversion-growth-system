# 数据字典与事件契约

项目内部统一使用以下字段。接入 RecSys 数据时，先将原始字段映射到这些字段，再进入特征工程。

| 字段 | 类型 | 含义 | 必需 |
| --- | --- | --- | --- |
| `user_id` | string | 用户或客户端标识 | 是 |
| `timestamp` | UTC datetime | 事件发生时间 | 是 |
| `event_type` | enum | `view`、`search`、`add_to_cart`、`remove_from_cart`、`purchase` 或 `unknown` | 是 |
| `item_id` | string/null | 商品标识；非商品事件可为空 | 否 |
| `session_id` | string/null | 会话标识 | 否 |
| `event_type_raw` | string | 原始事件类型，保留用于审计 | 自动生成 |

`src/data/pipeline.py` 会兼容常见别名（如 `client_id`、`visitorid`、`datetime`、`sku`），未知事件不会静默删除，而是标记为 `unknown` 并进入质量报告。

训练入口会在统一字段映射后按 `user_id/timestamp/event_type/item_id/session_id` 去除完全重复事件；质量报告同时保留清洗前行数、重复行数、移除行数和清洗后行数。RecSys 用户子集从全部事件用户中确定性抽样，不以是否购买作为抽样条件。

主数据使用 `data/raw/recsys_2025/` 下的 Parquet 原始行为日志与商品属性表，按 `client_id` 做固定哈希抽样并完整保留抽中用户的时间序列行为。
