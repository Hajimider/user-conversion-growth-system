# RecSys 2025 原始数据

数据包来自官方预处理下载地址：
`https://data.recsys.synerise.com/dataset/challenge_dataset.tar.gz`

本地目录 `recsys_2025/` 保存从官方压缩包解出的五类事件 Parquet 和商品属性文件。压缩包约 1.34 GB，原始压缩包与解压文件默认不提交版本库。运行 `run.py` 后，在 `reports/latest/data_quality.json` 查看抽样口径、规范化字段、去重前后行数和时间范围。

数据覆盖时间由文件中的 `timestamp` 元数据核验为 2022-06-23 00:10:00 至 2022-11-09 23:59:59。官方仓库的 MIT 许可只覆盖仓库代码；数据使用仍需遵守官方数据页和竞赛条款。
