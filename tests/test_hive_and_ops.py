from __future__ import annotations

import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HIVE_DIR = ROOT / "sql" / "hive"
SCRIPTS_DIR = ROOT / "scripts"

HQL_FILES = [
    "00_ddl_ods_dwd_ads.hql",
    "01_funnel_and_weekly_trend.hql",
    "02_sliding_window_features.hql",
    "03_rfm_and_targeting_export.hql",
]

NON_HIVE_SQL_PATTERNS = [
    r"\bstrftime\s*\(",
    r"\bsqlite_master\b",
    r"\bAUTOINCREMENT\b",
    r"\bCREATE\s+(?:OR\s+REPLACE\s+)?TEMP\s+VIEW\b",
    r"\bdatetime\s*\(",
    r"\bFILTER\s*\(\s*WHERE\b",
]


def _extract_run_py_flags() -> set[str]:
    source = (ROOT / "run.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    flags: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                    flags.add(arg.value)
    return flags


def test_hive_migration_pack_exists_and_has_no_non_hive_syntax():
    assert (HIVE_DIR / "README.md").is_file()
    assert (HIVE_DIR / "README.md").stat().st_size > 0
    for filename in HQL_FILES:
        path = HIVE_DIR / filename
        assert path.is_file(), f"缺少 Hive SQL 文件: {path}"
        text = path.read_text(encoding="utf-8")
        assert len(text.strip()) > 0
        # 必须包含 Hive 分区字段 dt
        assert re.search(r"\bdt\b", text), f"{filename} 缺少分区字段 dt"
        # 严禁残留非 Hive（SQLite / PostgreSQL 专属）语法或函数
        for pattern in NON_HIVE_SQL_PATTERNS:
            assert not re.search(pattern, text, flags=re.IGNORECASE), f"{filename} 含非 Hive 残留语法: {pattern}"


def test_postgresql_sql_layer_uses_native_pg_and_no_legacy_driver():
    py_text = (ROOT / "src" / "sql_analysis.py").read_text(encoding="utf-8")
    sql_text = (ROOT / "sql" / "recsys_analysis.sql").read_text(encoding="utf-8")
    assert "psycopg2" in py_text
    assert "COPY events" in py_text
    assert "sqlite" not in py_text.lower()
    assert "FILTER (WHERE" in sql_text
    assert "timestamp::DATE" in sql_text
    assert not re.search(r"\bdate\s*\(\s*timestamp\s*\)", sql_text, flags=re.IGNORECASE)
    assert not re.search(r"\bSUM\s*\(\s*event_type\s*=", sql_text, flags=re.IGNORECASE)


def test_hive_scripts_cover_core_data_warehouse_contracts():
    ddl = (HIVE_DIR / "00_ddl_ods_dwd_ads.hql").read_text(encoding="utf-8")
    assert "PARTITIONED BY (dt STRING" in ddl
    assert "STORED AS ORC" in ddl
    for table in (
        "ods_recsys_events_raw",
        "dwd_user_events_di",
        "dws_user_window_features_wf",
        "ads_rfm_user_segment",
        "ads_targeting_contact_list_masked",
    ):
        assert table in ddl

    funnel = (HIVE_DIR / "01_funnel_and_weekly_trend.hql").read_text(encoding="utf-8")
    for token in ("from_unixtime(", "date_trunc(", "ROW_NUMBER(", "LEAD("):
        assert token in funnel

    window_sql = (HIVE_DIR / "02_sliding_window_features.hql").read_text(encoding="utf-8")
    for token in ("2022-09-17", "2022-10-08", "embargo_train_valid", "embargo_valid_test", "salt"):
        assert token in window_sql

    rfm_sql = (HIVE_DIR / "03_rfm_and_targeting_export.hql").read_text(encoding="utf-8")
    assert "sha2(" in rfm_sql
    assert "mask(" in rfm_sql
    export_section = rfm_sql.split("INSERT OVERWRITE TABLE ads_targeting_contact_list_masked", 1)[1]
    final_select = export_section[export_section.rfind("SELECT"):]
    assert "customer_id" in final_select
    # 最终 SELECT 列仅允许脱敏哈希/掩码表达式引用 user_id，严禁直接投影明文列
    projected_lines = [line.strip() for line in final_select.splitlines() if line.strip().endswith(("user_id", "user_id,"))]
    assert not projected_lines, f"最终脱敏导出表不得直接投影明文 user_id: {projected_lines}"


def test_batch_script_is_lf_strict_and_matches_run_py_cli():
    script_path = SCRIPTS_DIR / "run_batch_pipeline.sh"
    cron_path = SCRIPTS_DIR / "crontab.example"
    assert script_path.is_file()
    assert cron_path.is_file()

    for path in (script_path, cron_path):
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"{path.name} 必须使用 LF 换行符"

    text = script_path.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in text
    assert "--dry-run" in text
    assert "run.py" in text

    # 脚本透传给 run.py 的 CLI 参数必须与 run.py 实际声明兼容
    run_py_flags = _extract_run_py_flags()
    cmd_block = "\n".join(line for line in text.splitlines() if "CMD=" in line or "CMD+=" in line)
    referenced_flags = set(re.findall(r"--[a-z][a-z0-9-]*", cmd_block))
    assert referenced_flags, "未检测到传递给 run.py 的 CLI 参数"
    assert referenced_flags.issubset(run_py_flags), (
        f"批处理脚本引用了 run.py 不存在的参数: {referenced_flags - run_py_flags}"
    )

    # 在原生 Linux/macOS 环境（如 GitHub Actions CI）顺带执行 bash -n 语法校验
    bash = shutil.which("bash")
    if sys.platform != "win32" and bash is not None:
        proc = subprocess.run([bash, "-n", str(script_path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"bash -n 失败: {proc.stderr}"
