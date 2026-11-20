from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.amex import load_amex_dataset
from src.sql_analysis import run_sql_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible SQL analysis for the Amex sample")
    parser.add_argument("--input", default="data/raw/amex_campus_2025/amex_data.csv")
    parser.add_argument("--row-limit", type=int, default=300_000)
    parser.add_argument("--output", default="reports/evaluation/amex_offer_click/sql_analysis.json")
    args = parser.parse_args()
    frame = load_amex_dataset(args.input, row_limit=args.row_limit, deduplicate=False)
    result = run_sql_analysis(frame)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"状态": "完成", "输入记录数": result["input_rows"], "去重后记录数": result["rows"], "SQL识别重复": result["duplicates"]["duplicate_rows"], "日期范围": [result["start"], result["end"]]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

