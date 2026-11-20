from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.train_amex import run  # noqa: E402


def main() -> None:
    output_dir = ROOT / "reports" / "evaluation" / "amex_offer_click"
    evidence = run(ROOT / "data" / "raw" / "amex_campus_2025" / "amex_data.csv", output_dir, row_limit=300_000)
    print(json.dumps({
        "状态": "完成",
        "输出目录": str(output_dir),
        "记录数": evidence["data"]["rows"],
        "客户数": evidence["data"]["users"],
        "选择模型": evidence["model"]["selected_model"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
