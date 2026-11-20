from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.train import run  # noqa: E402


def main() -> None:
    output_dir = ROOT / "reports" / "evaluation" / "recsys_subset"
    evidence = run(
        None,
        output_dir,
        recsys_dir=ROOT / "data" / "raw" / "recsys_2025",
        user_limit=1000,
        limit_per_file=20000,
        start_time="2022-06-23",
        end_time="2022-11-09",
    )
    print(json.dumps({
        "状态": "完成",
        "输出目录": str(output_dir),
        "事件数": evidence["data"]["rows"],
        "用户数": evidence["data"]["users"],
        "选择模型": evidence["model"]["selected_model"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
