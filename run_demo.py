from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.train import run  # noqa: E402


def main() -> None:
    output_dir = ROOT / "reports" / "evaluation" / "latest"
    evidence = run(None, output_dir, synthetic=True)
    print(json.dumps({
        "状态": "完成",
        "输出目录": str(output_dir),
        "事件数": evidence["data"]["rows"],
        "快照数": evidence["model"]["split"]["train_rows"] + evidence["model"]["split"]["valid_rows"] + evidence["model"]["split"]["test_rows"],
        "选择模型": evidence["model"]["selected_model"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
