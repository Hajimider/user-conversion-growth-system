from __future__ import annotations

import json
from pathlib import Path

from src.growth import build_growth_report

if __name__ == "__main__":
    output = Path(__file__).resolve().parent / "reports" / "latest"
    report = build_growth_report(output_dir=output)
    print(json.dumps({"状态": "完成", "目录": "reports/latest", "用户数": report["users"],
                      "事件数": report["rows"], "快照数": report["snapshot_count"],
                      "选择模型": report["model"]["selected_model"],
                      "Top-10% Lift": report["business_summary"]["lift_at_10"]}, ensure_ascii=False, indent=2))
