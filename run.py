from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.growth import SAMPLE_MODULUS, build_growth_report


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 RecSys 用户转化与运营分析")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--sample-modulus", type=int)
    args = parser.parse_args()
    config = {"sample_modulus": SAMPLE_MODULUS, "experiment_relative_lift": 0.10}
    if not args.config.exists():
        if args.config != Path("config.yaml") or "--config" in __import__("sys").argv:
            raise FileNotFoundError(f"配置文件不存在: {args.config}")
    else:
        import yaml
        config.update(yaml.safe_load(args.config.read_text(encoding="utf-8")) or {})
    if args.sample_modulus is not None:
        config["sample_modulus"] = args.sample_modulus
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    report = build_growth_report(
        sample_modulus=int(config["sample_modulus"]),
        experiment_relative_lift=float(config["experiment_relative_lift"]),
        progress_callback=lambda step, total, label: logging.info("[%d/%d] %s", step, total, label),
    )
    print(json.dumps({
        "状态": "完成", "目录": "reports/latest", "用户数": report["users"], "事件数": report["rows"],
        "快照数": report["snapshot_count"], "待触达人数": report["scoring"]["rows"],
        "选择模型": report["model"]["selected_model"], "Top-10% Lift": report["business_summary"]["lift_at_10"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
