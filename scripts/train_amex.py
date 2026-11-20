from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.ai.assistant import build_evidence, save_evidence
from src.data.amex import AMEX_FEATURE_COLUMNS, AMEX_FEATURE_VERSION, amex_behavior_summary, amex_quality_report, amex_statistics, deduplicate_amex_events, load_amex_dataset
from src.models.train import train_models
from src.experiments import build_ab_test_plan
from src.sql_analysis import run_sql_analysis
from scripts.train import save_figures


def run(input_path: str | Path, output_dir: str | Path, row_limit: int = 300_000) -> dict:
    output_dir = Path(output_dir)
    frame = load_amex_dataset(input_path, row_limit=row_limit, deduplicate=False)
    sql_analysis = run_sql_analysis(frame)
    frame = deduplicate_amex_events(frame)
    quality = amex_quality_report(frame)
    behavior = amex_behavior_summary(frame)
    association = amex_statistics(frame)
    model_results = train_models(frame, output_dir / "models", feature_columns=AMEX_FEATURE_COLUMNS, feature_version=AMEX_FEATURE_VERSION)
    experiment_plan = build_ab_test_plan(float(sql_analysis["customer_baseline"]["customer_click_rate"]))
    evidence = build_evidence(quality, behavior, model_results, association, model_results["explanation"])
    evidence["profile"] = "amex_offer_click"
    evidence["model"]["target_label"] = "offer_action：是否点击优惠"
    evidence["sql_analysis"] = sql_analysis
    evidence["experiment_plan"] = experiment_plan
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "data_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (output_dir / "behavior_summary.json").write_text(json.dumps(behavior, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    source_manifest = {
        "source": quality["source"],
        "license": quality["license_note"],
        "input_file": str(Path(input_path).name),
        "profile": "amex_offer_click",
        "target": quality["target_label"],
        "dataset_page_updated_at": "2025-07-06",
        "dataset_publication_date": None,
        "dataset_publication_date_status": "Kaggle 页面未提供可核实的首次发布日期",
        "event_date_start": quality["start"],
        "event_date_end": quality["end"],
        "date_basis": "CSV event_ts，缺失时回退 event_dt",
        "recency_status": "历史数据，不代表近期线上行为",
    }
    (output_dir / "source_manifest.json").write_text(json.dumps(source_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "sql_analysis.json").write_text(json.dumps(sql_analysis, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (output_dir / "experiment_plan.json").write_text(json.dumps(experiment_plan, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    save_figures(frame.assign(event_type="offer_view"), behavior, output_dir)
    frame.to_parquet(output_dir / "snapshots.parquet", index=False)
    save_evidence(evidence, output_dir)
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the American Express offer-click conversion demo")
    parser.add_argument("--input", default="data/raw/amex_campus_2025/amex_data.csv")
    parser.add_argument("--row-limit", type=int, default=300_000)
    parser.add_argument("--output", default="reports/evaluation/amex_offer_click")
    args = parser.parse_args()
    evidence = run(args.input, args.output, row_limit=args.row_limit)
    print(json.dumps({"rows": evidence["data"]["rows"], "snapshots": evidence["model"]["split"], "selected_model": evidence["model"]["selected_model"]}, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
