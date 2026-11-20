from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.ai.assistant import build_evidence, save_evidence
from src.data.pipeline import build_recsys_manifest, deduplicate_events, generate_synthetic_events, load_events, load_recsys_directory, quality_report
from src.features.windows import build_snapshot_dataset
from src.models.train import train_models
from src.statistics.analysis import behavior_summary, compare_add_to_cart, logistic_association


def save_figures(events: pd.DataFrame, behavior: dict, output_dir: Path) -> None:
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4)); plt.bar(list(behavior["funnel"]), list(behavior["funnel"].values())); plt.title("Event funnel"); plt.ylabel("events"); plt.tight_layout(); plt.savefig(figures / "funnel.png", dpi=120); plt.close()
    trend = pd.DataFrame(behavior["daily_trend"])
    if not trend.empty:
        trend = trend.set_index("date")
        trend.plot(figsize=(8, 4), title="Daily event trend"); plt.tight_layout(); plt.savefig(figures / "daily_trend.png", dpi=120); plt.close()
    users = events.groupby("user_id").size()
    plt.figure(figsize=(6, 4)); plt.hist(users, bins=20); plt.title("User activity distribution"); plt.xlabel("events per user"); plt.tight_layout(); plt.savefig(figures / "activity_distribution.png", dpi=120); plt.close()
    groups = pd.DataFrame(behavior["activity_purchase"])
    if not groups.empty:
        plt.figure(figsize=(6, 4)); plt.bar(groups["activity_group"].astype(str), groups["mean"]); plt.title("Purchase rate by activity"); plt.ylabel("purchase rate"); plt.tight_layout(); plt.savefig(figures / "activity_purchase_rate.png", dpi=120); plt.close()


def run(input_path: str | None, output_dir: str | Path, synthetic: bool = False, recsys_dir: str | None = None, limit_per_file: int | None = None, start_time: str | None = None, end_time: str | None = None, user_limit: int | None = None) -> dict:
    output_dir = Path(output_dir)
    if recsys_dir:
        events = load_recsys_directory(recsys_dir, limit_per_file=limit_per_file, start_time=start_time, end_time=end_time, user_limit=user_limit)
        source = "recsys_directory:data/raw/recsys_2025"
        is_synthetic = False
    elif input_path:
        events = load_events(input_path); source = f"input_file:{Path(input_path).name}"; is_synthetic = False
    else:
        events = generate_synthetic_events(); source = "synthetic_seed_20261024"; is_synthetic = True
    input_quality = quality_report(events, source, synthetic=is_synthetic)
    sampling_metadata = events.attrs.get("recsys_sampling", {})
    time_filter_metadata = events.attrs.get("time_filter", {})
    input_rows = input_quality["rows"]
    events = deduplicate_events(events)
    quality = quality_report(events, source, synthetic=is_synthetic)
    quality.update({
        "rows_before_dedup": input_rows,
        "rows_removed_by_dedup": input_rows - quality["rows"],
        "input_duplicate_rows": input_quality["duplicate_rows"],
        "input_duplicate_rate": input_quality["duplicate_rate"],
        "deduplication_rule": "exact duplicate on user_id/timestamp/event_type/item_id/session_id; keep first",
    })
    if recsys_dir:
        quality["sampling"] = sampling_metadata
        quality["time_filter"] = time_filter_metadata
    if recsys_dir:
        quality["subset_limit_per_file"] = limit_per_file
        quality["subset_user_limit"] = user_limit
        quality["subset_time_range"] = {"start": start_time, "end": end_time}
        quality["manifest_file"] = "recsys_manifest.json"
        quality["license_note"] = "Official RecSys download; repository code is MIT, while dataset use remains subject to the official download page and challenge terms."
    behavior = behavior_summary(events)
    snapshots = build_snapshot_dataset(events)
    association = compare_add_to_cart(snapshots)
    regression = logistic_association(snapshots)
    model_results = train_models(snapshots, output_dir / "models")
    evidence = build_evidence(quality, behavior, model_results, association, model_results["explanation"])
    evidence["statistics"]["logistic_regression"] = regression
    output_dir.mkdir(parents=True, exist_ok=True)
    if recsys_dir:
        manifest = build_recsys_manifest(
            recsys_dir,
            download_url="https://data.recsys.synerise.com/dataset/challenge_dataset.tar.gz",
            downloaded_at=datetime.now(timezone.utc).isoformat(),
            subset_quality=quality,
        )
        (output_dir / "recsys_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (output_dir / "data_quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (output_dir / "behavior_summary.json").write_text(json.dumps(behavior, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    save_figures(events, behavior, output_dir)
    snapshots.to_parquet(output_dir / "snapshots.parquet", index=False)
    save_evidence(evidence, output_dir)
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the conversion prediction demo")
    parser.add_argument("--input", help="CSV/TSV/Parquet event file; omitted uses synthetic demo")
    parser.add_argument("--recsys-dir", help="directory containing extracted RecSys event Parquet files")
    parser.add_argument("--limit-per-file", type=int, help="optional controllable subset size per RecSys event file")
    parser.add_argument("--start-time", help="optional inclusive timestamp filter for RecSys data")
    parser.add_argument("--end-time", help="optional inclusive timestamp filter for RecSys data")
    parser.add_argument("--user-limit", type=int, help="optional user-level RecSys sample size; preserves cross-event behavior")
    parser.add_argument("--output", default="reports/evaluation/latest", help="artifact directory")
    parser.add_argument("--synthetic", action="store_true", help="force fixed-seed synthetic demo")
    args = parser.parse_args()
    evidence = run(None if args.synthetic else args.input, args.output, synthetic=args.synthetic or not args.input, recsys_dir=args.recsys_dir, limit_per_file=args.limit_per_file, start_time=args.start_time, end_time=args.end_time, user_limit=args.user_limit)
    print(json.dumps({"rows": evidence["data"]["rows"], "snapshots": evidence["model"]["split"], "selected_model": evidence["model"]["selected_model"]}, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
