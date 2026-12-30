from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.decision.outreach_sensitivity import run_outreach_sensitivity_pipeline

    parser = argparse.ArgumentParser(
        description="Run fixed-capacity outreach strategy comparison, pool feasibility, and cost/margin sensitivity."
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=80,
        help="Number of rows (50-100) for outputs/ops_campaign_target_list_sample.csv.",
    )
    args = parser.parse_args()
    result = run_outreach_sensitivity_pipeline(repo_root=ROOT, sample_size=args.sample_size)
    deliverables = result["deliverables"]
    meta = result["analysis"]["meta"]
    pool = result["analysis"]["pool_feasibility"]
    sens = result["analysis"]["sensitivity_matrix"]
    neg_count = int((~sens["is_profitable"]).sum())

    print("Outreach sensitivity pipeline completed.")
    print(f"  Holdout snapshots : {meta['holdout_snapshots']:,} (unique users: {meta['user_level_holdout_users']:,})")
    print(f"  Holdout base rate : {meta['holdout_baseline_rate']:.6f}")
    print(
        f"  A/B pool coverage : {pool['holdout_unique_users']:,} / {pool['planned_total_users']:,} "
        f"({pool['holdout_coverage_vs_total_ab']:.2%}) [design_only]"
    )
    print(f"  Negative-ROI cells: {neg_count} / {len(sens)} ({neg_count / len(sens):.1%})")
    for label, rel_path in deliverables.items():
        print(f"  Deliverable [{label}]: {rel_path}")


if __name__ == "__main__":
    main()
