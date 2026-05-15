#!/usr/bin/env python
"""Compare feature importance between two model directories (e.g. week N vs week N-1).

Usage:
    python scripts/compare_importance.py \
        --current models/baseline_v1 \
        --previous models/baseline_v1_prev \
        --model m1_temp_regression
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dashbox_ml.training.importance_tracker import ImportanceTracker

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Compare feature importance week-over-week")
    parser.add_argument("--current", required=True, help="Current week model directory")
    parser.add_argument("--previous", required=True, help="Previous week model directory")
    parser.add_argument("--model", default="m1_temp_regression", help="Model name to compare")
    parser.add_argument("--output", help="Optional JSON output path")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    tracker = ImportanceTracker(Path(args.current))
    result = tracker.compare_weeks(
        current_week_dir=Path(args.current),
        previous_week_dir=Path(args.previous),
        model_name=args.model,
    )

    if result is None:
        print("Comparison failed: missing importance file(s)")
        sys.exit(1)

    print(f"\nFeature Importance Comparison: {args.model}")
    print(f"  Current top-5:  {result['top_current']}")
    print(f"  Previous top-5: {result['top_previous']}")

    if result["new_in_top"]:
        print(f"  NEW in top-5:   {result['new_in_top']}")
    if result["dropped_from_top"]:
        print(f"  DROPPED top-5:  {result['dropped_from_top']}")

    if result["alerts"]:
        print(f"\n  [!] ALERTS ({len(result['alerts'])}):")
        for alert in result["alerts"]:
            print(
                f"    - {alert['feature']}: dropped {alert['drop_pct']:.0%} "
                f"({alert['previous']:.4f} -> {alert['current']:.4f})"
            )
    else:
        print("\n  [OK] No significant drift detected")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved comparison to {out_path}")


if __name__ == "__main__":
    main()
