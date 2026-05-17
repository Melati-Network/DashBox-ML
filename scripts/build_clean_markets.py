#!/usr/bin/env python
"""D15 — build the clean per-market resolution-joined dataset.

READ-ONLY. Incremental + memory-bounded (one city at a time). Output:
data/clean_markets/<city>.parquet. See dashbox_ml/datasets/clean_markets.py
and DEVELOPER_DEBT.md D15.

Usage:
    python scripts/build_clean_markets.py
    python scripts/build_clean_markets.py --city nyc --force
    python scripts/build_clean_markets.py --json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dashbox_ml.datasets.clean_markets import build_all
from dashbox_ml.utils.config import load_config


def main():
    ap = argparse.ArgumentParser(description="Build clean per-market dataset")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--city", action="append", help="repeatable")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    raw_dir = args.raw_dir
    if raw_dir is None:
        cfg = load_config(args.config)
        raw_dir = cfg.paths.get("raw_data", "data/raw")

    manifest = build_all(raw_dir, args.out_dir, cities=args.city,
                         force=args.force)

    if args.json:
        print(json.dumps(manifest, indent=2, default=str))
        return
    built = sum(1 for v in manifest.values() if v["status"] == "built")
    errs = [k for k, v in manifest.items() if v["status"] == "error"]
    for city, v in manifest.items():
        print(f"  {city:14} {v}")
    print(f"\n[OK] {built} built, {len(manifest)} cities. errors={errs}")


if __name__ == "__main__":
    main()
