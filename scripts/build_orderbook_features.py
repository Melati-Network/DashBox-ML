#!/usr/bin/env python
"""D11 — build compact order-book scalar features from the archive.

READ-ONLY. Streams ticks row-by-row (memory-bounded); raw JSON books
NEVER leave the extractor. Output: data/orderbook_features/<city>.parquet.
See dashbox_ml/datasets/orderbook_features.py and DEVELOPER_DEBT.md D11.

Usage:
    python scripts/build_orderbook_features.py
    python scripts/build_orderbook_features.py --city nyc --force
    python scripts/build_orderbook_features.py --notional 100 --json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dashbox_ml.datasets.orderbook_features import build_all
from dashbox_ml.utils.config import load_config


def main():
    ap = argparse.ArgumentParser(description="Build order-book scalars")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--city", action="append", help="repeatable")
    ap.add_argument("--notional", type=float, default=100.0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    raw_dir = args.raw_dir
    if raw_dir is None:
        raw_dir = load_config(args.config).paths.get("raw_data", "data/raw")

    manifest = build_all(raw_dir, args.out_dir, cities=args.city,
                         force=args.force, notional_usd=args.notional)

    if args.json:
        print(json.dumps(manifest, indent=2, default=str))
        return
    built = sum(1 for v in manifest.values() if v["status"] == "built")
    for city, v in manifest.items():
        print(f"  {city:14} {v}")
    print(f"\n[OK] {built} built, {len(manifest)} cities.")


if __name__ == "__main__":
    main()
