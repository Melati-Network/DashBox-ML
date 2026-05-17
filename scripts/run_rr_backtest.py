#!/usr/bin/env python
"""D3 — realized-return-after-spread backtest on the D15 clean dataset.

Also delivers D12.4's measurement: pass --side NO to measure BUY_NO.
Uses the D14-correct cost stack from config `inference:`.

!!! PLUMBING ONLY until D6 — never quote any number here as performance.

Usage:
    python scripts/run_rr_backtest.py --side YES
    python scripts/run_rr_backtest.py --side NO --city nyc --json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dashbox_ml.backtest.rr_backtest import run_rr_all
from dashbox_ml.utils.config import load_config


def main():
    ap = argparse.ArgumentParser(description="Realized-return backtest (D3)")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--clean-dir", default="data/clean_markets")
    ap.add_argument("--side", choices=["YES", "NO"], default="YES")
    ap.add_argument("--hold-hours", type=float, default=2.0)
    ap.add_argument("--city", action="append", help="repeatable")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    cost_cfg = {}
    try:
        cost_cfg = load_config(args.config).get("inference", {})
    except Exception:  # noqa: BLE001
        pass

    res = run_rr_all(args.clean_dir, args.side, args.hold_hours,
                     cost_cfg, cities=args.city)

    if args.json:
        print(json.dumps(res, indent=2, default=str))
    else:
        for city, r in res.items():
            print(f"  {city:14} {r.get('status')} "
                  f"dec={r.get('n_decisions')} trades={r.get('n_trades')}")
    print("\n[PLUMBING ONLY — NOT performance until D6 | DEVELOPER_DEBT D3]")


if __name__ == "__main__":
    main()
