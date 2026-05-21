#!/usr/bin/env python3
"""D20.H.5 CLI — fire the day-30 protocol runner.

`DEVELOPER_DEBT.md` D20.H.5; `D20_PROTOCOL.md` §5.

By default reads no on-disk artefacts and runs the synthetic dry-run
fixture (`--dry-run`) — that mode is the **only one wired today** while
the real-input adapters (parquet/registry/SQLite loaders) are still
post-day-30 work for the runner team. The output is written to
``reports/D20_day30_<date>.md`` and is **PLUMBING ONLY** (D10 standing
rule).

Usage::

    python scripts/run_d20_day30.py --dry-run                     # default
    python scripts/run_d20_day30.py --dry-run --date 2026-06-18
    python scripts/run_d20_day30.py --dry-run --output reports/

Any number in the report carries the mandatory `DIAGNOSTIC ONLY — NOT
PERFORMANCE (D10)` stamp via the H.6 renderer.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dashbox_ml.diagnostics.d20_runner import (
    build_synthetic_dry_run_inputs,
    run_day30,
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="D20.H.5 — day-30 diagnostic runner (PLUMBING ONLY)")
    ap.add_argument("--dry-run", action="store_true", default=True,
                    help="use the synthetic fixture (default; the real-data "
                         "adapter is post-day-30 work)")
    ap.add_argument("--date", default=None,
                    help="report date (YYYY-MM-DD; default = today UTC)")
    ap.add_argument("--output", default=str(REPO / "reports"),
                    help="output directory (default: reports/)")
    ap.add_argument("--d6-fire-date", default="2026-08-03",
                    help="locked D6 date for the §5 footer")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s — %(message)s")

    if not args.dry_run:
        # Defensive: the only mode wired today is --dry-run. Refuse to
        # silently produce a report from missing real data.
        print("ERROR: real-data mode is not yet wired (the adapter is "
              "post-day-30 work). Pass --dry-run for now.",
              file=sys.stderr)
        return 2

    date = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    inputs = build_synthetic_dry_run_inputs(seed=7)

    out = run_day30(
        date=date,
        output_dir=Path(args.output),
        d6_fire_date=args.d6_fire_date,
        **inputs,
    )

    print(f"D20.H.5 wrote {out.written_to}")
    print(f"  integrity verdict: {out.integrity.verdict}")
    print(f"  edge-CI verdict:   {out.edge_ci.verdict}")
    print(f"  regime verdict:    {out.regime.verdict}")
    print(f"  no-side verdict:   {out.no_side.verdict}")
    print("  (PLUMBING ONLY — never quote these as performance, D10)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
