#!/usr/bin/env python
"""D30 — build the per-city bin reference-frame calibration.

READ-ONLY. Iterates the raw SQLite DBs in ``data/raw/<city>.db``, reads
each city's ``resolutions`` table, fits ``bin_celsius_center = a*bin+b``
per ``(city, market_type)`` (see ``dashbox_ml/datasets/bin_frames.py``),
and writes the canonical mapping to ``config/bin_frames.json``.

The output file is the source of truth for:

1. The 11 US Fahrenheit cities (NYC / Miami / Chicago / SF / Seattle /
   Houston / Dallas / Denver / LA / Atlanta / Austin) — their fitted
   ``(a, b)`` enables a future global-frame architecture (D30.Step2).
2. The 35 Celsius-clean cities — their fitted ``(a, b)`` is near-identity
   and serves as a regression sanity check.
3. The D31 cohort (cities whose median-residual test fails both unit
   hypotheses) — flagged ``mixed`` so cross-city evaluators can route
   them through ``config/d31_excluded_cities.yaml``.

Usage::

    python scripts/build_bin_frames.py                 # all cities
    python scripts/build_bin_frames.py --city nyc      # one city debug print
    python scripts/build_bin_frames.py --dry-run       # no file write
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

# Project-root import shim — matches other scripts/.
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from dashbox_ml.datasets.bin_frames import (
    CityBinFrames,
    build_bin_frames_payload,
    fit_city_frames,
)

logger = logging.getLogger(__name__)


def _read_resolutions(db_path: Path) -> pd.DataFrame:
    """Read the resolutions table; empty frame if table missing/empty."""
    con = sqlite3.connect(str(db_path))
    try:
        # Defensive: some DBs may not have a resolutions table yet.
        tbls = {r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "resolutions" not in tbls:
            return pd.DataFrame()
        return pd.read_sql(
            "SELECT market_type, winning_bin, actual_temp_c "
            "FROM resolutions "
            "WHERE winning_bin IS NOT NULL "
            "  AND actual_temp_c IS NOT NULL",
            con,
        )
    finally:
        con.close()


def _iter_city_dbs(raw_dir: Path) -> List[Path]:
    """Return sorted city DBs, skipping quarantined / hidden ones."""
    out: List[Path] = []
    for p in sorted(raw_dir.glob("*.db")):
        # The D7 quarantine directory and any underscore-prefixed names
        # are not live cities. ``raw_backup_*`` dirs are not globbed (we
        # only look at the top level of ``raw_dir``).
        if p.name.startswith("_"):
            continue
        out.append(p)
    return out


def fit_all_cities(
    raw_dir: Path,
    only_city: Optional[str] = None,
) -> List[CityBinFrames]:
    """Fit per-city bin frames across every raw DB.

    Returns the list of ``CityBinFrames``; empty cities are still
    included (with empty ``frames`` and cohort ``no_data``) so the
    audit surface lists every city we know about.
    """
    out: List[CityBinFrames] = []
    for db in _iter_city_dbs(raw_dir):
        city = db.stem
        if only_city is not None and city != only_city:
            continue
        try:
            res = _read_resolutions(db)
        except sqlite3.DatabaseError as exc:
            # D7 quarantine reflex — log and skip a corrupt DB.
            logger.warning(
                "skipping %s: SQLite error reading resolutions (%s)",
                city, exc)
            out.append(CityBinFrames(city=city, frames={}))
            continue
        try:
            cf = fit_city_frames(res, city=city)
        except ValueError as exc:
            logger.warning("skipping %s: %s", city, exc)
            cf = CityBinFrames(city=city, frames={})
        out.append(cf)
    return out


def _summary_line(cf: CityBinFrames) -> str:
    """One-line per-city status for the CLI output."""
    if not cf.frames:
        return f"{cf.city:<15} cohort={cf.cohort}"
    parts = []
    for mt, fr in sorted(cf.frames.items()):
        parts.append(
            f"{mt}[n={fr.n} a={fr.a:.3f} b={fr.b:.3f} "
            f"med_c={fr.median_residual_celsius:+.2f} "
            f"med_f={fr.median_residual_fahrenheit:+.2f} "
            f"class={fr.classification}]")
    return f"{cf.city:<15} cohort={cf.cohort:<18} " + " ".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", default="data/raw",
                    help="Directory of <city>.db SQLite files.")
    ap.add_argument("--out", default="config/bin_frames.json",
                    help="Destination JSON path.")
    ap.add_argument("--city", default=None,
                    help="Fit only this city (debug; does not write file).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print summary, do not write JSON.")
    ap.add_argument("--quiet", action="store_true",
                    help="Suppress per-city summary print.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    raw_dir = Path(args.raw_dir)
    if not raw_dir.is_dir():
        logger.error("raw-dir not found: %s", raw_dir)
        return 2

    city_frames = fit_all_cities(raw_dir, only_city=args.city)
    if not city_frames:
        logger.error("no city DBs found under %s", raw_dir)
        return 2

    if not args.quiet:
        for cf in city_frames:
            print(_summary_line(cf))

    cohort_counts = {}
    for cf in city_frames:
        cohort_counts[cf.cohort] = cohort_counts.get(cf.cohort, 0) + 1
    print(f"\nCohort summary: {cohort_counts}")

    if args.city is not None:
        # Single-city debug print: never persist (would clobber the
        # canonical file with a one-city payload).
        return 0

    if args.dry_run:
        print("(dry-run) JSON not written")
        return 0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_bin_frames_payload(
        city_frames,
        generated_at=datetime.now(timezone.utc).isoformat(),
        source_note=(
            "Fitted by scripts/build_bin_frames.py from "
            f"{raw_dir.as_posix()}/<city>.db resolutions tables. "
            "DEVELOPER_DEBT.md D30. Re-run when new resolutions arrive."
        ),
    )
    # Atomic write: temp file + rename, so a crashed run never leaves
    # a half-written canonical JSON for downstream readers.
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
        fh.write("\n")
    tmp.replace(out_path)
    print(f"\nWrote {out_path} ({len(city_frames)} cities)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
