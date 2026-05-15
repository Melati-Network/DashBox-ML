#!/usr/bin/env python
"""Verify data quality across all city SQLite databases.

Usage:
    python scripts/verify_data_quality.py --config config/config.yaml
    python scripts/verify_data_quality.py --raw-data D:/dashbox/data
"""

import argparse
import json
import logging
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from dashbox_ml.utils.config import load_config

logger = logging.getLogger(__name__)


def check_city_db(db_path: Path) -> dict:
    """Check quality of a single city database."""
    result = {
        "city": db_path.stem,
        "db_file": str(db_path),
        "tables": {},
        "issues": [],
        "ok": True,
    }

    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()

        # Check tables exist
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [r[0] for r in cursor.fetchall()]
        result["tables_found"] = tables

        required_tables = ["ticks", "observations", "forecast_snapshots", "resolutions"]
        for t in required_tables:
            if t not in tables:
                result["issues"].append(f"Missing table: {t}")
                result["ok"] = False

        # Check ticks
        if "ticks" in tables:
            df_ticks = pd.read_sql_query(
                "SELECT timestamp, best_bid, best_ask, bid_depth, ask_depth FROM ticks ORDER BY timestamp",
                conn,
                parse_dates=["timestamp"],
            )
            result["tables"]["ticks"] = {
                "row_count": len(df_ticks),
                "date_range": {
                    "min": df_ticks["timestamp"].min().isoformat() if len(df_ticks) > 0 else None,
                    "max": df_ticks["timestamp"].max().isoformat() if len(df_ticks) > 0 else None,
                },
            }

            # Outlier checks
            invalid_prices = df_ticks[(df_ticks["best_bid"] <= 0) | (df_ticks["best_ask"] <= 0)]
            if len(invalid_prices) > 0:
                result["issues"].append(f"{len(invalid_prices)} ticks with non-positive price")
                result["ok"] = False

            spread_violations = df_ticks[df_ticks["best_ask"] < df_ticks["best_bid"]]
            if len(spread_violations) > 0:
                result["issues"].append(f"{len(spread_violations)} ticks with ask < bid")
                result["ok"] = False

            # Check for large gaps (> 6 hours)
            if len(df_ticks) > 1:
                df_ticks = df_ticks.sort_values("timestamp")
                gaps = df_ticks["timestamp"].diff().dt.total_seconds() / 3600.0
                large_gaps = gaps[gaps > 6]
                if len(large_gaps) > 0:
                    result["issues"].append(f"{len(large_gaps)} gaps > 6 hours (max={gaps.max():.1f}h)")
                    result["ok"] = False

        # Check observations
        if "observations" in tables:
            df_obs = pd.read_sql_query(
                "SELECT timestamp, temp_c FROM observations ORDER BY timestamp",
                conn,
                parse_dates=["timestamp"],
            )
            result["tables"]["observations"] = {
                "row_count": len(df_obs),
                "missing_temp": int(df_obs["temp_c"].isna().sum()),
            }

        # Check forecasts
        if "forecast_snapshots" in tables:
            df_fc = pd.read_sql_query(
                "SELECT fetched_at, ecmwf_peak, gfs_peak, icon_peak FROM forecast_snapshots ORDER BY fetched_at",
                conn,
                parse_dates=["fetched_at"],
            )
            result["tables"]["forecast_snapshots"] = {
                "row_count": len(df_fc),
                "missing_any_model": int(df_fc[["ecmwf_peak", "gfs_peak", "icon_peak"]].isna().all(axis=1).sum()),
            }

        conn.close()

    except Exception as e:
        result["issues"].append(f"Error reading DB: {e}")
        result["ok"] = False

    return result


def main():
    parser = argparse.ArgumentParser(description="Verify data quality")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--raw-data", help="Override raw data directory")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.raw_data:
        raw_data = Path(args.raw_data)
    else:
        config = load_config(args.config)
        raw_data = Path(config.paths["raw_data"])

    db_files = sorted(raw_data.glob("*.db"))
    logger.info(f"Found {len(db_files)} city DBs in {raw_data}")

    all_results = []
    any_failed = False

    for db_path in db_files:
        result = check_city_db(db_path)
        all_results.append(result)
        if not result["ok"]:
            any_failed = True
            logger.warning(f"{result['city']}: {len(result['issues'])} issue(s)")
            for issue in result["issues"]:
                logger.warning(f"  - {issue}")
        else:
            logger.info(f"{result['city']}: OK ({result['tables'].get('ticks', {}).get('row_count', 0)} ticks)")

    # Save report
    report = {
        "generated_at": datetime.now().isoformat(),
        "raw_data_dir": str(raw_data),
        "total_cities": len(db_files),
        "cities_with_issues": sum(1 for r in all_results if not r["ok"]),
        "results": all_results,
    }

    report_path = Path("data") / "data_quality_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(f"Quality report saved to {report_path}")

    if any_failed:
        logger.error("Data quality check FAILED — some cities have issues")
        sys.exit(1)
    else:
        logger.info("Data quality check PASSED")


if __name__ == "__main__":
    main()
