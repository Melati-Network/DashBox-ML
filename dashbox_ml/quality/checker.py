"""Data quality checker with PASS / WARN / FAIL grading per city."""

import logging
import sqlite3
from pathlib import Path
from typing import Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


class QualityChecker:
    """Check quality of a single city SQLite database."""

    # Thresholds
    MIN_TICKS_PER_DAY = 100
    MIN_OBS_PER_DAY = 200
    MAX_NULL_PCT = 0.10
    MAX_GAP_HOURS = 6.0

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.city = db_path.stem
        self.issues: List[str] = []
        self.warnings: List[str] = []

    def run(self) -> Dict:
        """Run all quality checks and return graded report."""
        result = {
            "city": self.city,
            "db_file": str(self.db_path),
            "grade": "PASS",
            "issues": [],
            "warnings": [],
            "tables": {},
        }

        try:
            conn = sqlite3.connect(str(self.db_path))
            cursor = conn.cursor()

            # Check tables exist
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [r[0] for r in cursor.fetchall()]
            result["tables_found"] = tables

            required_tables = ["ticks", "observations", "forecast_snapshots", "resolutions"]
            for t in required_tables:
                if t not in tables:
                    self.issues.append(f"Missing table: {t}")

            # ── Ticks ───────────────────────────────────────────────────
            if "ticks" in tables:
                tick_report = self._check_ticks(conn)
                result["tables"]["ticks"] = tick_report

            # ── Observations ────────────────────────────────────────────
            if "observations" in tables:
                obs_report = self._check_observations(conn)
                result["tables"]["observations"] = obs_report

            # ── Forecasts ───────────────────────────────────────────────
            if "forecast_snapshots" in tables:
                fc_report = self._check_forecasts(conn)
                result["tables"]["forecasts"] = fc_report

            conn.close()

        except Exception as e:
            self.issues.append(f"Error reading DB: {e}")

        # Grade
        if self.issues:
            result["grade"] = "FAIL"
        elif self.warnings:
            result["grade"] = "WARN"
        else:
            result["grade"] = "PASS"

        result["issues"] = self.issues
        result["warnings"] = self.warnings
        return result

    def _check_ticks(self, conn: sqlite3.Connection) -> Dict:
        # D33 (2026-05-26): include `source` column if present, so the quality
        # report can show the C42 quote/trade/level distribution. Older DBs
        # missing the column get NULL for every row — handled below.
        cols = [r[1] for r in conn.execute("PRAGMA table_info(ticks)")]
        select_cols = "timestamp, best_bid, best_ask, bid_depth, ask_depth"
        if "source" in cols:
            select_cols += ", source"
        df = pd.read_sql_query(
            f"SELECT {select_cols} FROM ticks ORDER BY timestamp",
            conn,
            parse_dates=["timestamp"],
        )
        report = {"row_count": len(df)}

        if len(df) == 0:
            self.issues.append("ticks: no data")
            return report

        # Rate check
        days = max(1, (df["timestamp"].max() - df["timestamp"].min()).days)
        ticks_per_day = len(df) / days
        report["ticks_per_day"] = round(ticks_per_day, 1)
        if ticks_per_day < self.MIN_TICKS_PER_DAY:
            self.issues.append(
                f"ticks: {ticks_per_day:.0f}/day < {self.MIN_TICKS_PER_DAY}/day threshold"
            )

        # Gap check
        gaps = df["timestamp"].diff().dt.total_seconds() / 3600.0
        max_gap = gaps.max()
        report["max_gap_hours"] = round(max_gap, 2)
        if max_gap > self.MAX_GAP_HOURS:
            self.warnings.append(f"ticks: max gap {max_gap:.1f}h > {self.MAX_GAP_HOURS}h")

        # Price validity
        invalid = df[(df["best_bid"] <= 0) | (df["best_ask"] <= 0)]
        if len(invalid) > 0:
            self.issues.append(f"ticks: {len(invalid)} non-positive prices")

        spread_violations = df[df["best_ask"] < df["best_bid"]]
        if len(spread_violations) > 0:
            self.issues.append(f"ticks: {len(spread_violations)} ask < bid violations")

        # Null rate
        null_pct = df[["best_bid", "best_ask"]].isna().mean().mean()
        report["null_pct"] = round(null_pct, 4)
        if null_pct > self.MAX_NULL_PCT:
            self.issues.append(f"ticks: null rate {null_pct:.1%} > {self.MAX_NULL_PCT:.0%}")

        # D33: report C42 source distribution (informational; no fail).
        if "source" in df.columns:
            src_counts = df["source"].fillna("NULL").value_counts().to_dict()
            report["source_distribution"] = {
                k: int(v) for k, v in src_counts.items()
            }
            n_null = int(df["source"].isna().sum())
            if n_null > 0:
                self.warnings.append(
                    f"ticks: {n_null} rows with source=NULL — run "
                    "`python scripts/c42_backfill_source.py` (in dashbox repo) "
                    "to tag legacy rows"
                )
        else:
            self.warnings.append(
                "ticks: schema missing `source` column (pre-C42 DB) — run "
                "the collector with the current schema and the backfill "
                "script to upgrade"
            )

        return report

    def _check_observations(self, conn: sqlite3.Connection) -> Dict:
        df = pd.read_sql_query(
            "SELECT timestamp, temp_c FROM observations ORDER BY timestamp",
            conn,
            parse_dates=["timestamp"],
        )
        report = {"row_count": len(df)}

        if len(df) == 0:
            self.warnings.append("observations: no data")
            return report

        days = max(1, (df["timestamp"].max() - df["timestamp"].min()).days)
        obs_per_day = len(df) / days
        report["obs_per_day"] = round(obs_per_day, 1)
        if obs_per_day < self.MIN_OBS_PER_DAY:
            self.issues.append(
                f"observations: {obs_per_day:.0f}/day < {self.MIN_OBS_PER_DAY}/day threshold"
            )

        null_pct = df["temp_c"].isna().mean()
        report["null_pct"] = round(null_pct, 4)
        if null_pct > self.MAX_NULL_PCT:
            self.issues.append(f"observations: null rate {null_pct:.1%} > {self.MAX_NULL_PCT:.0%}")

        return report

    def _check_forecasts(self, conn: sqlite3.Connection) -> Dict:
        df = pd.read_sql_query(
            "SELECT fetched_at, ecmwf_peak, gfs_peak, icon_peak FROM forecast_snapshots ORDER BY fetched_at",
            conn,
            parse_dates=["fetched_at"],
        )
        report = {"row_count": len(df)}

        if len(df) == 0:
            self.warnings.append("forecasts: no data")
            return report

        missing_all = df[["ecmwf_peak", "gfs_peak", "icon_peak"]].isna().all(axis=1).sum()
        report["missing_all_models"] = int(missing_all)
        if missing_all > 0:
            self.warnings.append(f"forecasts: {missing_all} rows missing all models")

        return report
