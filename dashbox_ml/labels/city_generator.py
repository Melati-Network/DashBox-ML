"""CityLabelGenerator: per-city label computation with incremental cache.

Phase 3 of DuckDB + Per-City refactor.

Architecture:
  1. Read featured cache (pipeline/features/<city>_features.parquet)
  2. Query DuckDB resolutions table for winning_bin / actual_temp_c
  3. Merge resolutions with featured data on (market_type, target_date)
  4. Compute labels using same logic as LabelGenerator (exact parity)
  5. Cache to pipeline/labels/<city>_labels.parquet

Key differences from LabelGenerator:
  - Single-city data: merge_asof groups by [bin] only (no city column needed)
  - Incremental: detects last labeled timestamp, queries overlap+new rows
  - Reads from feature cache + DuckDB resolutions (not pre-aligned data)
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd

from dashbox_ml.labels.generator import LabelGenerator

logger = logging.getLogger(__name__)

# Overlap = max horizon + 1h buffer for 15-min snapshot granularity
DEFAULT_HORIZONS = ["1h", "2h", "4h"]
MAX_HORIZON = pd.Timedelta(hours=4)
LABEL_OVERLAP = MAX_HORIZON + pd.Timedelta(hours=1)


class CityLabelGenerator:
    """Generate labels for a single city, incrementally cached."""

    def __init__(
        self,
        city: str,
        duckdb_path: Path,
        feature_cache_dir: Path,
        label_cache_dir: Path,
        registry_dir: Path,
        return_horizons: Optional[List[str]] = None,
        drawdown_window: str = "2h",
        regime_thresholds: Optional[Dict[str, float]] = None,
    ):
        self.city = city
        self.duckdb_path = Path(duckdb_path)
        self.feature_cache_dir = Path(feature_cache_dir)
        self.label_cache_dir = Path(label_cache_dir)
        self.registry_dir = Path(registry_dir)
        self.overlap = LABEL_OVERLAP

        self.label_cache_dir.mkdir(parents=True, exist_ok=True)
        self.registry_dir.mkdir(parents=True, exist_ok=True)

        # Reuse LabelGenerator for the core labeling logic
        self.generator = LabelGenerator(
            return_horizons=return_horizons or DEFAULT_HORIZONS,
            drawdown_window=drawdown_window,
            regime_thresholds=regime_thresholds,
        )

    @property
    def feature_cache_path(self) -> Path:
        return self.feature_cache_dir / f"{self.city}_features.parquet"

    @property
    def label_cache_path(self) -> Path:
        return self.label_cache_dir / f"{self.city}_labels.parquet"

    @property
    def registry_path(self) -> Path:
        return self.registry_dir / "last_labeled.json"

    def run(self, force_full: bool = False) -> int:
        """Run label computation. Returns number of new rows written.

        Incremental by default: detects last labeled timestamp, loads frozen
        rows from label cache + new rows from feature cache, recomputes labels,
        and merges.
        """
        last_ts = self._get_last_cached_timestamp()

        since = None
        if not force_full and last_ts is not None:
            since = last_ts - self.overlap

        logger.info(
            f"[{self.city}] LabelGenerator: last_cached={last_ts}, since={since}"
        )

        # Read new feature rows
        new_features = self._read_features(since)
        if new_features.empty:
            logger.info(f"[{self.city}] No new rows to label.")
            return 0

        logger.info(
            f"[{self.city}] Read {len(new_features):,} feature rows from cache"
        )

        # Load frozen label rows (already labeled, used for forward lookups)
        frozen_labels = pd.DataFrame()
        if since is not None and self.label_cache_path.exists():
            cached = pd.read_parquet(self.label_cache_path)
            frozen_labels = cached[cached["timestamp"] < since].copy()
            logger.info(
                f"[{self.city}] Loaded {len(frozen_labels):,} frozen label rows"
            )

        # Combine frozen + new, then merge resolutions
        combined = pd.concat([frozen_labels, new_features], ignore_index=True)
        combined = self._merge_resolutions(combined)

        # Compute labels
        labeled = self._generate_labels(combined)

        labeled = labeled.sort_values(["timestamp", "bin"]).reset_index(drop=True)
        labeled.to_parquet(self.label_cache_path, index=False)

        # Count truly new rows
        if last_ts is not None:
            n_new = int((labeled["timestamp"] > last_ts).sum())
        else:
            n_new = len(labeled)

        self._update_registry()
        logger.info(f"[{self.city}] Wrote {n_new:,} truly new label rows")
        return n_new

    def _get_last_cached_timestamp(self) -> Optional[pd.Timestamp]:
        """Return latest timestamp in label cache, or None."""
        if not self.label_cache_path.exists():
            return None
        try:
            ts_series = pd.read_parquet(self.label_cache_path, columns=["timestamp"])[
                "timestamp"
            ]
            return pd.to_datetime(ts_series.max(), utc=True)
        except Exception as e:
            logger.warning(f"[{self.city}] Could not read cache timestamp: {e}")
            return None

    def _read_features(self, since: Optional[pd.Timestamp]) -> pd.DataFrame:
        """Read feature rows from cache where timestamp >= since."""
        if not self.feature_cache_path.exists():
            return pd.DataFrame()

        # Use Parquet predicate pushdown for efficient incremental reads
        # (only load rows >= since from disk, skipping unnecessary I/O).
        if since is not None:
            df = pd.read_parquet(
                self.feature_cache_path,
                filters=[[("timestamp", ">=", since)]],
            )
        else:
            df = pd.read_parquet(self.feature_cache_path)

        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        # Defensive: strip any existing label columns in case the feature cache
        # was accidentally saved from previously labeled data (should not happen
        # in normal flow, but harmless if it does).
        label_cols = [c for c in df.columns if c.startswith("label_")]
        if label_cols:
            df = df.drop(columns=label_cols)

        return df.reset_index(drop=True)

    def _merge_resolutions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Merge featured data with DuckDB resolutions for winning_bin / actual_temp."""
        if df.empty:
            return df

        # Drop any stale resolution columns from incremental frozen rows
        # so the merge doesn't create duplicate columns.
        for col in ["winning_bin", "resolved_actual_temp_c", "actual_temp_c"]:
            if col in df.columns:
                df = df.drop(columns=[col])

        # Read resolutions from DuckDB
        query = """
            SELECT
                market_type,
                target_date,
                winning_bin,
                actual_temp_c
            FROM resolutions
            WHERE city = ?
        """
        try:
            with duckdb.connect(str(self.duckdb_path)) as conn:
                res_df = conn.execute(query, [self.city]).fetchdf()
        except Exception as e:
            logger.warning(f"[{self.city}] Could not read resolutions: {e}")
            res_df = pd.DataFrame()

        if res_df.empty:
            df["winning_bin"] = np.nan
            df["resolved_actual_temp_c"] = np.nan
            return df

        # Normalize market_type casing to prevent silent join failures (D24)
        res_df["market_type"] = res_df["market_type"].str.lower()

        # target_date in DuckDB is DATE; in features it's datetime
        res_df["target_date"] = pd.to_datetime(res_df["target_date"], utc=True)
        df["target_date"] = pd.to_datetime(df["target_date"], utc=True)

        df = df.merge(
            res_df,
            on=["market_type", "target_date"],
            how="left",
        )
        # Rename to match old Aligner convention
        if "actual_temp_c" in df.columns:
            df = df.rename(columns={"actual_temp_c": "resolved_actual_temp_c"})
        return df

    def _generate_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute labels using LabelGenerator logic, adapted for single-city data.

        LabelGenerator.generate() sorts by [city, bin, timestamp] and groups
        by [city, bin]. Since our data is already single-city, we pass it
        through directly — the grouping still works correctly.
        """
        if df.empty:
            return df

        # CRITICAL: preserve row_id for _lookup_future_price alignment.
        # LabelGenerator.generate() does reset_index(drop=True), which destroys
        # the original index. We add row_id before calling generate() and
        # restore it after, so frozen rows keep their original positions.
        df["_row_id"] = df.index

        labeled = self.generator.generate(df)

        # Restore original order
        labeled = labeled.sort_values("_row_id").reset_index(drop=True)
        labeled = labeled.drop(columns=["_row_id"], errors="ignore")

        return labeled

    def _update_registry(self) -> None:
        """Update last_labeled.json registry."""
        registry = {}
        if self.registry_path.exists():
            try:
                registry = json.loads(self.registry_path.read_text())
            except Exception:
                registry = {}

        registry[self.city] = datetime.now(timezone.utc).isoformat()
        self.registry_path.write_text(json.dumps(registry, indent=2))

    def get_cached_df(self) -> pd.DataFrame:
        """Return full cached label dataframe for this city."""
        if not self.label_cache_path.exists():
            return pd.DataFrame()
        return pd.read_parquet(self.label_cache_path)
