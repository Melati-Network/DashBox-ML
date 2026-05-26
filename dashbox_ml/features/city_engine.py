"""CityFeatureEngine: per-city feature computation with DuckDB joins + incremental cache.

Phase 2 of DuckDB + Per-City refactor.

Architecture:
  1. Query DuckDB per-city DB using SQL ASOF JOINs (replicates aligner joins)
  2. Load result into pandas
  3. Apply observation lag filter (matches aligner)
  4. Compute features using FeatureFactory (exact parity with existing pipeline)
  5. Merge with incremental Parquet cache
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd

from dashbox_ml.features.factory import FeatureFactory

logger = logging.getLogger(__name__)

# Maximum rolling window used by FeatureFactory (used for overlap)
MAX_ROLLING_WINDOW = pd.Timedelta(hours=6)


class CityFeatureEngine:
    """Compute features for a single city, incrementally cached."""

    def __init__(
        self,
        city: str,
        duckdb_path: Path,
        cache_dir: Path,
        registry_dir: Path,
        observation_window_minutes: Optional[int] = None,
    ):
        self.city = city
        self.duckdb_path = Path(duckdb_path)
        self.cache_dir = Path(cache_dir)
        self.registry_dir = Path(registry_dir)
        # DEPRECATED: observation_window_minutes is no longer used as a hard
        # filter. obs_lag_minutes is kept as a soft feature for the model.
        self.observation_window_minutes = observation_window_minutes
        self.overlap = MAX_ROLLING_WINDOW

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.registry_dir.mkdir(parents=True, exist_ok=True)

        self.factory = FeatureFactory()

    @property
    def cache_path(self) -> Path:
        return self.cache_dir / f"{self.city}_features.parquet"

    @property
    def registry_path(self) -> Path:
        return self.registry_dir / "last_featured.json"

    def run(self, force_full: bool = False) -> int:
        """Run feature computation. Returns number of new rows written.

        Incremental by default: detects last cached timestamp, queries DuckDB
        for overlap+new rows, recomputes features, and merges with cache.

        Overlap strategy:
          - Query from DuckDB: rows >= last_ts - overlap (e.g. 6h).
          - Load frozen cache rows (< since) to provide history for rolling
            features at the overlap boundary.
          - Concatenate frozen + queried, run FeatureFactory on combined data.
          - Save all rows.  Frozen rows are unchanged, overlap+new rows have
            correct features because frozen rows supply the backward history.
        """
        last_ts = self._get_last_cached_timestamp()

        since = None
        if not force_full and last_ts is not None:
            since = last_ts - self.overlap

        logger.info(
            f"[{self.city}] FeatureEngine: last_cached={last_ts}, since={since}"
        )

        df = self._query_aligned(since)
        if df.empty:
            logger.info(f"[{self.city}] No new rows to feature.")
            return 0

        logger.info(f"[{self.city}] Queried {len(df):,} aligned rows from DuckDB")

        # Load frozen history from cache to provide backward-looking history
        # for rolling features at the overlap boundary.
        frozen_df = pd.DataFrame()
        if since is not None and self.cache_path.exists():
            cached = pd.read_parquet(self.cache_path)
            frozen_df = cached[cached["timestamp"] < since].copy()
            # Drop temporal-derived columns so FeatureFactory recomputes them
            # in the correct order (temporal before price_microstructure uses
            # hours_to_resolve for market_implied_vol).
            frozen_df = frozen_df.drop(
                columns=["hours_to_resolve", "days_to_resolve"],
                errors="ignore",
            )
            logger.info(
                f"[{self.city}] Loaded {len(frozen_df):,} frozen rows from cache"
            )

        # Combine frozen history + new data, then compute features
        combined = pd.concat([frozen_df, df], ignore_index=True)
        combined = self._prepare_for_factory(combined)
        combined = self.factory.transform(combined)

        combined = combined.sort_values(["timestamp", "bin"]).reset_index(drop=True)
        combined.to_parquet(self.cache_path, index=False)

        # Count truly new rows (timestamp strictly greater than last cached)
        if last_ts is not None:
            n_new = int((combined["timestamp"] > last_ts).sum())
        else:
            n_new = len(combined)

        self._update_registry()
        logger.info(f"[{self.city}] Wrote {n_new:,} truly new rows to cache")
        return n_new

    def _get_last_cached_timestamp(self) -> Optional[pd.Timestamp]:
        """Return the latest timestamp in the city's feature cache, or None."""
        if not self.cache_path.exists():
            return None
        try:
            # Fast path: read only the timestamp column, last row
            ts_series = pd.read_parquet(self.cache_path, columns=["timestamp"])[
                "timestamp"
            ]
            return pd.to_datetime(ts_series.max(), utc=True)
        except Exception as e:
            logger.warning(f"[{self.city}] Could not read cache timestamp: {e}")
            return None

    def _query_aligned(self, since: Optional[pd.Timestamp]) -> pd.DataFrame:
        """Query DuckDB for aligned snapshots (replicates aligner joins)."""
        since_str = since.isoformat() if since is not None else "1970-01-01T00:00:00+00:00"

        # D33 (2026-05-26): drop last_trade_price ghost rows (bid==ask in the
        # normal range) and price_change partial rows (one side NULL). Uses
        # the C42 `source` column when present (preferred); structural test
        # is the safety net for legacy NULL-source rows. Keep the existing
        # price-validity rules (orthogonal) below.
        query = """
        WITH
        ticks_filtered AS (
            SELECT
                city,
                timestamp,
                token_id,
                bin,
                side,
                best_bid,
                best_ask,
                bid_depth,
                ask_depth
            FROM ticks
            WHERE city = ?
              AND side = 'YES'
              AND best_bid IS NOT NULL
              AND best_ask IS NOT NULL
              AND NOT (best_bid = best_ask
                       AND best_bid > 0.001 AND best_bid < 0.999)
              AND (source IS NULL OR source = 'book')
              AND best_bid > 0.001
              AND best_ask > 0.001
              AND best_ask >= best_bid
              AND timestamp >= ?
        ),
        ticks_with_bin AS (
            SELECT t.*, b.condition_id
            FROM ticks_filtered t
            LEFT JOIN bin_tokens b
              ON t.token_id = b.token_id_yes AND t.bin = b.bin
            WHERE b.condition_id IS NOT NULL
        ),
        ticks_with_market AS (
            SELECT t.*, m.market_type, m.target_date, m.total_bins
            FROM ticks_with_bin t
            LEFT JOIN market_info m ON t.condition_id = m.condition_id
            WHERE m.target_date IS NOT NULL
        ),
        fc_issue AS (
            SELECT
                id,
                MIN(fetched_at) OVER (PARTITION BY city, forecast_content_hash) AS fc_issue_time
            FROM forecast_snapshots
            WHERE city = ? AND forecast_content_hash IS NOT NULL
        ),
        aligned AS (
            SELECT
                t.timestamp,
                t.city,
                t.bin,
                t.market_type,
                t.target_date,
                t.total_bins,
                t.best_bid,
                t.best_ask,
                t.bid_depth,
                t.ask_depth,
                o.temp_c AS obs_temp,
                o.humidity AS obs_humidity,
                o.wind_kph AS obs_wind_kph,
                o.apparent_temp_c AS obs_apparent_temp_c,
                o.source AS obs_source,
                o.cloudcover_pct AS obs_cloudcover,
                o.shortwave_radiation AS obs_radiation,
                o.precipitation_mm AS obs_precipitation,
                o.pressure_msl AS obs_pressure,
                o.timestamp AS obs_time,
                o.obs_valid_time AS obs_valid_time,
                f.fetched_at AS fc_fetched_at,
                f.forecast_content_hash AS fc_content_hash,
                fi.fc_issue_time,
                f.ecmwf_peak AS fc_ecmwf_peak,
                f.gfs_peak AS fc_gfs_peak,
                f.icon_peak AS fc_icon_peak,
                f.peak_hour AS fc_peak_hour,
                f.low_peak_hour AS fc_low_peak_hour,
                f.hourly_count AS fc_hourly_count,
                f.run_hour AS fc_run_hour,
                f.age_hours AS fc_age_hours,
                f.id AS fc_snapshot_id,
                fh.ecmwf_temp AS fc_hourly_ecmwf,
                fh.gfs_temp AS fc_hourly_gfs,
                fh.icon_temp AS fc_hourly_icon
            FROM ticks_with_market t
            ASOF LEFT JOIN observations o ON t.timestamp >= o.timestamp
            ASOF LEFT JOIN forecast_snapshots f ON t.timestamp >= f.fetched_at
            LEFT JOIN fc_issue fi ON f.id = fi.id
            LEFT JOIN forecast_hourly fh
              ON f.id = fh.snapshot_id
                 AND EXTRACT(HOUR FROM t.timestamp) = fh.hour
                 AND fh.city = t.city
        )
        SELECT * FROM aligned
        """

        with duckdb.connect(str(self.duckdb_path)) as conn:
            df = conn.execute(query, [self.city, since_str, self.city]).fetchdf()

        if df.empty:
            return df

        # Parse timestamps
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        if "obs_time" in df.columns:
            df["obs_time"] = pd.to_datetime(df["obs_time"], utc=True)
        if "obs_valid_time" in df.columns:
            df["obs_valid_time"] = pd.to_datetime(df["obs_valid_time"], utc=True)
        if "fc_fetched_at" in df.columns:
            df["fc_fetched_at"] = pd.to_datetime(df["fc_fetched_at"], utc=True)
        if "fc_issue_time" in df.columns:
            df["fc_issue_time"] = pd.to_datetime(df["fc_issue_time"], utc=True)
        if "target_date" in df.columns:
            df["target_date"] = pd.to_datetime(df["target_date"], utc=True)

        return df

    def _prepare_for_factory(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply aligner post-processing (lag as soft feature, derived columns)."""
        # Observation lag — row-wise COALESCE: obs_valid_time when available,
        # fall back to obs_time (write timestamp) for backward compat.
        if "obs_valid_time" in df.columns and "obs_time" in df.columns:
            valid_time = df["obs_valid_time"].fillna(df["obs_time"])
            df["obs_lag_minutes"] = (
                df["timestamp"] - valid_time
            ).dt.total_seconds() / 60.0
        elif "obs_time" in df.columns:
            df["obs_lag_minutes"] = (
                df["timestamp"] - df["obs_time"]
            ).dt.total_seconds() / 60.0
        else:
            df["obs_lag_minutes"] = pd.Series(dtype=float, index=df.index)

        # Forecast lag — row-wise COALESCE: fc_issue_time when available,
        # fall back to fc_fetched_at (write timestamp) for backward compat.
        if "fc_issue_time" in df.columns and "fc_fetched_at" in df.columns:
            fc_valid = df["fc_issue_time"].fillna(df["fc_fetched_at"])
            df["fc_lag_hours"] = (
                df["timestamp"] - fc_valid
            ).dt.total_seconds() / 3600.0
            df["fc_content_age_hours"] = df["fc_lag_hours"]  # soft feature replacing bogus fc_age_hours
        elif "fc_fetched_at" in df.columns:
            df["fc_lag_hours"] = (
                df["timestamp"] - df["fc_fetched_at"]
            ).dt.total_seconds() / 3600.0
            df["fc_content_age_hours"] = df["fc_lag_hours"]
        else:
            df["fc_lag_hours"] = pd.Series(dtype=float)
            df["fc_content_age_hours"] = pd.Series(dtype=float)

        # Drop intermediate columns not needed by FeatureFactory.
        # NOTE: obs_time, obs_valid_time, fc_fetched_at, and fc_issue_time are kept
        # in cache so that incremental runs can recompute lags.
        drop_cols = ["fc_snapshot_id"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

        return df.reset_index(drop=True)

    def _update_registry(self) -> None:
        """Update last_featured.json registry."""
        registry = {}
        if self.registry_path.exists():
            try:
                registry = json.loads(self.registry_path.read_text())
            except Exception:
                registry = {}

        registry[self.city] = datetime.now(timezone.utc).isoformat()
        self.registry_path.write_text(json.dumps(registry, indent=2))

    def get_cached_df(self) -> pd.DataFrame:
        """Return the full cached feature dataframe for this city."""
        if not self.cache_path.exists():
            return pd.DataFrame()
        return pd.read_parquet(self.cache_path)
