"""Aligner core: fuse multi-frequency time-series into aligned snapshots."""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import numpy as np

from dashbox_ml.utils.db import read_tables
from dashbox_ml.utils.tick_filter import filter_quote_rows

logger = logging.getLogger(__name__)


class Aligner:
    """Aligner that reads per-city SQLite DBs and produces aligned_snapshots."""

    def __init__(
        self,
        raw_data_path: str,
        tables: Optional[List[str]] = None,
        observation_window_minutes: int = 2,
    ):
        self.raw_data_path = Path(raw_data_path)
        self.tables = tables or [
            "ticks",
            "observations",
            "forecast_snapshots",
            "forecast_hourly",
            "market_info",
            "bin_tokens",
            "resolutions",
            "midday_resolutions",
        ]
        self.observation_window_minutes = observation_window_minutes

    def process_city(self, db_path: Path) -> Optional[pd.DataFrame]:
        """Process a single city DB into aligned snapshots."""
        city = db_path.stem
        logger.info(f"Processing city: {city}")

        try:
            data = read_tables(db_path, self.tables)
        except Exception as e:
            logger.error(f"Failed to read {city}: {e}")
            return None

        # Validate required tables
        for required in ["ticks", "observations", "forecast_snapshots", "market_info", "bin_tokens"]:
            if required not in data or data[required].empty:
                logger.warning(f"{city}: missing or empty table '{required}', skipping.")
                return None

        ticks = data["ticks"].copy()
        observations = data["observations"].copy()
        forecast_snapshots = data["forecast_snapshots"].copy()
        forecast_hourly = data.get("forecast_hourly", pd.DataFrame()).copy()
        market_info = data["market_info"].copy()
        bin_tokens = data["bin_tokens"].copy()
        resolutions = data.get("resolutions", pd.DataFrame()).copy()
        midday_resolutions = data.get("midday_resolutions", pd.DataFrame()).copy()

        # Filter YES ticks and parse timestamps
        ticks = ticks[ticks["side"] == "YES"].copy()
        if ticks.empty:
            logger.warning(f"{city}: no YES ticks, skipping.")
            return None

        # D33 (2026-05-26): drop last_trade_price ghost rows and price_change
        # partials. Uses the C42 `source` column when present (preferred) and
        # falls back to structural signature for legacy un-backfilled rows.
        ticks = filter_quote_rows(ticks, city=city)
        if ticks.empty:
            logger.warning(f"{city}: no ticks after quote-row filter, skipping.")
            return None

        # Standard price-validity filter (orthogonal to quote-row filter:
        # rejects zero, negative, or crossed-book rows that survived the
        # ghost filter — e.g. placeholder bid=0/ask=1 with source='book').
        ticks = ticks[
            (ticks["best_bid"] > 0.001) &
            (ticks["best_ask"] > 0.001) &
            (ticks["best_ask"] >= ticks["best_bid"])
        ].copy()
        if ticks.empty:
            logger.warning(f"{city}: no ticks after price filter, skipping.")
            return None

        ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], format="ISO8601", utc=True)
        ticks = ticks.sort_values("timestamp").reset_index(drop=True)

        # Parse other timestamps
        observations["timestamp"] = pd.to_datetime(observations["timestamp"], format="ISO8601", utc=True)
        observations = observations.sort_values("timestamp")
        observations["obs_time"] = observations["timestamp"]

        if not forecast_snapshots.empty:
            forecast_snapshots["fetched_at"] = pd.to_datetime(forecast_snapshots["fetched_at"], format="ISO8601", utc=True)
            forecast_snapshots = forecast_snapshots.sort_values("fetched_at")
            forecast_snapshots["fc_time"] = forecast_snapshots["fetched_at"]

        if not resolutions.empty:
            resolutions["target_date"] = pd.to_datetime(resolutions["target_date"]).dt.date

        # --- Step 1: Join ticks with bin_tokens to get condition_id ---
        # bin_tokens: condition_id, bin, token_id_yes, token_id_no
        ticks = ticks.merge(
            bin_tokens[["condition_id", "bin", "token_id_yes"]],
            left_on=["token_id", "bin"],
            right_on=["token_id_yes", "bin"],
            how="left",
        )
        missing_tokens = ticks["condition_id"].isna().sum()
        if missing_tokens > 0:
            logger.warning(f"{city}: {missing_tokens}/{len(ticks)} ticks could not match bin_tokens.")
            ticks = ticks.dropna(subset=["condition_id"])

        if ticks.empty:
            logger.warning(f"{city}: no ticks after bin_tokens join, skipping.")
            return None

        # --- Step 2: Join with market_info for target_date, total_bins, market_type ---
        market_info["target_date"] = pd.to_datetime(market_info["target_date"]).dt.date
        market_info["market_type"] = market_info["market_type"].str.lower()
        ticks = ticks.merge(
            market_info[["condition_id", "market_type", "target_date", "total_bins"]],
            on="condition_id",
            how="left",
        )
        missing_market = ticks["target_date"].isna().sum()
        if missing_market > 0:
            logger.warning(f"{city}: {missing_market}/{len(ticks)} ticks could not match market_info.")
            ticks = ticks.dropna(subset=["target_date"])

        if ticks.empty:
            logger.warning(f"{city}: no ticks after market_info join, skipping.")
            return None

        # --- Step 3: As-of join observations ---
        aligned = pd.merge_asof(
            ticks,
            observations,
            on="timestamp",
            direction="backward",
            suffixes=("", "_obs"),
        )
        # Rename observation columns to obs_* prefix
        obs_cols = {
            "temp_c": "obs_temp",
            "humidity": "obs_humidity",
            "wind_kph": "obs_wind_kph",
            "apparent_temp_c": "obs_apparent_temp_c",
            "source": "obs_source",
            "cloudcover_pct": "obs_cloudcover",
            "shortwave_radiation": "obs_radiation",
            "precipitation_mm": "obs_precipitation",
            "pressure_msl": "obs_pressure",
        }
        aligned = aligned.rename(columns=obs_cols)
        aligned["obs_lag_minutes"] = (
            aligned["timestamp"] - aligned["obs_time"]
        ).dt.total_seconds() / 60.0
        aligned = aligned.drop(columns=["obs_time"], errors="ignore")

        # NOTE: obs_lag_minutes is kept as a soft feature for the model.
        # No hard filter is applied — the model learns from obs_recency.

        # --- Step 4: As-of join forecast_snapshots ---
        if not forecast_snapshots.empty:
            aligned = pd.merge_asof(
                aligned,
                forecast_snapshots,
                left_on="timestamp",
                right_on="fetched_at",
                direction="backward",
                suffixes=("", "_fc"),
            )
            # Rename forecast columns
            fc_cols = {
                "ecmwf_peak": "fc_ecmwf_peak",
                "gfs_peak": "fc_gfs_peak",
                "icon_peak": "fc_icon_peak",
                "peak_hour": "fc_peak_hour",
                "low_peak_hour": "fc_low_peak_hour",
                "hourly_count": "fc_hourly_count",
                "run_hour": "fc_run_hour",
                "age_hours": "fc_age_hours",
            }
            aligned = aligned.rename(columns=fc_cols)
            aligned["fc_lag_hours"] = (
                aligned["timestamp"] - aligned["fc_time"]
            ).dt.total_seconds() / 3600.0
            aligned = aligned.drop(columns=["fc_time"], errors="ignore")
            # snapshot_id from forecast_snapshots is the 'id' column
            if "id" in aligned.columns:
                aligned = aligned.rename(columns={"id": "fc_snapshot_id"})
        else:
            aligned["fc_snapshot_id"] = np.nan

        # --- Step 5: Join forecast_hourly for matching hour ---
        if not forecast_hourly.empty and not forecast_snapshots.empty:
            aligned["tick_hour"] = aligned["timestamp"].dt.hour
            aligned = aligned.merge(
                forecast_hourly,
                left_on=["fc_snapshot_id", "tick_hour"],
                right_on=["snapshot_id", "hour"],
                how="left",
                suffixes=("", "_fh"),
            )
            fh_cols = {
                "ecmwf_temp": "fc_hourly_ecmwf",
                "gfs_temp": "fc_hourly_gfs",
                "icon_temp": "fc_hourly_icon",
            }
            aligned = aligned.rename(columns=fh_cols)
            aligned = aligned.drop(columns=["snapshot_id", "hour_fh", "tick_hour"], errors="ignore")
        else:
            aligned["fc_hourly_ecmwf"] = np.nan
            aligned["fc_hourly_gfs"] = np.nan
            aligned["fc_hourly_icon"] = np.nan

        # --- Step 6: Join resolutions for ground truth ---
        if not resolutions.empty:
            aligned["target_date_dt"] = pd.to_datetime(aligned["target_date"]).dt.date
            resolutions["market_type"] = resolutions["market_type"].str.lower()
            aligned = aligned.merge(
                resolutions[["market_type", "target_date", "winning_bin", "actual_temp_c"]],
                left_on=["market_type", "target_date_dt"],
                right_on=["market_type", "target_date"],
                how="left",
                suffixes=("", "_res"),
            )
            aligned = aligned.drop(columns=["target_date_res", "target_date_dt"], errors="ignore")
            # Rename to prevent accidental feature leakage
            aligned = aligned.rename(columns={"actual_temp_c": "resolved_actual_temp_c"})
        else:
            aligned["winning_bin"] = np.nan
            aligned["actual_temp_c"] = np.nan

        # --- Step 7: Clean up and add city ---
        aligned["city"] = city

        # Drop intermediate columns we don't need
        drop_cols = [
            "id", "token_id", "token_id_yes", "token_id_no",
            "side", "condition_id", "fetched_at",
            "id_obs", "id_fc", "id_res",
        ]
        aligned = aligned.drop(columns=drop_cols, errors="ignore")

        # Ensure consistent column ordering
        core_cols = [
            "timestamp", "city", "bin", "market_type", "target_date", "total_bins",
            "best_bid", "best_ask", "bid_depth", "ask_depth",
            "obs_temp", "obs_humidity", "obs_wind_kph", "obs_apparent_temp_c",
            "obs_cloudcover", "obs_radiation", "obs_precipitation", "obs_pressure",
            "obs_lag_minutes", "obs_source",
            "fc_ecmwf_peak", "fc_gfs_peak", "fc_icon_peak",
            "fc_peak_hour", "fc_low_peak_hour", "fc_hourly_count",
            "fc_run_hour", "fc_age_hours", "fc_lag_hours",
            "fc_hourly_ecmwf", "fc_hourly_gfs", "fc_hourly_icon",
            "winning_bin", "actual_temp_c",
        ]
        existing_cols = [c for c in core_cols if c in aligned.columns]
        other_cols = [c for c in aligned.columns if c not in core_cols]
        aligned = aligned[existing_cols + other_cols]

        logger.info(f"{city}: produced {len(aligned)} aligned rows.")
        return aligned

    def process_all(
        self,
        city_list: Optional[List[str]] = None,
        chunk_size: int = 10,
    ) -> pd.DataFrame:
        """Process all cities and concatenate into a single DataFrame."""
        db_paths = sorted(self.raw_data_path.glob("*.db"))
        if city_list:
            db_paths = [p for p in db_paths if p.stem in city_list]

        if not db_paths:
            raise ValueError(f"No city DBs found in {self.raw_data_path}")

        logger.info(f"Found {len(db_paths)} city DBs to process.")

        all_frames = []
        for i, db_path in enumerate(db_paths):
            df = self.process_city(db_path)
            if df is not None and not df.empty:
                all_frames.append(df)

            if (i + 1) % chunk_size == 0:
                logger.info(f"Processed {i + 1}/{len(db_paths)} cities.")

        if not all_frames:
            raise RuntimeError("No aligned data produced from any city.")

        combined = pd.concat(all_frames, ignore_index=True)
        logger.info(f"Combined aligned data: {len(combined):,} rows x {len(combined.columns)} cols")
        return combined

    def save(self, df: pd.DataFrame, output_path: str) -> None:
        """Save aligned DataFrame to parquet."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False, engine="pyarrow")
        logger.info(f"Saved aligned data to {out}")
