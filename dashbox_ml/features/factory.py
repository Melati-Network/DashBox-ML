"""Feature Factory v1: transform aligned+labeled data into model-ready features."""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class FeatureFactory:
    """Generate model-ready features from aligned snapshots."""

    def __init__(self, enabled_groups: Optional[Dict[str, bool]] = None):
        self.enabled = enabled_groups or {
            "price_microstructure": True,
            "weather": True,
            "forecast": True,
            "cross_context": True,
            "bin_specific": True,
            "temporal": True,
        }

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Main entry point: return featured DataFrame."""
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values(["city", "bin", "timestamp"]).reset_index(drop=True)

        logger.info(f"FeatureFactory: input {len(df):,} rows x {len(df.columns)} cols")

        # Ensure required base columns exist
        required = ["city", "bin", "timestamp", "best_bid", "best_ask"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        if self.enabled.get("price_microstructure", True):
            df = self._price_microstructure(df)
        if self.enabled.get("weather", True):
            df = self._weather_features(df)
        if self.enabled.get("forecast", True):
            df = self._forecast_features(df)
        if self.enabled.get("cross_context", True):
            df = self._cross_context_features(df)
        if self.enabled.get("bin_specific", True):
            df = self._bin_specific_features(df)
        if self.enabled.get("temporal", True):
            df = self._temporal_features(df)

        # Drop raw columns that shouldn't be fed to model
        # (keep labels and key identifiers)
        logger.info(f"FeatureFactory: output {len(df):,} rows x {len(df.columns)} cols")
        return df

    # ------------------------------------------------------------------ #
    # A. Price / Market Microstructure
    # ------------------------------------------------------------------ #
    def _price_microstructure(self, df: pd.DataFrame) -> pd.DataFrame:
        df["mid_price"] = (df["best_bid"] + df["best_ask"]) / 2.0
        df["spread"] = df["best_ask"] - df["best_bid"]
        df["spread_pct"] = df["spread"] / df["mid_price"]

        # Depth features
        bid_depth = df["bid_depth"].fillna(0)
        ask_depth = df["ask_depth"].fillna(0)
        total_depth = bid_depth + ask_depth
        df["depth_imbalance"] = np.where(
            total_depth > 0,
            (bid_depth - ask_depth) / total_depth,
            0.0,
        )
        df["book_imbalance"] = np.where(
            total_depth > 0,
            bid_depth / total_depth,
            0.5,
        )
        bid_ask_ratio = np.where(ask_depth > 0, bid_depth / ask_depth, 1.0)
        # D25: Cap depth imbalance ratio to max 10x (bounds: 0.1 to 10.0) to neutralize spoofing walls
        df["bid_ask_ratio"] = np.clip(bid_ask_ratio, 0.1, 10.0)

        # All rolling features computed in a single groupby pass for efficiency
        df = self._compute_all_rolling(df)

        # Acceleration = change in velocity (depends on price_velocity_1h already computed)
        df = self._rolling_group_feature(df, "price_velocity_1h", "price_acceleration", window="1h", agg="diff")

        # Market-implied vol = spread_pct * sqrt(hours_to_resolve)
        if "hours_to_resolve" in df.columns:
            df["market_implied_vol"] = df["spread_pct"] * np.sqrt(df["hours_to_resolve"].clip(lower=0.01))
        else:
            df["market_implied_vol"] = df["spread_pct"]

        # Volume proxy = depth * mid_price
        df["volume_proxy"] = total_depth * df["mid_price"]

        return df

    # ------------------------------------------------------------------ #
    # B. Weather Features
    # ------------------------------------------------------------------ #
    def _weather_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Raw obs features (already present with obs_ prefix)
        # Derived deltas and velocities
        # Dew point delta
        if "obs_apparent_temp_c" in df.columns:
            df["dew_point_delta"] = df["obs_temp"] - df["obs_apparent_temp_c"]
        else:
            df["dew_point_delta"] = np.nan

        # Heat budget proxy
        cloud = df.get("obs_cloudcover", pd.Series(np.nan, index=df.index)).fillna(0)
        radiation = df.get("obs_radiation", pd.Series(np.nan, index=df.index)).fillna(0)
        wind = df.get("obs_wind_kph", pd.Series(np.nan, index=df.index)).fillna(0)
        df["heat_budget_proxy"] = radiation * (1 - cloud / 100.0) - wind * 0.5

        # Pressure trend
        # Observation recency (inverse of lag)
        df["obs_recency"] = 1.0 / (df.get("obs_lag_minutes", pd.Series(1.0, index=df.index)).clip(lower=1.0))

        return df

    # ------------------------------------------------------------------ #
    # C. Forecast Features
    # ------------------------------------------------------------------ #
    def _forecast_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Consensus and disagreement
        ecmwf = df.get("fc_ecmwf_peak", pd.Series(np.nan, index=df.index))
        gfs = df.get("fc_gfs_peak", pd.Series(np.nan, index=df.index))
        icon = df.get("fc_icon_peak", pd.Series(np.nan, index=df.index))

        df["fc_consensus"] = pd.concat([ecmwf, gfs, icon], axis=1).mean(axis=1, skipna=True)
        df["fc_disagreement"] = pd.concat([ecmwf, gfs, icon], axis=1).std(axis=1, skipna=True)
        df["fc_reliability"] = 1.0 / (1.0 + df["fc_disagreement"].fillna(0))

        # Delta obs vs forecast
        df["delta_obs_fc"] = df.get("obs_temp", np.nan) - df["fc_consensus"]

        # Delta forecast vs bin threshold (need bin threshold)
        if "bin" in df.columns:
            # Simple proxy: bin is the threshold
            df["delta_fc_bin"] = df["fc_consensus"] - df["bin"]
            df["delta_obs_bin"] = df.get("obs_temp", np.nan) - df["bin"]
        else:
            df["delta_fc_bin"] = np.nan
            df["delta_obs_bin"] = np.nan

        # Delta between models
        df["delta_ecmwf_gfs"] = ecmwf - gfs
        df["delta_ecmwf_icon"] = ecmwf - icon
        df["delta_gfs_icon"] = gfs - icon

        fc_age = df.get("fc_age_hours", pd.Series(0.0, index=df.index))
        df["fc_age_sqrt"] = np.sqrt(fc_age.clip(lower=0.0))
        df["fc_age_squared"] = fc_age ** 2

        return df

    # ------------------------------------------------------------------ #
    # D. Cross / Context Features
    # ------------------------------------------------------------------ #
    def _cross_context_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Price vs forecast gap
        df["price_vs_fc"] = df["mid_price"] - df["fc_consensus"]
        df["price_vs_obs"] = df["mid_price"] - df.get("obs_temp", np.nan)

        # Interaction: weather momentum x market momentum
        df["obs_vel_x_price_vel"] = df.get("obs_velocity_1h", 0) * df.get("price_velocity_1h", 0)

        # Interaction: forecast disagreement x spread
        df["fc_disagreement_x_spread"] = df["fc_disagreement"] * df["spread_pct"]

        # Climatology z-score (placeholder — skip if no climatology table)
        df["climatology_zscore"] = np.nan

        return df

    # ------------------------------------------------------------------ #
    # E. Bin-specific Features
    # ------------------------------------------------------------------ #
    def _bin_specific_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["bin_normalized"] = np.where(
            df.get("total_bins", 1) > 0,
            df["bin"] / df["total_bins"],
            0.0,
        )

        # Distance to consensus and observation
        df["bin_dist_consensus"] = np.abs(df["bin"] - df["fc_consensus"])
        df["bin_dist_obs"] = np.abs(df["bin"] - df.get("obs_temp", np.nan))

        # Is bin above/below observation
        df["bin_above_obs"] = (df["bin"] > df.get("obs_temp", np.nan)).astype(int)
        df["bin_above_fc"] = (df["bin"] > df["fc_consensus"]).astype(int)

        return df

    # ------------------------------------------------------------------ #
    # F. Temporal Features
    # ------------------------------------------------------------------ #
    def _temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        ts = df["timestamp"]
        hour = ts.dt.hour + ts.dt.minute / 60.0

        df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

        day_of_year = ts.dt.dayofyear
        df["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365)
        df["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365)

        df["day_of_week"] = ts.dt.dayofweek
        df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
        df["is_morning"] = ((hour >= 6) & (hour < 12)).astype(int)
        df["is_afternoon"] = ((hour >= 12) & (hour < 18)).astype(int)
        df["is_evening"] = ((hour >= 18) & (hour < 22)).astype(int)
        df["is_night"] = ((hour < 6) | (hour >= 22)).astype(int)

        # Time to resolve (if target_date and city available)
        if "target_date" in df.columns and "city" in df.columns:
            import yaml
            try:
                # Load city timezone mappings
                root_dir = Path(__file__).resolve().parents[2]
                yaml_path = root_dir / "config" / "cities.yaml"
                with open(yaml_path, "r") as f:
                    cities_config = yaml.safe_load(f)
                city_tz = {city: info["timezone"] for city, info in cities_config["cities"].items()}
            except Exception as e:
                logger.warning(f"Failed to load config/cities.yaml in FeatureFactory: {e}. Falling back to UTC.")
                city_tz = {}

            hours_res_series = pd.Series(np.nan, index=df.index, dtype=float)
            days_res_series = pd.Series(np.nan, index=df.index, dtype=float)

            for city_name, group in df.groupby("city"):
                tz = city_tz.get(city_name, "UTC")
                ts_local = group["timestamp"].dt.tz_convert(tz)
                
                # target_date is a local naive date. Local resolution time is local midnight at the END of the target date.
                # E.g. target_date 2026-05-15 resolves at 2026-05-16 00:00:00 local time.
                target_date_local = pd.to_datetime(group["target_date"])
                if target_date_local.dt.tz is not None:
                    target_date_local = target_date_local.dt.tz_localize(None)
                resolve_dt_local = target_date_local + pd.Timedelta(days=1)
                resolve_dt_local = resolve_dt_local.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")

                time_diff = resolve_dt_local - ts_local
                hours_res_series.loc[group.index] = time_diff.dt.total_seconds() / 3600.0
                days_res_series.loc[group.index] = time_diff.dt.total_seconds() / 86400.0

            df["hours_to_resolve"] = hours_res_series
            df["days_to_resolve"] = days_res_series
        elif "target_date" in df.columns:
            # Fallback when city is absent
            target_dt = pd.to_datetime(df["target_date"], utc=True)
            df["hours_to_resolve"] = (target_dt - ts).dt.total_seconds() / 3600.0
            df["days_to_resolve"] = (target_dt - ts).dt.total_seconds() / 86400.0
        else:
            df["hours_to_resolve"] = np.nan
            df["days_to_resolve"] = np.nan

        return df

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _rolling_group_feature(
        self,
        df: pd.DataFrame,
        col: str,
        out_col: str,
        window: str,
        agg: str = "mean",
    ) -> pd.DataFrame:
        """Compute a time-based rolling feature within each (city, bin) group.
        
        Uses pandas time-based rolling on DatetimeIndex for consistent
        window duration regardless of tick frequency.
        
        agg options: mean, std, slope, diff, diff_velocity
        """
        if col not in df.columns:
            df[out_col] = np.nan
            return df

        # Use window string directly (e.g. "1h") — pandas time-based rolling accepts this
        time_window = window

        results = []

        for (city, bin_val), group in df.groupby(["city", "bin"]):
            group = group.sort_values("timestamp")
            ts_index = pd.DatetimeIndex(group["timestamp"])
            vals = pd.Series(group[col].astype(float).values, index=ts_index)

            if agg == "mean":
                rolled = vals.rolling(time_window, min_periods=2).mean()
            elif agg == "std":
                rolled = vals.rolling(time_window, min_periods=2).std()
            elif agg == "slope":
                rolled = self._fast_time_slope(vals, ts_index, time_window)
            elif agg == "diff":
                rolled = self._time_diff(vals, ts_index, time_window)
            elif agg == "diff_velocity":
                velocity = self._fast_time_slope(vals, ts_index, time_window)
                rolled = velocity - velocity.shift(1)
            else:
                rolled = pd.Series(np.nan, index=ts_index)

            group[out_col] = rolled.values
            results.append(group)

        return pd.concat(results).sort_index()

    def _compute_all_rolling(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute all rolling features in a single groupby pass per (city, bin).
        
        Batches ~12 rolling feature computations into one loop to avoid
        repeated groupby/sort/concat overhead.
        """
        # Define all rolling features to compute: (source_col, output_col, window, agg)
        rolling_specs = []
        if self.enabled.get("price_microstructure", True):
            rolling_specs.extend([
                ("mid_price", "price_velocity_1h", "1h", "slope"),
                ("mid_price", "price_volatility_1h", "1h", "std"),
                ("mid_price", "price_mean_1h", "1h", "mean"),
            ])
        if self.enabled.get("weather", True):
            rolling_specs.extend([
                ("obs_temp", "obs_velocity_1h", "1h", "slope"),
                ("obs_temp", "obs_velocity_3h", "3h", "slope"),
                ("obs_temp", "obs_acceleration", "1h", "diff_velocity"),
                ("obs_pressure", "pressure_trend_6h", "6h", "diff"),
            ])
        if self.enabled.get("forecast", True):
            rolling_specs.extend([
                ("fc_consensus", "fc_trend_3h", "3h", "diff"),
            ])

        # Filter to specs where source column exists
        rolling_specs = [
            spec for spec in rolling_specs
            if spec[0] in df.columns
        ]

        if not rolling_specs:
            return df

        results = []
        for (city, bin_val), group in df.groupby(["city", "bin"]):
            group = group.sort_values("timestamp")
            ts_index = pd.DatetimeIndex(group["timestamp"])

            for src_col, out_col, window, agg in rolling_specs:
                vals = pd.Series(group[src_col].astype(float).values, index=ts_index)

                if agg == "mean":
                    rolled = vals.rolling(window, min_periods=2).mean()
                elif agg == "std":
                    rolled = vals.rolling(window, min_periods=2).std()
                elif agg == "slope":
                    rolled = self._fast_time_slope(vals, ts_index, window)
                elif agg == "diff":
                    rolled = self._time_diff(vals, ts_index, window)
                elif agg == "diff_velocity":
                    velocity = self._fast_time_slope(vals, ts_index, window)
                    rolled = velocity - velocity.shift(1)
                else:
                    rolled = pd.Series(np.nan, index=ts_index)

                group[out_col] = rolled.values

            results.append(group)

        return pd.concat(results).sort_index()

    @staticmethod
    def _fast_time_slope(values: pd.Series, timestamps: pd.DatetimeIndex, time_window: str) -> pd.Series:
        """Compute slope over a time window using actual elapsed time."""
        s = pd.Series(values.values, index=timestamps)
        
        # Find value at approximately time_window ago using asof lookup
        shifted_idx = timestamps - pd.Timedelta(time_window)
        pos = s.index.searchsorted(shifted_idx)
        pos = np.clip(pos - 1, 0, len(s) - 1)
        prev_vals = s.iloc[pos].values
        
        # Mask out points before the first timestamp
        mask = shifted_idx >= s.index[0]
        prev_vals = np.where(mask, prev_vals, np.nan)
        
        # Actual elapsed time between current and previous value
        actual_dt = (timestamps - s.index[pos]).total_seconds() / 3600.0
        slope = (s.values - prev_vals) / np.where(actual_dt > 0, actual_dt, np.nan)
        
        valid = (~np.isnan(s.values)) & (~np.isnan(prev_vals)) & (actual_dt > 0)
        return pd.Series(np.where(valid, slope, np.nan), index=timestamps)

    @staticmethod
    def _time_diff(values: pd.Series, timestamps: pd.DatetimeIndex, time_window: str) -> pd.Series:
        """Compute difference between current and value at approximately t-window."""
        s = pd.Series(values.values, index=timestamps)
        shifted_idx = timestamps - pd.Timedelta(time_window)
        pos = s.index.searchsorted(shifted_idx)
        pos = np.clip(pos - 1, 0, len(s) - 1)
        prev_vals = s.iloc[pos].values
        mask = shifted_idx >= s.index[0]
        prev_vals = np.where(mask, prev_vals, np.nan)
        diff = s.values - prev_vals
        valid = (~np.isnan(s.values)) & (~np.isnan(prev_vals))
        return pd.Series(np.where(valid, diff, np.nan), index=timestamps)

    def save(self, df: pd.DataFrame, output_path: str) -> None:
        """Save featured DataFrame to parquet."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False, engine="pyarrow")
        logger.info(f"Saved featured data to {out}")
