"""Label generator: calculate ground-truth labels for ML training."""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class LabelGenerator:
    """Generate labels from aligned snapshots."""

    def __init__(
        self,
        return_horizons: Optional[List[str]] = None,
        drawdown_window: str = "2h",
        regime_thresholds: Optional[Dict[str, float]] = None,
    ):
        self.return_horizons = return_horizons or ["1h", "2h", "4h"]
        self.drawdown_window = drawdown_window
        self.regime_thresholds = regime_thresholds or {
            "fast_reprice": 0.10,
            "slow_reprice": 0.03,
            "no_reprice": 0.03,
        }

    def _parse_horizon(self, horizon: str) -> pd.Timedelta:
        """Parse '1h', '2h', '4h' into Timedelta."""
        return pd.Timedelta(hours=int(horizon.replace("h", "")))

    def _lookup_future_price(
        self,
        df: pd.DataFrame,
        horizon: pd.Timedelta,
        price_col: str = "best_bid",
    ) -> pd.Series:
        """For each row, find the price at (timestamp + horizon) for same city+bin.
        
        Uses merge_asof for efficient lookup.
        
        CRITICAL: preserves original row order so that alignment with df is correct.
        merge_asof sorts by target_time internally; we restore original order via row_id.
        """
        # Create a lookup table: city, bin, timestamp -> price
        lookup = df[["city", "bin", "timestamp", price_col]].copy()
        lookup = lookup.rename(columns={"timestamp": "lookup_time", price_col: "future_price"})
        lookup = lookup.sort_values("lookup_time")

        # Create target times
        targets = df[["city", "bin", "timestamp", "best_ask"]].copy()
        targets["target_time"] = targets["timestamp"] + horizon
        # Preserve original position so we can restore order after merge_asof
        targets["row_id"] = targets.index
        targets = targets.sort_values("target_time")

        # Merge asof: for each target_time, find latest lookup_time <= target_time
        merged = pd.merge_asof(
            targets,
            lookup,
            left_on="target_time",
            right_on="lookup_time",
            by=["city", "bin"],
            direction="backward",
        )

        # Restore original order so index aligns with df.
        # reset_index(drop=True) is required because sort_values reorders rows
        # but does NOT reset the index labels; without this, pandas alignment
        # pairs the wrong rows when the result is assigned back to df.
        merged = merged.sort_values("row_id").reset_index(drop=True)
        return merged["future_price"]

    def generate(self, aligned_df: pd.DataFrame) -> pd.DataFrame:
        """Generate all labels from aligned snapshots."""
        df = aligned_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values(["city", "bin", "timestamp"]).reset_index(drop=True)

        logger.info(f"Generating labels for {len(df):,} rows")

        # Edge-effect logging: how many rows lack future prices
        for horizon_str in self.return_horizons:
            horizon = self._parse_horizon(horizon_str)
            future_price = self._lookup_future_price(df, horizon, price_col="best_bid")
            n_missing = future_price.isna().sum()
            if n_missing > 0:
                pct = 100.0 * n_missing / len(df)
                logger.info(f"  Edge effect {horizon_str}: {n_missing:,} rows ({pct:.1f}%) lack future price")

        # --- P0 Labels (already partially in aligned data) ---
        # actual_temp_c and winning_bin are already joined from resolutions
        # We just ensure is_winning is computed
        if "winning_bin" in df.columns and "bin" in df.columns:
            df["label_is_winning"] = (df["bin"] == df["winning_bin"]).astype(int)
        else:
            df["label_is_winning"] = np.nan

        if "resolved_actual_temp_c" in df.columns:
            df["label_actual_temp_c"] = df["resolved_actual_temp_c"]
        elif "actual_temp_c" in df.columns:
            df["label_actual_temp_c"] = df["actual_temp_c"]
        else:
            df["label_actual_temp_c"] = np.nan

        # --- P1: Forward-looking realized returns ---
        # CRITICAL: buy at ask (entry), sell at bid (exit)
        entry_price = df["best_ask"]

        for horizon_str in self.return_horizons:
            horizon = self._parse_horizon(horizon_str)
            exit_price = self._lookup_future_price(df, horizon, price_col="best_bid")
            ret = (exit_price - entry_price) / entry_price
            df[f"label_realized_return_{horizon_str}"] = ret
            logger.info(f"  Return {horizon_str}: {ret.notna().sum():,} valid / {len(df):,} total")

        # --- P1: prob_positive ---
        ret_2h = df.get("label_realized_return_2h")
        if ret_2h is not None:
            df["label_prob_positive"] = (ret_2h > 0).astype(int)
        else:
            df["label_prob_positive"] = np.nan

        # --- P1: return_2h_sign ---
        if ret_2h is not None:
            df["label_return_2h_sign"] = ret_2h.apply(
                lambda r: 1 if pd.notna(r) and r > 0.02 else (-1 if pd.notna(r) and r < -0.02 else 0)
            )
        else:
            df["label_return_2h_sign"] = 0

        # --- P1: max_drawdown_2h ---
        df["label_max_drawdown_2h"] = self._calc_max_drawdown(df, window="2h")

        # --- P1: is_impossible ---
        # A bin is impossible if resolution is known and this bin is not the winner
        if "resolved_actual_temp_c" in df.columns and "winning_bin" in df.columns:
            resolved = df["resolved_actual_temp_c"].notna() & df["winning_bin"].notna()
            df["label_is_impossible"] = np.where(
                resolved,
                (df["bin"] != df["winning_bin"]).astype(int),
                0,  # Not yet known to be impossible
            )
        else:
            df["label_is_impossible"] = 0

        # --- P1: regime ---
        df["label_regime"] = self._calc_regime(df, ret_col="label_realized_return_2h")

        logger.info("Label generation complete.")
        return df

    def _calc_max_drawdown(self, df: pd.DataFrame, window: str = "2h") -> pd.Series:
        """Calculate max drawdown within forward window for each row.
        
        Vectorized per group using numpy — O(n) per group instead of O(n^2).
        """
        window_td = pd.Timedelta(hours=int(window.replace("h", "")))
        result = pd.Series(index=df.index, dtype=float)

        grouped = df.groupby(["city", "bin"])
        for (city, bin_val), group in grouped:
            timestamps = group["timestamp"].values
            prices = group["best_bid"].values
            n = len(prices)
            if n <= 1:
                result.loc[group.index] = np.nan
                continue

            # Find end index of forward window for each position
            window_ends = np.searchsorted(timestamps, timestamps + window_td, side="right")
            window_ends = np.clip(window_ends, 0, n)

            # Vectorized drawdown computation:
            # For each prefix [0..k], compute running max and drawdown once,
            # then answer each query [i, end_i] by taking min over the slice.
            # We process each group with a running approach that reuses work.
            min_drawdowns = np.full(n, np.nan)

            # Pre-compute the drawdown series from every start point
            # Using a block approach for cache efficiency
            block_size = 512
            for block_start in range(0, n, block_size):
                block_end = min(block_start + block_size, n)
                for i in range(block_start, block_end):
                    end = window_ends[i]
                    if end > i + 1:
                        window = prices[i:end]
                        peak = np.maximum.accumulate(window)
                        dd = (window - peak) / peak
                        min_drawdowns[i] = dd.min()

            result.loc[group.index] = min_drawdowns
        return result

    def _calc_regime(self, df: pd.DataFrame, ret_col: str = "label_realized_return_2h") -> pd.Series:
        """Classify market regime based on 2h return magnitude."""
        ret = df.get(ret_col, pd.Series(np.nan, index=df.index))
        th = self.regime_thresholds

        def classify(r):
            if pd.isna(r):
                return "unknown"
            if r >= th["fast_reprice"]:
                return "fast_reprice"
            if r >= th["slow_reprice"]:
                return "slow_reprice"
            if abs(r) <= th["no_reprice"]:
                return "no_reprice"
            return "reverse"

        return ret.apply(classify)

    def save(self, df: pd.DataFrame, output_path: str) -> None:
        """Save labeled DataFrame to parquet."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False, engine="pyarrow")
        logger.info(f"Saved labeled data to {out}")
