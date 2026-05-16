#!/usr/bin/env python
"""Benchmark for Sprint 5 performance optimizations."""

import time
import numpy as np
import pandas as pd


def _calc_max_drawdown_old(df, window="2h"):
    """Original O(n^2) implementation."""
    window_td = pd.Timedelta(hours=int(window.replace("h", "")))
    result = pd.Series(index=df.index, dtype=float)
    grouped = df.groupby(["city", "bin"])
    for (city, bin_val), group in grouped:
        timestamps = group["timestamp"].values
        prices = group["best_bid"].values
        for i, ts in enumerate(timestamps):
            mask = (timestamps >= ts) & (timestamps <= ts + window_td)
            window_prices = prices[mask]
            if len(window_prices) > 1:
                peak = np.maximum.accumulate(window_prices)
                drawdowns = (window_prices - peak) / peak
                result.loc[group.index[i]] = np.min(drawdowns)
            else:
                result.loc[group.index[i]] = np.nan
    return result


def _calc_max_drawdown_new(df, window="2h"):
    """New block-vectorized implementation."""
    from dashbox_ml.labels.generator import LabelGenerator
    gen = LabelGenerator()
    return gen._calc_max_drawdown(df, window=window)


def benchmark_drawdown():
    print("=" * 60)
    print("Benchmark: _calc_max_drawdown")
    print("=" * 60)

    for n in [100, 500, 1000, 2000]:
        # Synthetic: 1 city, 1 bin, n rows, 1-minute spacing
        df = pd.DataFrame({
            "city": ["A"] * n,
            "bin": [1] * n,
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC"),
            "best_bid": np.cumsum(np.random.randn(n) * 0.01) + 0.5,
        })

        t0 = time.time()
        old_result = _calc_max_drawdown_old(df)
        t_old = time.time() - t0

        t0 = time.time()
        new_result = _calc_max_drawdown_new(df)
        t_new = time.time() - t0

        # Verify identical output (within tolerance)
        diff = (old_result.fillna(0) - new_result.fillna(0)).abs().max()
        status = "PASS" if diff < 1e-9 else "FAIL"

        speedup = t_old / t_new if t_new > 0 else float("inf")
        print(f"  n={n:5d}: old={t_old:.4f}s  new={t_new:.4f}s  speedup={speedup:.1f}x  max_diff={diff:.2e}  [{status}]")


def benchmark_rolling():
    print("\n" + "=" * 60)
    print("Benchmark: FeatureFactory rolling (batch vs individual)")
    print("=" * 60)

    from dashbox_ml.features.factory import FeatureFactory

    for n in [100, 500, 1000, 2000]:
        df = pd.DataFrame({
            "city": ["A"] * n,
            "bin": [1] * n,
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC"),
            "mid_price": np.cumsum(np.random.randn(n) * 0.01) + 0.5,
            "obs_temp": np.cumsum(np.random.randn(n) * 0.1) + 20.0,
            "obs_pressure": np.cumsum(np.random.randn(n) * 0.5) + 1013.0,
            "fc_consensus": np.cumsum(np.random.randn(n) * 0.1) + 20.0,
        })

        factory = FeatureFactory()

        # Batch path (current)
        t0 = time.time()
        batch_result = factory._compute_all_rolling(df.copy())
        t_batch = time.time() - t0

        # Individual path (simulate old approach)
        t0 = time.time()
        indiv = df.copy()
        indiv = factory._rolling_group_feature(indiv, "mid_price", "price_velocity_1h", window="1h", agg="slope")
        indiv = factory._rolling_group_feature(indiv, "mid_price", "price_volatility_1h", window="1h", agg="std")
        indiv = factory._rolling_group_feature(indiv, "mid_price", "price_mean_1h", window="1h", agg="mean")
        indiv = factory._rolling_group_feature(indiv, "obs_temp", "obs_velocity_1h", window="1h", agg="slope")
        indiv = factory._rolling_group_feature(indiv, "obs_temp", "obs_velocity_3h", window="3h", agg="slope")
        indiv = factory._rolling_group_feature(indiv, "obs_temp", "obs_acceleration", window="1h", agg="diff_velocity")
        indiv = factory._rolling_group_feature(indiv, "obs_pressure", "pressure_trend_6h", window="6h", agg="diff")
        indiv = factory._rolling_group_feature(indiv, "fc_consensus", "fc_trend_3h", window="3h", agg="diff")
        t_indiv = time.time() - t0

        speedup = t_indiv / t_batch if t_batch > 0 else float("inf")
        print(f"  n={n:5d}: individual={t_indiv:.4f}s  batch={t_batch:.4f}s  speedup={speedup:.1f}x")


if __name__ == "__main__":
    benchmark_drawdown()
    benchmark_rolling()
