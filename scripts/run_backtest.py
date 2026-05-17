#!/usr/bin/env python
"""Run the backtest stage."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from dashbox_ml.backtest.engine import BacktestEngine
from dashbox_ml.utils.config import load_config
from dashbox_ml.utils.cost_model import resolve_rates


def _sample_decisions(n: int = 20) -> pd.DataFrame:
    """Generate synthetic decisions for --sample mode."""
    np.random.seed(42)
    timestamps = pd.date_range("2024-01-01", periods=n, freq="30min", tz="UTC")
    returns = np.random.choice([0.15, -0.08, 0.20, -0.05, 0.10, -0.12, 0.25, -0.03], size=n)
    return pd.DataFrame({
        "timestamp": timestamps,
        "city": ["amsterdam"] * n,
        "bin": [20] * n,
        "signal": ["BUY_YES"] * n,
        "best_bid": [0.18] * n,
        "best_ask": [0.20] * n,
        "bid_depth": [200] * n,
        "ask_depth": [200] * n,
        "spread_pct": [0.10] * n,
        "net_edge": [0.15] * n,
        "label_realized_return_2h": returns,
    })


def main():
    parser = argparse.ArgumentParser(description="Run the backtest stage")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--sample", action="store_true", help="Run on synthetic sample data")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    logger = logging.getLogger(__name__)

    if args.sample:
        logger.info("Running backtest on synthetic sample data")
        df = _sample_decisions(20)
        output_dir = "data/backtest"
        output_path = Path(output_dir) / "backtest_sample.parquet"
        bt_config = {}
        inf_cost = {}
    else:
        config = load_config(args.config)
        decisions_path = Path(config.paths["decisions"]) / "decisions_v1.parquet"
        output_dir = config.paths["backtest"]
        output_path = Path(output_dir) / "backtest_v1.parquet"

        logger.info(f"Loading decisions from {decisions_path}")
        df = pd.read_parquet(decisions_path)

        # Merge with labels for realized returns
        labels_path = Path(config.paths["labels"]) / config.get("labels", {}).get("output_name", "labels.parquet")
        if labels_path.exists():
            labels = pd.read_parquet(labels_path)
            label_cols = ["timestamp", "city", "bin", "label_realized_return_2h"]
            available_cols = [c for c in label_cols if c in labels.columns]
            # Prevent column collision: drop existing label cols before merge
            for col in available_cols:
                if col in df.columns and col not in ["timestamp", "city", "bin"]:
                    df = df.drop(columns=[col])
            df = df.merge(labels[available_cols], on=["timestamp", "city", "bin"], how="left")
            logger.info(f"Merged labels from {labels_path}")

        # Determine out-of-sample period
        df = df.sort_values("timestamp").reset_index(drop=True)
        training_cfg = config.get("training", {})
        adaptive = training_cfg.get("adaptive_window", True)
        test_days = training_cfg.get("rolling_test_days", 7)
        min_train_days = training_cfg.get("min_train_days", 7)
        split_ratio = training_cfg.get("time_split_ratio", 0.7)

        min_ts = df["timestamp"].min()
        max_ts = df["timestamp"].max()
        data_span_days = (max_ts - min_ts).total_seconds() / 86400.0

        if adaptive and data_span_days > (test_days + min_train_days):
            oos_start = max_ts - pd.Timedelta(days=test_days)
            df = df[df["timestamp"] >= oos_start].copy()
            logger.info(f"Backtesting on last WF CV test fold: {len(df):,} rows ({df['timestamp'].min()} -> {df['timestamp'].max()})")
        else:
            split_ts = df["timestamp"].quantile(split_ratio)
            df = df[df["timestamp"] > split_ts].copy()
            logger.info(f"Backtesting on time-split test set: {len(df):,} rows ({df['timestamp'].min()} -> {df['timestamp'].max()})")

        bt_config = config.get("backtest", {})
        inf_cost = config.get("inference", {})

    # D14: backtest uses the SAME venue cost model as fusion so live and
    # backtest can never silently diverge. gas defaults to the inference
    # value (≈0 on the sponsored flow) when present.
    fee_rate, maker_rebate = resolve_rates(inf_cost)
    engine = BacktestEngine(
        initial_capital=bt_config.get("initial_capital", 10000),
        max_position_size_usd=bt_config.get("max_position_size_usd", 500),
        gas_cost_pct=inf_cost.get("gas_cost", bt_config.get("gas_cost_pct", 0.0)),
        slippage_factor=bt_config.get("slippage_factor", 0.5),
        default_hold_hours=bt_config.get("default_hold_hours", 2),
        fee_rate=fee_rate,
        entry_is_taker=bool(inf_cost.get("entry_is_taker", True)),
        exit_is_maker=bool(inf_cost.get("exit_is_maker", True)),
        maker_rebate=maker_rebate,
        count_maker_rebate=bool(inf_cost.get("count_maker_rebate", False)),
        min_net_return=float(inf_cost.get("min_net_return", 0.12)),
    )

    trades = engine.run(df)
    summary = engine.summarize(trades)
    engine.save(trades, summary, str(output_path))

    print(f"\n[OK] Backtest complete: {len(trades):,} trades -> {output_path}")
    print(f"\nSummary:")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
