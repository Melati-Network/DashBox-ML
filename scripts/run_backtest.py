#!/usr/bin/env python
"""Run the backtest stage."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from dashbox_ml.backtest.engine import BacktestEngine
from dashbox_ml.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Run the backtest stage")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config(args.config)
    decisions_path = Path(config.paths["decisions"]) / "decisions_v1.parquet"
    output_dir = config.paths["backtest"]
    output_path = Path(output_dir) / "backtest_v1.parquet"

    logger = logging.getLogger(__name__)
    logger.info(f"Loading decisions from {decisions_path}")
    df = pd.read_parquet(decisions_path)

    # Merge with labels for realized returns
    labels_path = Path(config.paths["labels"]) / config.get("labels", {}).get("output_name", "labels.parquet")
    if labels_path.exists():
        labels = pd.read_parquet(labels_path)
        label_cols = ["timestamp", "city", "bin", "label_realized_return_2h"]
        available_cols = [c for c in label_cols if c in labels.columns]
        df = df.merge(labels[available_cols], on=["timestamp", "city", "bin"], how="left")
        logger.info(f"Merged labels from {labels_path}")

    # Filter to test set only (out-of-sample) for honest backtest
    split_ratio = config.get("training", {}).get("time_split_ratio", 0.7)
    df = df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(df) * split_ratio)
    test_df = df.iloc[split_idx:].copy()
    logger.info(f"Backtesting on test set only: {len(test_df):,} rows (from {test_df['timestamp'].min()})")

    bt_config = config.get("backtest", {})
    engine = BacktestEngine(
        initial_capital=bt_config.get("initial_capital", 10000),
        max_position_size_usd=bt_config.get("max_position_size_usd", 500),
        gas_cost_pct=bt_config.get("gas_cost_pct", 0.01),
        default_hold_hours=bt_config.get("default_hold_hours", 2),
    )

    trades = engine.run(test_df)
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
