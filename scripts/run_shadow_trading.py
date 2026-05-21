#!/usr/bin/env python
"""Run Shadow Trading Simulation.

Replays historical feature-rich datasets chronologically, processes decisions 
using FusionEngine with its DrawdownBreakerRiskManager, virtualizes order executions,
and logs the ledger and portfolio metrics.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from dashbox_ml.execution import ShadowExecutor
from dashbox_ml.inference import MultiModelInference
from dashbox_ml.training.model_guard import check_registry_health
from dashbox_ml.utils.config import load_config

logger = logging.getLogger("run_shadow_trading")


def main():
    parser = argparse.ArgumentParser(description="Run shadow trading simulation")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--bankroll", type=float, default=1000.0, help="Initial bankroll USD (default: 1000.0)")
    parser.add_argument("--output-dir", default="data/shadow_trades", help="Directory to save simulation logs")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    # Suppress extremely noisy fusion engine breakdown logs for every chronological step
    logging.getLogger("dashbox_ml.inference.fusion").setLevel(logging.WARNING)

    # 1. Load config
    logger.info(f"Loading config from {args.config}")
    config = load_config(args.config)
    config_dict = config.to_dict()

    # Configure custom parameters inside configuration
    if "shadow_trading" not in config_dict:
        config_dict["shadow_trading"] = {}
    config_dict["shadow_trading"]["bankroll_usd"] = args.bankroll
    config_dict["shadow_trading"]["daily_drawdown_limit"] = config_dict.get("inference", {}).get("risk_manager_params", {}).get("daily_drawdown_limit", 0.10)

    featured_path = Path(config.paths["featured"]) / config.get("features", {}).get("output_name", "featured_v1.parquet")
    models_dir = Path(config.paths["models"]) / config.get("models", {}).get("baseline_dir", "baseline_v1")
    registry_path = models_dir / "registry.json"

    # 2. Load featured dataset
    logger.info(f"Loading featured dataset from {featured_path}")
    if not featured_path.exists():
        logger.error(f"Featured dataset not found at {featured_path}. Please run features pipeline first.")
        sys.exit(1)
    df = pd.read_parquet(featured_path)

    # 3. Generate Predictions if not already present
    pred_cols = [c for c in df.columns if c.startswith("pred_")]
    if not pred_cols:
        logger.info("Predictions absent from featured data. Running MultiModelInference...")
        strict = bool(config_dict.get("inference", {}).get("strict_registry", False))
        try:
            check_registry_health(registry_path, models_dir, data_ref_path=featured_path, strict=strict)
        except Exception as e:
            logger.warning(f"Registry health check warning: {e}")

        multi = MultiModelInference(str(registry_path), str(models_dir))
        df = multi.predict(df)
        logger.info(f"Predictions generated. Columns: {[c for c in df.columns if c.startswith('pred_')]}")
    else:
        logger.info(f"Using existing predictions found in dataset (columns: {pred_cols})")

    # 4. Initialize ShadowExecutor
    logger.info(f"Initializing ShadowExecutor with initial bankroll of ${args.bankroll:.2f}")
    executor = ShadowExecutor(config=config_dict, bankroll_usd=args.bankroll)

    # 5. Run Chronological Simulation
    logger.info("Starting chronological shadow trading simulation...")
    history_df = executor.step_chronological(df)

    # 6. Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    ledger_path = output_dir / "shadow_ledger.parquet"
    ledger_df = executor.get_ledger()
    if not ledger_df.empty:
        ledger_df.to_parquet(ledger_path, index=False)
        logger.info(f"Saved {len(ledger_df)} closed trades ledger to {ledger_path}")
    else:
        logger.warning("No virtual trades were executed during the simulation.")

    metrics = executor.get_summary_metrics()
    metrics_path = output_dir / "shadow_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved simulation performance metrics to {metrics_path}")

    if not history_df.empty:
        history_path = output_dir / "shadow_portfolio_history.parquet"
        history_df.to_parquet(history_path, index=False)
        logger.info(f"Saved chronological portfolio state history to {history_path}")

    # Output clean console summary
    print("\n" + "=" * 50)
    print(" SHADOW TRADING SIMULATION COMPLETE ")
    print("=" * 50)
    print(f"Initial Bankroll:   ${metrics['initial_capital']:.2f}")
    print(f"Final Equity:       ${metrics['final_equity']:.2f}")
    print(f"Total Net P&L:      ${metrics['total_pnl']:+.2f}")
    print(f"Total Virtual Trades: {metrics['total_trades']}")
    if metrics['total_trades'] > 0:
        print(f"Win Rate:           {metrics['win_rate'] * 100:.2f}%")
        print(f"Profit Factor:      {metrics['profit_factor']:.2f}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
