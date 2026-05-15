"""Backtest engine: simulate trades on historical data with realistic costs."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Simulate paper trading using historical decisions and realized returns."""

    def __init__(
        self,
        initial_capital: float = 10000.0,
        max_position_size_usd: float = 500.0,
        gas_cost_pct: float = 0.01,
        default_hold_hours: float = 2.0,
    ):
        self.initial_capital = initial_capital
        self.max_position_size_usd = max_position_size_usd
        self.gas_cost_pct = gas_cost_pct
        self.default_hold_hours = default_hold_hours

    def run(self, decisions_df: pd.DataFrame) -> pd.DataFrame:
        """Run backtest on decisions and return trade log."""
        df = decisions_df.copy()
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Filter to BUY_YES signals only
        trades = df[df["signal"] == "BUY_YES"].copy()
        if trades.empty:
            logger.warning("No BUY_YES signals to backtest.")
            return pd.DataFrame()

        logger.info(f"Backtesting {len(trades):,} signals")

        # For each signal, compute realized return if we held for 2h
        trades["realized_return"] = trades.get("label_realized_return_2h", np.nan)

        # Skip trades without realized return — no biased fallback
        trades = trades[trades["realized_return"].notna()].copy()
        if trades.empty:
            logger.warning("No trades with valid realized returns.")
            return pd.DataFrame()

        # Cap extreme returns at +/- 100% for realistic time-boxed backtest
        # (In reality, you don't hold to resolution in a 2h strategy)
        trades["realized_return"] = trades["realized_return"].clip(-1.0, 1.0)

        # Subtract gas cost
        trades["net_return"] = trades["realized_return"] - self.gas_cost_pct
        trades["is_win"] = trades["net_return"] > 0

        # Position sizing (simplified: fixed size per trade)
        trades["position_size"] = self.max_position_size_usd
        trades["pnl"] = trades["position_size"] * trades["net_return"]

        # Cumulative metrics
        trades["cumulative_pnl"] = trades["pnl"].cumsum()
        trades["peak_pnl"] = trades["cumulative_pnl"].cummax()
        trades["drawdown"] = trades["cumulative_pnl"] - trades["peak_pnl"]

        return trades

    def summarize(self, trades_df: pd.DataFrame) -> Dict:
        """Compute summary metrics from trade log."""
        if trades_df.empty:
            return {"error": "No trades"}

        returns = trades_df["net_return"].dropna()
        if returns.empty:
            return {"error": "No valid returns"}

        wins = returns > 0
        n_trades = len(returns)
        n_wins = wins.sum()

        summary = {
            "total_trades": int(n_trades),
            "winrate": float(n_wins / n_trades) if n_trades > 0 else 0.0,
            "avg_return": float(returns.mean()),
            "median_return": float(returns.median()),
            "std_return": float(returns.std()),
            "total_pnl": float(trades_df["pnl"].sum()),
            "max_drawdown": float(trades_df["drawdown"].min()),
            # NOTE: 252 annualization is approximate. True Sharpe should use trades_per_year.
            "sharpe_approx": float(returns.mean() / returns.std() * np.sqrt(252)) if returns.std() > 0 else 0.0,
            "profit_factor": float(
                returns[wins].sum() / abs(returns[~wins].sum())
            ) if (~wins).sum() > 0 and returns[~wins].sum() != 0 else float("inf"),
        }

        logger.info(f"Backtest summary: {summary}")
        return summary

    def save(self, trades_df: pd.DataFrame, summary: Dict, output_path: str) -> None:
        from datetime import datetime
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        trades_df.to_parquet(out, index=False, engine="pyarrow")

        summary_path = out.with_suffix(".json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        # Also save dated summary for historical tracking
        dated_summary_path = out.parent / f"backtest_summary_{datetime.now().strftime('%Y%m%d')}.json"
        dated_summary = {
            "timestamp": datetime.now().isoformat(),
            "output_file": str(out),
            **summary,
        }
        with open(dated_summary_path, "w") as f:
            json.dump(dated_summary, f, indent=2)

        # Emit structured log event
        logger.info(
            "Backtest complete",
            extra={
                "event_type": "backtest_complete",
                "metrics": summary,
                "trades_count": len(trades_df),
                "summary_file": str(dated_summary_path),
            }
        )

        logger.info(f"Saved backtest to {out} and {summary_path} and {dated_summary_path}")
