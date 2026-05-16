"""Backtest metrics: PnL, Sharpe, winrate, drawdown, profit factor."""

from typing import Dict

import numpy as np
import pandas as pd


def compute_metrics(trades_df: pd.DataFrame) -> Dict:
    """Compute summary metrics from a trade log DataFrame.

    Expected columns in trades_df:
        - net_return: per-trade net return after costs
        - pnl: per-trade PnL in USD
        - drawdown: running drawdown from peak
    """
    if trades_df.empty:
        return {"error": "No trades"}

    returns = trades_df["net_return"].dropna()
    if returns.empty:
        return {"error": "No valid returns"}

    wins = returns > 0
    n_trades = len(returns)
    n_wins = int(wins.sum())
    n_losses = n_trades - n_wins

    winrate = n_wins / n_trades if n_trades > 0 else 0.0
    avg_return = float(returns.mean())
    median_return = float(returns.median())
    std_return = float(returns.std())
    total_pnl = float(trades_df["pnl"].sum())
    max_drawdown = float(trades_df["drawdown"].min())

    # Sharpe: annualized using actual trades-per-day from timestamps
    # sqrt(trades_per_day * 252) gives proper annualization for sub-daily trading
    trades_per_day = 1.0  # fallback for synthetic tests without timestamps
    if "timestamp" in trades_df.columns and len(trades_df) > 1:
        ts = pd.to_datetime(trades_df["timestamp"])
        n_days = max(1, (ts.max() - ts.min()).days)
        trades_per_day = len(trades_df) / n_days
    sharpe_approx = (
        float(returns.mean() / returns.std() * np.sqrt(trades_per_day * 252))
        if returns.std() > 0
        else 0.0
    )

    gross_profit = float(returns[wins].sum()) if n_wins > 0 else 0.0
    gross_loss = float(abs(returns[~wins].sum())) if n_losses > 0 else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    return {
        "total_trades": n_trades,
        "n_wins": n_wins,
        "n_losses": n_losses,
        "winrate": winrate,
        "avg_return": avg_return,
        "median_return": median_return,
        "std_return": std_return,
        "total_pnl": total_pnl,
        "max_drawdown": max_drawdown,
        "sharpe_approx": sharpe_approx,
        "profit_factor": profit_factor,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
    }
