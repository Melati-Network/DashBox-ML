"""Backtest engine: simulate paper trades with realistic cost model."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from dashbox_ml.backtest.metrics import compute_metrics
from dashbox_ml.utils.cost_model import round_trip_fee

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Simulate paper trading using historical decisions and realized returns.

    Cost model:
      - Entry: buy at best_ask (pay the spread)
      - Exit: sell at best_bid (pay the spread again)
      - Gas: fixed % per round-trip
      - Slippage: estimated % based on depth
      - Time-boxed: force close after default_hold_hours
      - Force exit: close early if is_impossible > impossible_threshold
    """

    def __init__(
        self,
        initial_capital: float = 10000.0,
        max_position_size_usd: float = 500.0,
        gas_cost_pct: float = 0.01,
        slippage_factor: float = 0.5,
        default_hold_hours: float = 2.0,
        impossible_threshold: float = 0.9,
        # D14 venue cost model — MUST match fusion (cost_model.py).
        fee_rate: float = 0.0,
        entry_is_taker: bool = True,
        exit_is_maker: bool = True,
        maker_rebate: float = 0.0,
        count_maker_rebate: bool = False,
        min_net_return: float = 0.12,   # D13.5 gate (placeholder; D14#5/D6)
    ):
        self.initial_capital = initial_capital
        self.max_position_size_usd = max_position_size_usd
        self.gas_cost_pct = gas_cost_pct
        self.slippage_factor = slippage_factor
        self.default_hold_hours = default_hold_hours
        self.impossible_threshold = impossible_threshold
        self.fee_rate = fee_rate
        self.entry_is_taker = entry_is_taker
        self.exit_is_maker = exit_is_maker
        self.maker_rebate = maker_rebate
        self.count_maker_rebate = count_maker_rebate
        self.min_net_return = min_net_return

    def run(self, decisions_df: pd.DataFrame) -> pd.DataFrame:
        """Run backtest on decisions and return trade log.

        Expected columns in decisions_df:
          timestamp, city, bin, signal, best_bid, best_ask,
          bid_depth, ask_depth, spread_pct, net_edge,
          label_realized_return_2h, pred_m7_is_impossible_prob (optional)
        """
        df = decisions_df.copy()
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Filter to BUY_YES signals only
        trades = df[df["signal"] == "BUY_YES"].copy()
        if trades.empty:
            logger.warning("No BUY_YES signals to backtest.")
            return pd.DataFrame()

        logger.info(f"Backtesting {len(trades):,} signals")

        # ── Entry filters ──────────────────────────────────────────────
        # 1. Liquidity: both sides must have depth
        trades["liquidity_ok"] = (
            trades.get("bid_depth", 0) >= 100
        ) & (
            trades.get("ask_depth", 0) >= 100
        )

        # 2. Spread filter
        trades["spread_ok"] = trades.get("spread_pct", 1.0) < 0.15

        # 3. D13.5/D14: edge gate in RETURN space, SAME metric as fusion.
        #    Prefer fusion's emitted net_return; else net_edge/best_ask.
        _ba = pd.to_numeric(trades.get("best_ask"), errors="coerce")
        if "net_return" in trades.columns:
            _entry_nr = pd.to_numeric(trades["net_return"], errors="coerce")
        elif "net_edge" in trades.columns:
            _entry_nr = (pd.to_numeric(trades["net_edge"], errors="coerce")
                         / _ba.replace(0, np.nan))
        else:
            _entry_nr = pd.Series(np.nan, index=trades.index)
        trades["entry_net_return"] = _entry_nr
        trades["edge_ok"] = (_entry_nr >= self.min_net_return).fillna(False)

        trades["passed_filters"] = (
            trades["liquidity_ok"] & trades["spread_ok"] & trades["edge_ok"]
        )

        n_filtered = (~trades["passed_filters"]).sum()
        if n_filtered > 0:
            logger.info(f"Entry filters rejected {n_filtered:,} signals")

        trades = trades[trades["passed_filters"]].copy()
        if trades.empty:
            logger.warning("No signals passed entry filters.")
            return pd.DataFrame()

        # ── Execution model ────────────────────────────────────────────
        # Buy at ask, sell at bid → round-trip spread cost
        trades["entry_price"] = trades["best_ask"]
        trades["exit_price"] = trades["best_bid"]
        trades["round_trip_spread_cost"] = (
            trades["entry_price"] - trades["exit_price"]
        ) / trades["entry_price"]
        # Clamp to non-negative (bid should <= ask, but guard anyway)
        trades["round_trip_spread_cost"] = trades["round_trip_spread_cost"].clip(lower=0)

        # Slippage estimate: inverse of depth (shallow book = more slippage)
        avg_depth = (trades.get("bid_depth", 100) + trades.get("ask_depth", 100)) / 2.0
        trades["slippage_pct"] = self.slippage_factor / avg_depth.clip(lower=1)

        # ── Realized return ────────────────────────────────────────────
        trades["realized_return"] = trades.get("label_realized_return_2h", np.nan)

        # Skip trades without realized return — no biased fallback
        trades = trades[trades["realized_return"].notna()].copy()
        if trades.empty:
            logger.warning("No trades with valid realized returns.")
            return pd.DataFrame()

        # Cap extreme returns at +/- 100% for realistic time-boxed backtest
        trades["realized_return"] = trades["realized_return"].clip(-1.0, 1.0)

        # ── Force exit check ───────────────────────────────────────────
        # If M7 predicts impossible > threshold, exit at cost-only loss.
        # Position value goes to ~0 (no price recovery), only transaction
        # costs (gas + slippage) are realized. Spread is already in label.
        m7_prob = trades.get("pred_m7_is_impossible_prob", pd.Series(np.nan, index=trades.index))
        force_exit_mask = m7_prob > self.impossible_threshold
        if force_exit_mask.any():
            logger.info(f"Force exit applied to {force_exit_mask.sum()} trades (M7 impossible > {self.impossible_threshold})")
            trades.loc[force_exit_mask, "realized_return"] = 0.0

        # ── Net return after all costs ─────────────────────────────────
        # NOTE: label_realized_return_2h is already net of bid-ask spread
        # (LabelGenerator computes return as buy-at-ask -> sell-at-future-bid).
        # Only subtract gas and slippage here to avoid double-counting spread.
        # D14: subtract the SAME price-point trading fee as fusion
        # (cost_model.round_trip_fee). Spread is already in the label
        # (buy@ask→sell@bid), so do NOT subtract it again here.
        fee_e, fee_x = round_trip_fee(
            trades["entry_price"], trades["exit_price"], self.fee_rate,
            entry_is_taker=self.entry_is_taker,
            exit_is_maker=self.exit_is_maker,
            maker_rebate=self.maker_rebate,
            count_maker_rebate=self.count_maker_rebate)
        trades["fee_entry"], trades["fee_exit"] = fee_e, fee_x
        trades["net_return"] = (
            trades["realized_return"]
            - self.gas_cost_pct
            - trades["slippage_pct"]
            - trades["fee_entry"]
            - trades["fee_exit"]
        )
        trades["is_win"] = trades["net_return"] > 0

        # Position sizing (fixed size per trade)
        trades["position_size"] = self.max_position_size_usd
        trades["pnl"] = trades["position_size"] * trades["net_return"]

        # Cumulative metrics
        trades["cumulative_pnl"] = trades["pnl"].cumsum()
        trades["peak_pnl"] = trades["cumulative_pnl"].cummax()
        trades["drawdown"] = trades["cumulative_pnl"] - trades["peak_pnl"]

        # Select output columns
        out_cols = [
            "timestamp", "city", "bin", "signal",
            "entry_price", "exit_price",
            "realized_return", "round_trip_spread_cost", "slippage_pct",
            "entry_net_return", "fee_entry", "fee_exit",
            "net_return", "is_win", "position_size", "pnl",
            "cumulative_pnl", "peak_pnl", "drawdown",
        ]
        available = [c for c in out_cols if c in trades.columns]
        return trades[available].copy()

    def summarize(self, trades_df: pd.DataFrame) -> Dict:
        """Compute summary metrics from trade log."""
        return compute_metrics(trades_df)

    def save(self, trades_df: pd.DataFrame, summary: Dict, output_path: str) -> None:
        """Save backtest results to parquet + JSON."""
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
