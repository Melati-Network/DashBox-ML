"""Shadow Trading Executor Framework (Modal Bawaan $1000).

Faithful to EEE §11.4 daily circuit breaker and EEE §11.2 Kelly sizing.
Provides chronological virtual trade simulations over feature-rich datasets.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd

from dashbox_ml.inference.fusion import FusionEngine

logger = logging.getLogger(__name__)


class ShadowExecutor:
    """Shadow Trading Executor.
    
    Maintains virtual cash balance (default $1000), tracks open positions and
    closed trades, executes virtual orders chronologically, and integrates
    directly with FusionEngine and its DrawdownBreakerRiskManager.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        bankroll_usd: float = 1000.0,
    ):
        self.config = config or {}
        # Ensure our default bankroll matches user request if not overridden
        self.bankroll_usd = float(bankroll_usd)
        self.cash_balance = float(bankroll_usd)
        
        # Override config inference: bankroll_usd to match ours
        if "inference" not in self.config:
            self.config["inference"] = {}
        self.config["inference"]["bankroll_usd"] = self.bankroll_usd
        
        # Ensure daily_drawdown risk manager is configured in the config
        # so FusionEngine builds a DrawdownBreakerRiskManager
        self.config["inference"]["risk_manager"] = "daily_drawdown"
        if "risk_manager_params" not in self.config["inference"]:
            self.config["inference"]["risk_manager_params"] = {}
        self.config["inference"]["risk_manager_params"]["bankroll_usd"] = self.bankroll_usd
        self.config["inference"]["risk_manager_params"]["daily_drawdown_limit"] = float(
            self.config.get("shadow_trading", {}).get("daily_drawdown_limit", 0.10)
        )
        
        # Setup Fusion Engine
        self.fusion_engine = FusionEngine(self.config)
        
        # In-memory registers
        self.open_positions: List[Dict[str, Any]] = []
        self.closed_trades: List[Dict[str, Any]] = []
        self.trade_counter = 0

    def step_chronological(self, df: pd.DataFrame) -> pd.DataFrame:
        """Simulates trading chronologically over a dataframe of snapshots.
        
        Optimized via vectorized candidate pre-filtering to handle large
        datasets (e.g. 400,000+ snapshots) in seconds.
        """
        if df.empty:
            return pd.DataFrame()

        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
        
        # Step 1: Vectorized first-pass using PassThroughRiskManager to find candidate entries
        logger.info("Running vectorized candidate first-pass...")
        original_rm = self.fusion_engine.risk_manager
        from dashbox_ml.inference.risk_manager import PassThroughRiskManager
        self.fusion_engine.risk_manager = PassThroughRiskManager()
        
        first_pass_decisions = self.fusion_engine.fuse(df)
        
        # Restore real risk manager
        self.fusion_engine.risk_manager = original_rm
        
        # Identify rows that had BUY_YES in first pass
        candidates = first_pass_decisions[first_pass_decisions["signal"] == "BUY_YES"].copy()
        
        if candidates.empty:
            logger.info("No candidates generated in first-pass. Shadow trading simulation complete with 0 trades.")
            execution_records = [{
                "timestamp": df["timestamp"].min(),
                "cash": self.cash_balance,
                "open_positions_count": 0,
                "open_positions_notional": 0.0,
                "equity": self.cash_balance,
                "realized_pnl": 0.0,
            }]
            return pd.DataFrame(execution_records)
            
        logger.info(f"Identified {len(candidates)} potential candidate entries.")
        
        # Step 2: Determine active timestamps to simulate (entries & exits)
        active_timestamps = set(candidates["timestamp"])
        for idx, row in candidates.iterrows():
            hold_hours = float(row.get("hold_hours", 2.0))
            exit_time = row["timestamp"] + timedelta(hours=hold_hours)
            active_timestamps.add(exit_time)
            
        sorted_timestamps = sorted(list(active_timestamps))
        logger.info(f"Simulating {len(sorted_timestamps)} chronological active steps (entries & exits)...")
        
        execution_records = []
        
        # Step 3: Run the chronological loop over the active timestamps
        for timestamp in sorted_timestamps:
            # A. Close expired positions
            self._close_expired_positions(timestamp)
            
            # B. Get candidates for this timestamp
            step_df = candidates[candidates["timestamp"] == timestamp]
            
            if not step_df.empty:
                # Update bankroll to current equity before decision
                current_equity = self.equity(timestamp)
                self.fusion_engine.bankroll_usd = current_equity
                
                # Re-run decisions with the real risk manager
                decisions = self.fusion_engine.fuse(step_df, now=timestamp)
                
                # Let's iterate over rows that have BUY_YES under the real risk manager
                buy_yes_rows = decisions[decisions["signal"] == "BUY_YES"]
                for idx, row in buy_yes_rows.iterrows():
                    # Double-check risk manager
                    allowed, reason = self.fusion_engine.risk_manager.check_breaker(timestamp)
                    if not allowed:
                        logger.debug(f"[{timestamp}] Entry blocked by risk manager: {reason}")
                        continue
                    
                    # Check cash balance
                    size_usd = float(row["size_usd"])
                    if size_usd <= 0:
                        continue
                        
                    if size_usd > self.cash_balance:
                        # Scale down to whatever cash is left
                        size_usd = self.cash_balance
                        
                    if size_usd < 1.0:  # Ignore trivially small orders
                        continue
                    
                    # Create a unique trade ID
                    self.trade_counter += 1
                    trade_id = f"trade_{self.trade_counter}_{row['city']}_{row['bin']}_{timestamp.strftime('%Y%m%d_%H%M%S')}"
                    
                    # Register in risk manager
                    self.fusion_engine.risk_manager.register_trade(
                        trade_id=trade_id,
                        opened_at=timestamp,
                        notional_usd=size_usd
                    )
                    
                    # Deduct cash
                    self.cash_balance -= size_usd
                    
                    # Compute exit time
                    hold_hours = float(row.get("hold_hours", 2.0))
                    exit_time = timestamp + timedelta(hours=hold_hours)
                    
                    # Open position record
                    position = {
                        "trade_id": trade_id,
                        "timestamp": timestamp,
                        "city": row["city"],
                        "bin": int(row["bin"]),
                        "entry_price": float(row["entry_price"]),
                        "size_usd": size_usd,
                        "hold_hours": hold_hours,
                        "exit_time": exit_time,
                        "label_realized_return_2h": float(row.get("label_realized_return_2h", 0.0)),
                        "fee_entry": float(row.get("fee_entry", 0.0)),
                        "fee_exit": float(row.get("fee_exit", 0.0)),
                        "slippage_estimate": float(row.get("slippage_estimate", 0.0)),
                        "gas_cost": float(self.fusion_engine.gas_cost),
                    }
                    self.open_positions.append(position)
                    logger.info(f"[{timestamp}] Opened {trade_id}: size=${size_usd:.2f} at entry_price={row['entry_price']:.4f}")
                    
            # C. Log state at this timestamp step
            equity_val = self.equity(timestamp)
            execution_records.append({
                "timestamp": timestamp,
                "cash": self.cash_balance,
                "open_positions_count": len(self.open_positions),
                "open_positions_notional": sum(p["size_usd"] for p in self.open_positions),
                "equity": equity_val,
                "realized_pnl": sum(t["pnl"] for t in self.closed_trades),
            })
            
        # Wrap up: at the end of the simulation, we close all remaining open positions at their expected returns
        # so that we get a final settled P&L.
        if self.open_positions:
            logger.info("Closing all remaining open positions at simulation end...")
            # We sort open positions by exit_time to close them in order
            self.open_positions.sort(key=lambda x: x["exit_time"])
            while self.open_positions:
                pos = self.open_positions[0]
                self._close_position(pos, pos["exit_time"])
                
        return pd.DataFrame(execution_records)

    def _close_expired_positions(self, current_time: datetime) -> None:
        """Closes all open positions whose exit_time is <= current_time."""
        # Filter positions to close
        to_close = [pos for pos in self.open_positions if pos["exit_time"] <= current_time]
        # Sort by exit_time to preserve chronological order
        to_close.sort(key=lambda x: x["exit_time"])
        
        for pos in to_close:
            self._close_position(pos, pos["exit_time"])

    def _close_position(self, pos: Dict[str, Any], close_time: datetime) -> None:
        """Closes a single position and records it."""
        if pos not in self.open_positions:
            return
            
        self.open_positions.remove(pos)
        
        # Calculate PnL (identical to BacktestEngine)
        realized_return = pos["label_realized_return_2h"]
        realized_return = np.clip(realized_return, -1.0, 1.0)
        
        net_return = (
            realized_return
            - pos["gas_cost"]
            - pos["slippage_estimate"]
            - pos["fee_entry"]
            - pos["fee_exit"]
        )
        
        pnl = pos["size_usd"] * net_return
        
        # Update cash
        returned_cash = pos["size_usd"] + pnl
        self.cash_balance += returned_cash
        
        # Close in risk manager
        self.fusion_engine.risk_manager.close_trade(
            trade_id=pos["trade_id"],
            closed_at=close_time,
            pnl=pnl
        )
        
        # Record closed trade
        closed_rec = {
            **pos,
            "closed_at": close_time,
            "realized_return": realized_return,
            "net_return": net_return,
            "pnl": pnl,
            "returned_cash": returned_cash,
        }
        self.closed_trades.append(closed_rec)
        logger.info(
            f"[{close_time}] Closed {pos['trade_id']}: net_return={net_return:+.4f} pnl=${pnl:+.2f}. Cash now: ${self.cash_balance:.2f}"
        )

    def equity(self, timestamp: datetime) -> float:
        """Total portfolio value = cash + value of all open positions."""
        open_val = sum(pos["size_usd"] for pos in self.open_positions)
        return self.cash_balance + open_val

    def get_ledger(self) -> pd.DataFrame:
        """Returns a DataFrame of all closed trades."""
        if not self.closed_trades:
            return pd.DataFrame()
        return pd.DataFrame(self.closed_trades)

    def get_summary_metrics(self) -> Dict[str, Any]:
        """Calculates key portfolio summary metrics."""
        ledger = self.get_ledger()
        if ledger.empty:
            return {
                "initial_capital": self.bankroll_usd,
                "final_equity": self.cash_balance,
                "total_pnl": 0.0,
                "total_trades": 0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
            }
            
        total_pnl = ledger["pnl"].sum()
        total_trades = len(ledger)
        wins = ledger[ledger["pnl"] > 0]
        losses = ledger[ledger["pnl"] <= 0]
        win_rate = len(wins) / total_trades if total_trades > 0 else 0.0
        
        total_gains = wins["pnl"].sum()
        total_losses = abs(losses["pnl"].sum())
        profit_factor = total_gains / total_losses if total_losses > 0 else (float("inf") if total_gains > 0 else 1.0)
        
        return {
            "initial_capital": self.bankroll_usd,
            "final_equity": self.cash_balance,
            "total_pnl": total_pnl,
            "total_trades": total_trades,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
        }
