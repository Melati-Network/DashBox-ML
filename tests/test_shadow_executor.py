"""Unit tests for ShadowExecutor framework."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.execution.shadow_executor import ShadowExecutor


def _dt(year=2026, month=5, day=21, hour=12, minute=0):
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def _make_mock_ticks(n: int, returns: list, signal: str = "BUY_YES") -> pd.DataFrame:
    """Helper to build a minimal predicted ticks DataFrame."""
    base = {
        "timestamp": [
            _dt() + timedelta(hours=i) for i in range(n)
        ],
        "city": ["amsterdam"] * n,
        "bin": [20] * n,
        "signal": [signal] * n,
        "best_bid": [0.45] * n,
        "best_ask": [0.50] * n,
        "mid_price": [0.475] * n,
        "bid_depth": [10000.0] * n,
        "ask_depth": [10000.0] * n,
        "spread_pct": [0.10] * n,
        "net_edge": [0.15] * n,
        "net_return": [0.30] * n,
        "hours_to_resolve": [4.0] * n,
        "label_realized_return_2h": returns,
        "pred_m1_temp_regression": [25.0] * n,
        "pred_m4_prob_positive_prob": [0.80] * n,
        "pred_m5_regime_class": ["slow_reprice"] * n,
        "pred_m6_is_winning_prob": [0.20] * n,
        "pred_m7_is_impossible_prob": [0.05] * n,
        "pred_m8_return_sign_class": [1.0] * n,
    }
    return pd.DataFrame(base)


def test_shadow_executor_init_and_bankroll():
    """Verify that ShadowExecutor initializes with correct bankroll and default config."""
    config = {
        "inference": {
            "strict_thresholds": False,
            "min_net_return_calibrated": True,
        }
    }
    executor = ShadowExecutor(config=config, bankroll_usd=1000.0)
    
    assert executor.bankroll_usd == 1000.0
    assert executor.cash_balance == 1000.0
    assert len(executor.open_positions) == 0
    assert len(executor.closed_trades) == 0
    
    # Confirm fusion engine is constructed correctly
    assert executor.fusion_engine.bankroll_usd == 1000.0
    assert executor.fusion_engine.risk_manager.name == "daily_drawdown"
    assert executor.fusion_engine.risk_manager.bankroll_usd == 1000.0


def test_shadow_executor_single_profitable_trade():
    """Verify shadow executor can enter, time-box and settle a profitable virtual trade."""
    config = {
        "inference": {
            "strict_thresholds": False,
            "min_net_return_calibrated": True,
            "min_net_return": 0.05,
            "fee_rate": 0.05,
            "entry_is_taker": True,
            "exit_is_maker": True,
            "gas_cost": 0.0,
            "kelly_fraction": 0.25,
            "kelly_cap": 0.10,
        }
    }
    executor = ShadowExecutor(config=config, bankroll_usd=1000.0)
    
    # Win of +20% (already net of bid-ask spread)
    ticks = _make_mock_ticks(3, [0.20, 0.0, 0.0])
    # Disable subsequent entries by making M1 prediction low for t > 0
    ticks.loc[1:, "pred_m1_temp_regression"] = 10.0
    
    history = executor.step_chronological(ticks)
    
    # Should execute 1 trade at t=0
    # Let's check closed trades
    closed = executor.get_ledger()
    assert len(closed) == 1
    
    trade = closed.iloc[0]
    assert trade["city"] == "amsterdam"
    assert trade["bin"] == 20
    assert trade["size_usd"] > 0.0
    
    # Kelly fraction sizing: model_prob derived from regression temp (20) & bin (20)
    # z_score = (20-20)/pred_sigma = 0 -> model_prob = norm.cdf(0) = 0.50
    # calibrator is identity -> prob_win = 0.50
    # Kelly fraction sized accordingly.
    
    # Settle balance must reflect initial + profit
    metrics = executor.get_summary_metrics()
    assert metrics["total_trades"] == 1
    assert metrics["win_rate"] == 1.0
    assert metrics["total_pnl"] > 0.0
    assert metrics["final_equity"] == executor.cash_balance
    assert executor.cash_balance > 1000.0


def test_shadow_executor_breaker_trips():
    """Verify drawdown breaker trips when settled loss exceeds the configured daily drawdown limit."""
    config = {
        "inference": {
            "strict_thresholds": False,
            "min_net_return_calibrated": True,
            "min_net_return": 0.05,
            "fee_rate": 0.0,
            "gas_cost": 0.0,
            "kelly_fraction": 0.50,
            "kelly_cap": 0.50, # large size to trip limit easily
        }
    }
    # Limit: 10% on $1000 = $100 loss
    executor = ShadowExecutor(config=config, bankroll_usd=1000.0)
    
    # Giant loss of -80% on t=0
    ticks = _make_mock_ticks(5, [-0.80, -0.80, -0.80, -0.80, -0.80])
    
    history = executor.step_chronological(ticks)
    
    # Let's inspect the trades
    closed = executor.get_ledger()
    # At t=0, trade enters.
    # At t=2, trade closes with huge loss, tripping the breaker.
    # Therefore, no further trades should be entered at t>=2!
    assert len(closed) >= 1
    
    # Verify that breaker got tripped in the fusion engine's risk manager
    allowed, reason = executor.fusion_engine.risk_manager.check_breaker(_dt() + timedelta(hours=3))
    assert allowed is False
    assert "tripped" in reason
