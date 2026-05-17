"""Backtest engine tests — synthetic trades with known outcomes."""

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.backtest.engine import BacktestEngine
from dashbox_ml.backtest.metrics import compute_metrics


def _make_decisions(n: int, returns: list, signal: str = "BUY_YES") -> pd.DataFrame:
    """Helper to build a minimal decisions DataFrame."""
    base = {
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
        "city": ["test_city"] * n,
        "bin": [1] * n,
        "signal": [signal] * n,
        "best_bid": [0.18] * n,
        "best_ask": [0.20] * n,
        "bid_depth": [200] * n,
        "ask_depth": [200] * n,
        "spread_pct": [0.10] * n,
        "net_edge": [0.15] * n,
        "label_realized_return_2h": returns,
    }
    return pd.DataFrame(base)


def test_backtest_5_trades_2_win_3_loss():
    """Synthetic 5 trades: 2 winners (+10%, +5%), 3 losers (-5%, -10%, -2%)."""
    engine = BacktestEngine(
        initial_capital=10000,
        max_position_size_usd=500,
        gas_cost_pct=0.01,
        slippage_factor=0.5,
    )

    # Returns are already net of bid-ask spread (label_realized_return_2h
    # is computed as buy-at-ask -> sell-at-future-bid). Engine only subtracts
    # gas + slippage, NOT spread, to avoid double-counting.
    returns = [0.20, -0.05, -0.10, 0.15, -0.02]
    df = _make_decisions(5, returns)
    trades = engine.run(df)

    assert len(trades) == 5
    # All passed filters (spread 10% < 15%, edge 15% > 12%, depth 200 >= 100)
    assert trades["is_win"].sum() == 2

    summary = engine.summarize(trades)
    assert summary["total_trades"] == 5
    assert summary["n_wins"] == 2
    assert summary["n_losses"] == 3

    # Winrate = 2/5 = 40%
    assert summary["winrate"] == pytest.approx(0.40, abs=0.01)

    # Net return after gas + slippage ONLY (spread already in label)
    # gas = 0.01
    # slippage = 0.5 / 200 = 0.0025
    # total_cost = 0.0125 per trade
    expected_cost = 0.01 + 0.0025
    expected_net = [r - expected_cost for r in returns]
    np.testing.assert_allclose(trades["net_return"].values, expected_net, atol=1e-6)

    # Total PnL = sum(net_return * 500)
    expected_pnl = sum(expected_net) * 500
    assert summary["total_pnl"] == pytest.approx(expected_pnl, abs=0.01)

    # Profit factor = gross_profit / gross_loss
    gross_profit = sum(n for n in expected_net if n > 0)
    gross_loss = abs(sum(n for n in expected_net if n < 0))
    assert summary["profit_factor"] == pytest.approx(gross_profit / gross_loss, abs=0.01)

    # Sharpe uses actual trades-per-day annualization
    # 5 trades over ~4h → trades_per_day ≈ 5 (n_days=1 fallback)
    # sharpe = mean/std * sqrt(trades_per_day * 252) = mean/std * sqrt(5*252)
    trades_per_day = 5.0  # 5 trades in <1 day
    expected_sharpe = np.mean(expected_net) / pd.Series(expected_net).std() * np.sqrt(trades_per_day * 252)
    assert summary["sharpe_approx"] == pytest.approx(expected_sharpe, abs=0.01)


def test_backtest_spread_filter_rejects_wide_spread():
    """Trades with spread >= 15% must be rejected by entry filter."""
    engine = BacktestEngine()
    df = _make_decisions(3, [0.10, 0.10, 0.10])
    df.loc[0, "spread_pct"] = 0.20  # too wide
    df.loc[1, "spread_pct"] = 0.15  # exactly at threshold → rejected (< 0.15 required)
    df.loc[2, "spread_pct"] = 0.14  # ok

    trades = engine.run(df)
    assert len(trades) == 1


def test_backtest_edge_gate_is_return_space():
    """D13.5/D14: the edge gate is RETURN space, not price-point.

    Gate = net_edge/best_ask >= min_net_return. With best_ask=0.20 and
    the default min_net_return=0.12 the price-point threshold is
    net_edge >= 0.12*0.20 = 0.024 (was the legacy net_edge>0.12).
    """
    engine = BacktestEngine()                         # min_net_return=0.12
    df = _make_decisions(3, [0.10, 0.10, 0.10])       # best_ask=0.20
    df.loc[0, "net_edge"] = 0.010   # net_return 0.05  < 0.12 → reject
    df.loc[1, "net_edge"] = 0.024   # net_return 0.12  >= 0.12 → keep
    df.loc[2, "net_edge"] = 0.050   # net_return 0.25  >= 0.12 → keep

    trades = engine.run(df)
    assert len(trades) == 2
    # the rejected one is the low-return row (bin order preserved)
    assert trades["bin"].tolist() == [1, 1]
    assert (trades["entry_net_return"] >= 0.12).all()


def test_backtest_force_exit_on_impossible():
    """If M7 impossible probability > 0.9, trade exits at 0 return."""
    engine = BacktestEngine(impossible_threshold=0.9)
    df = _make_decisions(2, [0.20, 0.20])
    df["pred_m7_is_impossible_prob"] = [0.95, 0.50]

    trades = engine.run(df)
    assert len(trades) == 2

    # First trade: force exit → realized_return = 0.0 (position flat)
    # net_return = 0.0 - gas - slippage = -(gas + slippage)
    expected_cost = 0.01 + 0.0025
    assert trades["net_return"].iloc[0] == pytest.approx(-expected_cost, abs=1e-6)

    # Second trade: normal exit → original return minus gas + slippage
    assert trades["net_return"].iloc[1] == pytest.approx(0.20 - expected_cost, abs=1e-6)



def test_backtest_no_buysignal_returns_empty():
    """If no BUY_YES signals, run() returns empty DataFrame."""
    engine = BacktestEngine()
    df = _make_decisions(3, [0.10, 0.10, 0.10], signal="NO_TRADE")
    trades = engine.run(df)
    assert trades.empty


def test_metrics_empty_trades():
    """compute_metrics on empty DataFrame must return error dict."""
    summary = compute_metrics(pd.DataFrame())
    assert "error" in summary


def test_metrics_no_valid_returns():
    """compute_metrics with trades but no valid returns returns error."""
    df = pd.DataFrame({"net_return": [np.nan, np.nan], "pnl": [0, 0], "drawdown": [0, 0]})
    summary = compute_metrics(df)
    assert "error" in summary


def test_backtest_multi_city_multi_bin():
    """Backtest with interleaved cities and bins must not assume single group."""
    engine = BacktestEngine()
    # Interleave A/B and bin 1/2
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=8, freq="30min", tz="UTC"),
        "city":     ["A", "B", "A", "B", "A", "B", "A", "B"],
        "bin":      [ 1,   1,   2,   2,   1,   1,   2,   2 ],
        "signal":   ["BUY_YES"] * 8,
        "best_bid": [0.18] * 8,
        "best_ask": [0.20] * 8,
        "bid_depth": [200] * 8,
        "ask_depth": [200] * 8,
        "spread_pct": [0.10] * 8,
        "net_edge": [0.15] * 8,
        "label_realized_return_2h": [0.05, -0.03, 0.08, -0.02, 0.10, -0.05, 0.06, -0.01],
    })

    trades = engine.run(df)
    assert len(trades) == 8
    # All passed filters
    assert trades["is_win"].sum() == 4  # 4 positive returns

    # Verify each city's returns are correctly assigned
    for i, row in df.iterrows():
        trade_row = trades.iloc[i]
        expected_net = row["label_realized_return_2h"] - 0.01 - 0.0025
        assert trade_row["net_return"] == pytest.approx(expected_net, abs=1e-6), \
            f"Row {i} ({row['city']}/{row['bin']}) net_return mismatch"
