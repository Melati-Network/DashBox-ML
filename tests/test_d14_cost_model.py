"""D14 — venue cost model: fee curve, fusion↔backtest parity, D13.5 gate.

DEVELOPER_DEBT.md D14 + D13.5. Fast, deterministic, no training.
Asserts the fee is the price-point `feeRate*p*(1-p)` (NOT `feeRate*(1-p)`),
peaks at p=0.50, is taker-only, and that fusion and the backtest engine
subtract the IDENTICAL fee (the D14 "must be identical" acceptance), and
that the decision gate is in RETURN space (D13.5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.utils.cost_model import resolve_rates, trading_fee, round_trip_fee
from dashbox_ml.inference.fusion import FusionEngine
from dashbox_ml.backtest.engine import BacktestEngine


# ─────────────────────────── fee curve ───────────────────────────────
def test_taker_fee_is_pricepoint_and_peaks_at_half():
    fr = 0.05
    f10 = trading_fee(0.10, fr, is_taker=True)
    f50 = trading_fee(0.50, fr, is_taker=True)
    f90 = trading_fee(0.90, fr, is_taker=True)
    # exact price-point formula feeRate*p*(1-p)
    assert float(f10) == pytest.approx(0.05 * 0.10 * 0.90)   # 0.0045
    assert float(f50) == pytest.approx(0.05 * 0.25)          # 0.0125 MAX
    # peaks at 0.50, symmetric p vs (1-p)
    assert f50 > f10 and f50 > f90
    assert float(f10) == pytest.approx(float(f90))
    # NOT the wrong feeRate*(1-p): that would be 0.045 at p=0.10
    assert float(f10) != pytest.approx(0.05 * 0.90)
    # as %-of-capital (÷p) it is monotonic-decreasing (the audit point)
    pct = lambda p: float(trading_fee(p, fr, True)) / p
    assert pct(0.10) > pct(0.50) > pct(0.90)
    assert pct(0.10) == pytest.approx(0.045)                 # 4.5%


def test_maker_pays_zero_unless_rebate_enabled():
    assert float(trading_fee(0.3, 0.05, is_taker=False)) == 0.0
    credit = trading_fee(0.3, 0.05, is_taker=False,
                         maker_rebate=0.25, count_maker_rebate=True)
    assert float(credit) < 0.0                                # a rebate credit


def test_resolve_rates_weather_and_override():
    fr, rb = resolve_rates({"market_category": "weather"})
    assert fr == 0.05 and rb == 0.25
    fr2, _ = resolve_rates({"market_category": "crypto"})
    assert fr2 == 0.07
    fr3, _ = resolve_rates({"market_category": "weird",
                            "fee_rate_by_category": {"weird": 0.11}})
    assert fr3 == 0.11
    fr4, _ = resolve_rates({"market_category": "unknown"})  # → weather default
    assert fr4 == 0.05


# ──────────────────── fusion ↔ backtest fee parity ────────────────────
def _fusion_cfg() -> dict:
    return {"inference": {
        "market_category": "weather", "entry_is_taker": True,
        "exit_is_maker": True, "count_maker_rebate": False,
        "gas_cost": 0.0, "min_net_return": 0.12,
        "sigma_proxy": "fc_disagreement_plus_half"}}


def test_fusion_fee_is_pricepoint_and_net_return_is_return_space():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=1, tz="UTC"),
        "city": ["x"], "bin": [20],
        "pred_m1_temp_regression": [30.0], "fc_disagreement": [0.5],
        "mid_price": [0.19], "best_bid": [0.18], "best_ask": [0.20],
        "bid_depth": [300.0], "ask_depth": [300.0],
    })
    out = FusionEngine(_fusion_cfg()).fuse(df.copy())
    # taker entry @ best_ask=0.20, maker exit → fee_exit 0
    assert out["fee_entry"].iloc[0] == pytest.approx(0.05 * 0.20 * 0.80)
    assert out["fee_exit"].iloc[0] == 0.0
    # D13.5: net_return == net_edge / best_ask (return space)
    assert out["net_return"].iloc[0] == pytest.approx(
        out["net_edge"].iloc[0] / 0.20)


def test_backtest_fee_identical_to_fusion_and_cost_model():
    entry, exit_ = 0.20, 0.18
    fr, rb = resolve_rates({"market_category": "weather"})
    fe_ref, fx_ref = round_trip_fee(entry, exit_, fr,
                                    entry_is_taker=True, exit_is_maker=True,
                                    maker_rebate=rb, count_maker_rebate=False)

    forced = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=3, freq="2h",
                                   tz="UTC"),
        "city": ["x"] * 3, "bin": [20] * 3, "signal": ["BUY_YES"] * 3,
        "best_bid": [exit_] * 3, "best_ask": [entry] * 3,
        "bid_depth": [300] * 3, "ask_depth": [300] * 3,
        "spread_pct": [0.10] * 3, "net_edge": [0.15] * 3,
        "label_realized_return_2h": [0.20, -0.05, 0.15],
    })
    eng = BacktestEngine(fee_rate=fr, entry_is_taker=True, exit_is_maker=True,
                         maker_rebate=rb, count_maker_rebate=False,
                         gas_cost_pct=0.0, min_net_return=0.12)
    trades = eng.run(forced)
    assert not trades.empty                       # net_edge/ask=0.75 ≥ 0.12
    assert trades["fee_entry"].iloc[0] == pytest.approx(float(fe_ref))
    assert trades["fee_exit"].iloc[0] == pytest.approx(float(fx_ref))
    # identical to the price-point formula AND to fusion's value
    assert trades["fee_entry"].iloc[0] == pytest.approx(0.05 * 0.20 * 0.80)
    assert trades["fee_exit"].iloc[0] == 0.0


def test_backtest_gate_is_return_space():
    """A row whose net_edge/ask < min_net_return is rejected even though
    legacy net_edge>0.12 would have passed."""
    forced = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=2, freq="2h",
                                   tz="UTC"),
        "city": ["x"] * 2, "bin": [20] * 2, "signal": ["BUY_YES"] * 2,
        "best_bid": [0.78, 0.78], "best_ask": [0.80, 0.80],
        "bid_depth": [300] * 2, "ask_depth": [300] * 2,
        "spread_pct": [0.02] * 2,
        "net_edge": [0.13, 0.13],          # legacy >0.12 → would pass
        "label_realized_return_2h": [0.05, 0.05],
    })
    # net_return = 0.13 / 0.80 = 0.1625
    eng_hi = BacktestEngine(fee_rate=0.0, gas_cost_pct=0.0,
                            min_net_return=0.20)   # 0.1625 < 0.20 → reject
    assert eng_hi.run(forced).empty
    eng_lo = BacktestEngine(fee_rate=0.0, gas_cost_pct=0.0,
                            min_net_return=0.10)   # 0.1625 ≥ 0.10 → keep
    assert not eng_lo.run(forced).empty


def test_fusion_net_edge_subtracts_absolute_spread_not_percentage():
    # mid = 0.19, bid = 0.18, ask = 0.20
    # absolute spread = ask - bid = 0.02
    # spread_pct = (ask - bid) / mid = 0.02 / 0.19 = 0.105263
    df = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=1, tz="UTC"),
        "city": ["x"], "bin": [20],
        "pred_m1_temp_regression": [30.0], "fc_disagreement": [0.5],
        "mid_price": [0.19], "best_bid": [0.18], "best_ask": [0.20],
        "bid_depth": [300.0], "ask_depth": [300.0],
    })
    out = FusionEngine(_fusion_cfg()).fuse(df.copy())

    expected_absolute_spread = 0.20 - 0.18
    expected_net_edge = (
        out["gross_edge"].iloc[0]
        - expected_absolute_spread
        - 0.0  # gas
        - out["slippage_estimate"].iloc[0]
        - out["fee_entry"].iloc[0]
        - out["fee_exit"].iloc[0]
    )
    assert out["net_edge"].iloc[0] == pytest.approx(expected_net_edge)

    # Compare with the legacy incorrect way which subtracted spread_pct
    legacy_net_edge = (
        out["gross_edge"].iloc[0]
        - out["spread_pct"].iloc[0]
        - 0.0
        - out["slippage_estimate"].iloc[0]
        - out["fee_entry"].iloc[0]
        - out["fee_exit"].iloc[0]
    )
    assert out["net_edge"].iloc[0] != pytest.approx(legacy_net_edge)

