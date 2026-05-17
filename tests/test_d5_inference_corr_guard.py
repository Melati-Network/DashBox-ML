"""D5 — inference-side corr(model_prob, market_prob) circularity guard.

DEVELOPER_DEBT.md D5. The training #3 guard only covers BINARY models;
this covers the m1 regression→norm.cdf→model_prob path fusion actually
uses, on the live decision set. Fast, no training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.inference.fusion import FusionEngine


def _cfg(suppress: bool = False) -> dict:
    return {"inference": {
        "market_category": "weather", "gas_cost": 0.0,
        "min_net_return": 0.12, "market_corr_warn": 0.90,
        "suppress_on_market_corr": suppress,
        "sigma_proxy": "fc_disagreement_plus_half"}}


def _df(preds, mids) -> pd.DataFrame:
    n = len(preds)
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="2h",
                                   tz="UTC"),
        "city": ["x"] * n, "bin": [20] * n,
        "pred_m1_temp_regression": preds, "fc_disagreement": [0.5] * n,
        "mid_price": mids,
        "best_bid": [m - 0.01 for m in mids],
        "best_ask": [m + 0.01 for m in mids],
        "bid_depth": [300.0] * n, "ask_depth": [300.0] * n,
    })


def test_high_corr_is_recorded_and_warned_not_suppressed_by_default():
    # model_prob = cdf(pred-20) monotone↑ with mid_price monotone↑ → corr≈1
    df = _df([18, 19, 20, 21, 22, 23],
             [0.10, 0.25, 0.40, 0.55, 0.70, 0.85])
    eng = FusionEngine(_cfg(suppress=False))
    eng.fuse(df.copy())
    bd = eng.get_last_breakdown()
    assert "model_vs_market_corr" in bd
    assert not np.isnan(bd["model_vs_market_corr"])
    assert abs(bd["model_vs_market_corr"]) >= 0.90      # circular
    assert bd["market_corr_suppressed"] is False        # flag-only default


def test_high_corr_suppresses_when_enabled():
    df = _df([18, 19, 20, 21, 22, 23],
             [0.10, 0.25, 0.40, 0.55, 0.70, 0.85])
    eng = FusionEngine(_cfg(suppress=True))
    out = eng.fuse(df.copy())
    bd = eng.get_last_breakdown()
    assert abs(bd["model_vs_market_corr"]) >= 0.90
    assert bd["market_corr_suppressed"] is True
    # every row forced NO_TRADE → generate_decisions empty
    assert (out["signal"] == "NO_TRADE").all()
    assert FusionEngine(_cfg(True)).generate_decisions(df.copy()).empty


def test_low_corr_not_flagged():
    # model_prob alternates while mid_price is monotone → |corr| small
    df = _df([19, 21, 19, 21, 19, 21],
             [0.10, 0.20, 0.30, 0.40, 0.50, 0.60])
    eng = FusionEngine(_cfg(suppress=True))   # even with suppress on…
    out = eng.fuse(df.copy())
    bd = eng.get_last_breakdown()
    assert abs(bd["model_vs_market_corr"]) < 0.90     # …not circular
    assert bd["market_corr_suppressed"] is False      # → not suppressed
