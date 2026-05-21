"""D20.G.2 — Placeholder-threshold tripwire (deterministic).

`DEVELOPER_DEBT.md` D20.G.2; `D20_PROTOCOL.md` §0 rule 1; D14 #5.

Verifies the placeholder-state tripwire on `FusionEngine`:
  * default (calibrated=False, strict=False): one-time loud WARN +
    breakdown carries `min_net_return_calibrated=False` +
    `placeholder_warning`. Behaviour byte-identical otherwise.
  * calibrated=True: no warning, no marker in breakdown.
  * strict=True + calibrated=False: refuse on construction-time
    `fuse()` call → `PlaceholderThresholdError`.
  * strict=True + calibrated=True: no refusal.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.inference.fusion import (
    FusionEngine,
    PlaceholderThresholdError,
)


# --- helpers -----------------------------------------------------------

def _min_df(n: int = 4) -> pd.DataFrame:
    """Minimal frame that lets `FusionEngine.fuse` complete on synthetic
    data — exercises the §9.1 path with no real signal."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-05-21", periods=n,
                                   freq="15min", tz="UTC"),
        "city": ["amsterdam"] * n,
        "bin":  np.arange(15, 15 + n, dtype=float),
        "pred_m1_temp_regression": rng.uniform(14, 16, size=n),
        "fc_disagreement": np.full(n, 0.5),
        "mid_price":  np.full(n, 0.50),
        "best_bid":   np.full(n, 0.49),
        "best_ask":   np.full(n, 0.51),
        "bid_depth":  np.full(n, 1000.0),
        "ask_depth":  np.full(n, 1000.0),
        "spread_pct": np.full(n, 0.02),
        "hours_to_resolve":  np.full(n, 3.0),
        "pred_m3_predicted_return_2h": np.zeros(n),
        "pred_m4_prob_positive":       np.full(n, 0.70),
        "pred_m5_regime":              ["fast_reprice"] * n,
        "pred_m7_is_impossible_prob":  np.zeros(n),
        "pred_m8_return_sign":         np.full(n, 0.5),
        "label_realized_return_2h":    np.zeros(n),
    })


# --- default (uncalibrated, non-strict) → WARN + breakdown markers ----

def test_default_emits_loud_warn_on_construction(caplog):
    caplog.clear()
    caplog.set_level(logging.WARNING, logger="dashbox_ml.inference.fusion")
    FusionEngine(config={"inference": {}})
    warns = [r for r in caplog.records
             if r.levelno == logging.WARNING and "D20.G.2" in r.message]
    assert len(warns) == 1, [r.message for r in caplog.records]
    msg = warns[0].message
    assert "PLACEHOLDER" in msg
    assert "DIAGNOSTIC ONLY" in msg
    assert "D10" in msg


def test_default_records_calibration_state_in_breakdown():
    fe = FusionEngine(config={"inference": {}})
    fe.fuse(_min_df())
    bd = fe.get_last_breakdown()
    assert bd["min_net_return_calibrated"] is False
    assert "placeholder_warning" in bd
    assert "DIAGNOSTIC ONLY" in bd["placeholder_warning"]
    assert "D20" in bd["placeholder_warning"] or "D10" in bd["placeholder_warning"]


def test_default_does_not_raise():
    """Today's behaviour is byte-identical: placeholder + non-strict
    runs to completion. Only WARN + breakdown markers change."""
    fe = FusionEngine(config={"inference": {}})
    out = fe.fuse(_min_df())                  # no raise
    assert len(out) == 4


# --- calibrated=True → no warning, no placeholder markers -------------

def test_calibrated_true_silences_warn(caplog):
    caplog.clear()
    caplog.set_level(logging.WARNING, logger="dashbox_ml.inference.fusion")
    FusionEngine(config={"inference": {"min_net_return_calibrated": True}})
    warns = [r for r in caplog.records
             if r.levelno == logging.WARNING and "D20.G.2" in r.message]
    assert warns == []


def test_calibrated_true_omits_breakdown_marker():
    fe = FusionEngine(config={"inference": {
        "min_net_return_calibrated": True}})
    fe.fuse(_min_df())
    bd = fe.get_last_breakdown()
    assert bd["min_net_return_calibrated"] is True
    assert "placeholder_warning" not in bd


# --- strict=True + placeholder → refuse on fuse() ---------------------

def test_strict_thresholds_refuses_when_placeholder():
    fe = FusionEngine(config={"inference": {
        "strict_thresholds": True,
        "min_net_return_calibrated": False,
    }})
    with pytest.raises(PlaceholderThresholdError) as exc:
        fe.fuse(_min_df())
    msg = str(exc.value)
    assert "strict_thresholds" in msg
    assert "PLACEHOLDER" in msg
    assert "D14" in msg
    assert "D20" in msg


def test_strict_thresholds_passes_when_calibrated():
    fe = FusionEngine(config={"inference": {
        "strict_thresholds": True,
        "min_net_return_calibrated": True,
    }})
    out = fe.fuse(_min_df())                  # no raise
    assert len(out) == 4


def test_strict_runs_independently_of_minor_threshold_value():
    """The tripwire is about the calibration FLAG, not the value."""
    for v in (0.05, 0.12, 0.50):
        fe = FusionEngine(config={"inference": {
            "min_net_return": v,
            "strict_thresholds": True,
            "min_net_return_calibrated": False,
        }})
        with pytest.raises(PlaceholderThresholdError):
            fe.fuse(_min_df())


# --- non-strict + calibrated=False keeps every existing assert valid --

def test_breakdown_still_includes_legacy_fields():
    """Sanity: D14 / D5 fields the rest of the pipeline depends on are
    not displaced by the new D20.G.2 fields."""
    fe = FusionEngine(config={"inference": {}})
    fe.fuse(_min_df())
    bd = fe.get_last_breakdown()
    for key in ("total_rows", "min_net_edge", "min_net_return",
                "final_buy_yes", "final_no_trade", "min_net_return_calibrated"):
        assert key in bd, bd
