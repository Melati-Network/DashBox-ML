"""D13.X.5.1 — Forecast-window knob plumbing (deterministic).

`DEVELOPER_DEBT.md` D13.X.5.1 + D13.1. Verifies:
  * default config (knob `null`) → byte-identical decision set;
  * positive `k` narrows the decision set to ±k bins of forecast peak;
  * NaN forecast peak fails-safe (knob has no effect on that row);
  * breakdown records `fail_forecast_window` count.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dashbox_ml.inference.fusion import FusionEngine


def _mk_rows(*, n_bins: int = 5, forecast_peak: float = 17.0,
              bin_start: int = 15) -> pd.DataFrame:
    """Build a tiny frame where every row passes guards EXCEPT the
    forecast-window knob — so the knob's filtering effect is isolated."""
    rows = []
    for i in range(n_bins):
        b = bin_start + i
        rows.append({
            "timestamp": pd.Timestamp("2026-05-21T00:00:00", tz="UTC"),
            "city": "nyc",
            "bin":  float(b),
            "pred_m1_temp_regression": float(forecast_peak),
            "fc_disagreement": 0.5,
            # mid 0.20 → underpriced (gross_edge > 0 plenty wide)
            "mid_price":  0.20,
            "best_bid":   0.19,
            "best_ask":   0.21,
            "bid_depth":  10_000.0,
            "ask_depth":  10_000.0,
            "spread_pct": 0.02,
            "hours_to_resolve":  4.0,
            "pred_m3_predicted_return_2h": 0.0,
            "pred_m4_prob_positive_prob":  0.80,
            "pred_m5_regime_class":        "fast_reprice",
            "pred_m7_is_impossible_prob":  0.0,
            "pred_m8_return_sign_class":   0.0,
            "label_realized_return_2h":    0.0,
        })
    return pd.DataFrame(rows)


# --- default (knob disabled) → byte-identical -----------------------

def test_default_knob_is_null():
    fe = FusionEngine(config={"inference": {}})
    assert fe.forecast_window_k is None


def test_default_knob_does_not_change_decision_set():
    """5 bins, all eligible except for the regular guards. With knob
    disabled the count of forecast-window failures must be zero."""
    fe = FusionEngine(config={"inference": {}})
    fe.fuse(_mk_rows())
    bd = fe.get_last_breakdown()
    assert bd["fail_forecast_window"] == 0
    assert bd["forecast_window_k"] is None


# --- knob set → narrower decision set --------------------------------

def test_knob_k_zero_keeps_only_winner_bin():
    """k=0 means only the exact forecast-peak bin survives."""
    df = _mk_rows(n_bins=5, forecast_peak=17.0, bin_start=15)
    # Bins 15, 16, 17, 18, 19; peak = 17. With k=0 only bin 17
    # passes; the other 4 fail the window guard.
    fe = FusionEngine(config={"inference": {"forecast_window_k": 0}})
    fe.fuse(df)
    bd = fe.get_last_breakdown()
    assert bd["forecast_window_k"] == 0
    assert bd["fail_forecast_window"] == 4    # 5 bins − 1 (peak)


def test_knob_k_one_keeps_peak_plus_neighbors():
    """k=1 → peak ± 1 (3 bins: 16, 17, 18); the other 2 (15, 19) fail."""
    df = _mk_rows(n_bins=5, forecast_peak=17.0, bin_start=15)
    fe = FusionEngine(config={"inference": {"forecast_window_k": 1}})
    fe.fuse(df)
    bd = fe.get_last_breakdown()
    assert bd["forecast_window_k"] == 1
    assert bd["fail_forecast_window"] == 2


def test_knob_k_large_keeps_all():
    """k=10 → all 5 bins (peak±10) inside the window; none fail."""
    df = _mk_rows(n_bins=5, forecast_peak=17.0, bin_start=15)
    fe = FusionEngine(config={"inference": {"forecast_window_k": 10}})
    fe.fuse(df)
    bd = fe.get_last_breakdown()
    assert bd["fail_forecast_window"] == 0


# --- NaN forecast fails safe ----------------------------------------

def test_knob_failsafe_on_nan_forecast():
    """A row with NaN forecast peak must NOT be dropped by the knob
    (the knob cannot apply without a forecast → fail-safe = keep row)."""
    df = _mk_rows(n_bins=3, forecast_peak=17.0, bin_start=15)
    df.loc[0, "pred_m1_temp_regression"] = np.nan
    fe = FusionEngine(config={"inference": {"forecast_window_k": 0}})
    fe.fuse(df)
    bd = fe.get_last_breakdown()
    # Row 0 keeps via NaN fail-safe; rows 1, 2 fail the k=0 narrow
    # window (bin 16 and 17; peak still 17 for those rows). Only the
    # peak row (bin 17, row 2) passes.
    assert bd["fail_forecast_window"] == 1


# --- knob is plumbing only — does NOT change today's default ---------

def test_real_config_yaml_default_is_null():
    """The real `config/config.yaml` default for the knob is `null`
    (post-D6 decision). If a future commit flips the default, the
    operator must be explicit."""
    from pathlib import Path
    import yaml
    repo = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load(
        (repo / "config" / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["inference"].get("forecast_window_k") is None


def test_knob_record_in_breakdown_is_the_set_value():
    fe = FusionEngine(config={"inference": {"forecast_window_k": 3}})
    fe.fuse(_mk_rows())
    assert fe.get_last_breakdown()["forecast_window_k"] == 3
