"""D27 — m1 regresses ``winning_bin``, not ``label_actual_temp_c``.

DEVELOPER_DEBT.md D27. Open-Meteo (``label_actual_temp_c``) carries a
0.4-1.6 C systematic bias vs the official airport station thermometer
that Polymarket uses to settle. Training m1 against ``label_actual_temp_c``
calibrates the model to the wrong sensor; the correct target is
``winning_bin`` itself (integer-bin-space, = integer C in this market
family). The fusion CDF ``norm.cdf((pred - bin)/sigma)`` is bin-space
already, so the engine is invariant to the swap.

Asserts:
1. Both target maps (global + per-city) point ``m1_temp_regression`` at
   ``winning_bin``.
2. ``winning_bin`` is target-only legal — trainer auto-features exclude
   it, ``assert_no_banned`` is satisfied.
3. FusionEngine CDF maps a ``pred_m1_temp_regression`` in bin-space
   identically — a 1-1 sweep across bins reproduces the textbook
   normal CDF (no semantic regression in fusion).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from dashbox_ml.inference.fusion import FusionEngine
from dashbox_ml.training.city_trainer import TARGET_MAP as CITY_TARGET_MAP
from dashbox_ml.training.feature_policy import (
    LEAK_COLS, PRICE_EXOGENOUS_MODELS, assert_no_banned,
)
from dashbox_ml.training.multi_trainer import MultiTrainer
from dashbox_ml.training.trainer import Trainer


def test_multi_trainer_m1_target_is_winning_bin():
    """D27 acceptance #1 — global trainer points m1 at ``winning_bin``."""
    cfg = {
        "models": {
            "enabled": {"m1_temp_regression": True},
            "m1_temp_regression": {
                "model_name": "m1_temp_regression",
                "objective": "regression",
            },
        },
        "training": {},
    }
    trainer = MultiTrainer(cfg)._create_trainer("m1_temp_regression")
    assert trainer is not None, "trainer construction failed"
    assert trainer.target_col == "winning_bin", (
        "D27: m1 must regress winning_bin, not "
        f"{trainer.target_col!r} (Open-Meteo sensor basis-risk).")


def test_city_trainer_m1_target_is_winning_bin():
    """D27 acceptance #1 — per-city trainer points m1 at ``winning_bin``."""
    assert CITY_TARGET_MAP["m1_temp_regression"] == "winning_bin", (
        "D27: per-city TARGET_MAP must match the global "
        "multi_trainer (winning_bin), not the Open-Meteo target.")


def test_winning_bin_is_target_only_legal():
    """D27: ``winning_bin`` is in LEAK_COLS yet legal as a *target* (only).

    Trainer feature auto-selection excludes ``target_col`` (trainer.py:115)
    so the LEAK_COLS membership of ``winning_bin`` (post-resolution truth)
    cannot reach the feature set even with m1's price-exogenous role.
    """
    assert "winning_bin" in LEAK_COLS, (
        "winning_bin must remain a banned FEATURE (post_resolution_truth).")
    assert "m1_temp_regression" in PRICE_EXOGENOUS_MODELS, (
        "m1 stays a price-exogenous outcome model (D4 firewall).")

    # Build a tiny frame to drive the trainer's feature selector with the
    # banned column physically present. The target must be auto-excluded.
    df = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=4, freq="h",
                                   tz="UTC"),
        "city": ["x"] * 4,
        "target_date": pd.to_datetime(["2025-01-01"] * 4),
        "obs_temp": [15.0, 16.0, 17.0, 18.0],
        "obs_humidity": [60.0, 62.0, 64.0, 66.0],
        "fc_gfs_peak": [16.0, 17.0, 18.0, 19.0],
        "winning_bin": [17.0, 17.0, 17.0, 17.0],   # target — must be dropped
    })
    t = Trainer(model_name="m1_temp_regression", target_col="winning_bin",
                model_type="regression", price_exogenous=True)
    feats = t._select_features(df)
    assert "winning_bin" not in feats, (
        "D27 firewall: winning_bin reached the feature set "
        f"({feats!r}) — trainer.py:115 exclusion failed.")
    # Tripwire round-trip: must be silent for the surviving features.
    assert_no_banned(feats, price_exogenous=True,
                     model_name="m1_temp_regression")


def test_fusion_cdf_invariant_under_bin_space_target():
    """D27 acceptance #3 — ``winning_bin`` predictions ride the fusion
    CDF identically to the old temperature-space predictions.

    ``pred_m1_temp_regression`` flows through
    ``norm.cdf((pred - bin) / sigma)``. ``winning_bin`` is integer-bin
    (= integer C in this market family), so the function output is
    identical to the textbook normal CDF over a swept pred. The fusion
    pipeline therefore needs ZERO change.
    """
    n = 11
    df = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="2h",
                                   tz="UTC"),
        "city": ["x"] * n,
        # Sweep the predicted bin around the contract bin (15) by +/- 5
        # — the CDF should walk smoothly from ~0 to ~1.
        "bin": [15] * n,
        "pred_m1_temp_regression": np.linspace(10.0, 20.0, n),
        "fc_disagreement": [0.5] * n,
        "mid_price": [0.50] * n,
        "best_bid": [0.49] * n,
        "best_ask": [0.51] * n,
        "bid_depth": [300.0] * n,
        "ask_depth": [300.0] * n,
    })
    out = FusionEngine({
        "inference": {
            "market_category": "weather",
            "gas_cost": 0.0,
            "min_net_return": 0.12,
            "sigma_proxy": "fc_disagreement_plus_half",
        },
    }).fuse(df)

    # sigma = fc_disagreement (0.5) + 0.5 = 1.0 → z = pred - bin
    expected = norm.cdf((df["pred_m1_temp_regression"] - df["bin"]) / 1.0)
    np.testing.assert_allclose(
        out["model_prob"].to_numpy(), expected, atol=1e-9,
        err_msg="D27: fusion CDF must be a 1-1 function of "
                "(pred_m1 - bin); the winning_bin target shift is "
                "semantic-only and the engine is invariant.")
    # Monotonic strictly increasing across the sweep (sanity).
    diffs = np.diff(out["model_prob"].to_numpy())
    assert np.all(diffs > 0), (
        "fusion model_prob must be monotone in pred_m1 - bin.")
