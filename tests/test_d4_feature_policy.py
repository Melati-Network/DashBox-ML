"""D4 — single declarative feature-group policy.

DEVELOPER_DEBT.md D4. Asserts the policy is ONE source of truth, that
membership is unchanged (behaviour-preserving refactor), and that the
centralised tripwire fires correctly. Fast, no training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.training import feature_policy as fp
from dashbox_ml.training.trainer import (
    Trainer, LEAK_COLS, PRICE_FEATURE_COLS,
)


def test_trainer_reexports_are_the_policy_objects():
    # trainer must NOT define its own copies — same objects as the policy
    assert LEAK_COLS is fp.LEAK_COLS
    assert PRICE_FEATURE_COLS is fp.PRICE_FEATURE_COLS


def test_membership_unchanged_behaviour_preserving():
    # exact sets the trainer code expects. The first block is the original
    # pre-refactor membership; the second block (`is_*` flags) was added when
    # the D25 hard spread filter was rolled back — those flags encode the
    # contract's own orderbook state, so they belong in `contract_price` and
    # remain firewalled away from outcome (price-exogenous) models.
    assert fp.LEAK_COLS == {"winning_bin", "actual_temp_c"}
    assert fp.PRICE_FEATURE_COLS == {
        "mid_price", "spread", "spread_pct", "depth_imbalance",
        "book_imbalance", "bid_ask_ratio", "price_velocity_1h",
        "price_volatility_1h", "price_mean_1h", "price_acceleration",
        "market_implied_vol", "volume_proxy", "price_vs_fc", "price_vs_obs",
        "obs_vel_x_price_vel", "fc_disagreement_x_spread",
        "best_bid", "best_ask", "bid_depth", "ask_depth",
        # D25-rollback orderbook-state flags
        "is_floor_bid", "is_ceiling_ask", "is_dead_quote",
        "is_zero_spread", "is_wide_spread",
        # Audit 2026-05-30: market_implied_entropy (D26) is a pure function of
        # the bins' mid-prices → contract-price group; was leaking into the
        # price-exogenous outcome models (m1/m6/m7) before this fix.
        "market_implied_entropy",
    }
    assert fp.PRICE_EXOGENOUS_MODELS == {
        "m1_temp_regression", "m2_winning_bin",
        "m6_is_winning", "m7_is_impossible",
    }


def test_banned_columns_by_role():
    # Return models: only post-resolution truth is off-limits. D18's
    # derived-signal groups are all allowed for return → STILL just LEAK.
    assert fp.banned_columns(price_exogenous=False) == fp.LEAK_COLS
    # Outcome (price-exogenous) models: legacy price firewall PLUS the
    # D18 market-derived groups (L2 / NO / midday) — obs-provenance is
    # leak-safe and stays allowed. (DEVELOPER_DEBT.md D4 extended by D18.)
    assert fp.banned_columns(price_exogenous=True) == (
        fp.LEAK_COLS | fp.PRICE_FEATURE_COLS
        | fp.derived_signal_columns("l2_microstructure")
        | fp.derived_signal_columns("no_side")
        | fp.derived_signal_columns("midday_timing"))
    obs_prov = fp.derived_signal_columns("obs_provenance")
    assert not (obs_prov & fp.banned_columns(price_exogenous=True))
    assert not (obs_prov & fp.banned_columns(price_exogenous=False))


def test_assert_no_banned_tripwire():
    # clean → returns the banned set, no raise
    assert fp.assert_no_banned(["obs_temp", "fc_peak"], True, "m_x")
    # leak col → always raises (any role)
    with pytest.raises(RuntimeError, match="D4 policy"):
        fp.assert_no_banned(["obs_temp", "winning_bin"], False, "m_x")
    # price col → raises ONLY for price-exogenous (outcome) models
    with pytest.raises(RuntimeError):
        fp.assert_no_banned(["obs_temp", "mid_price"], True, "m1")
    assert fp.assert_no_banned(["obs_temp", "mid_price"], False, "m3")


def test_trainer_select_features_enforces_policy():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=4, freq="h",
                                   tz="UTC"),
        "obs_temp": [20.0, 21.0, 22.0, 23.0],
        "mid_price": [0.2, 0.3, 0.4, 0.5],          # contract_price group
        "best_ask": [0.21, 0.31, 0.41, 0.51],       # contract_price group
        "winning_bin": [3, 3, 3, 3],                # post_resolution_truth
        "label_actual_temp_c": [25.0, 25.0, 25.0, 25.0],
    })
    common = dict(target_col="label_actual_temp_c", model_type="regression",
                  params={"verbose": -1, "num_boost_round": 3})

    # `mid_price` is the discriminating policy column. (`best_ask` etc.
    # are also dropped by the orthogonal substring `exclude_patterns`,
    # independent of the D4 role policy — not what this test isolates.)
    outcome = Trainer(model_name="m1", price_exogenous=True, **common)
    feats_o = outcome._select_features(df)
    assert "mid_price" not in feats_o                   # contract_price banned
    assert "winning_bin" not in feats_o                 # leak banned always
    assert "obs_temp" in feats_o

    ret = Trainer(model_name="m3", price_exogenous=False, **common)
    feats_r = ret._select_features(df)
    assert "mid_price" in feats_r                        # price OK for return
    assert "winning_bin" not in feats_r                 # leak still banned
