"""D18 — derived-signal scaffold: contract + plumbing, breadth D6-gated.

DEVELOPER_DEBT.md D18 / DEVELOPER_DEBT_PLAN.md (calendar-decoupled half).

What is asserted here is ONLY the scaffold's correctness — it does NOT
(and must not) assert any model performance: enabling the breadth on
< D6 data is forbidden by the audit standing rule, so the flag stays
OFF by default and these tests prove exactly that the OFF path is inert
and the ON path is firewall-safe and 1:1.

Invariants:
  1. enabled=False  → IDENTITY: same object, byte-identical frame.
  2. feature_policy D18 firewall: L2/NO/midday banned for the
     price-exogenous OUTCOME models, allowed for return models;
     obs-provenance leak-safe → banned for NEITHER role; the legacy
     LEAK_COLS / PRICE_FEATURE_COLS / PRICE_EXOGENOUS_MODELS are
     UNCHANGED (backward compatible).
  3. assert_no_banned tripwire fires for an L2 col on an outcome model.
  4. Trainer._select_features honours the D18 firewall end-to-end.
  5. enabled=True → only declared contract columns added, joined 1:1
     (row count and (city,target_date) grouping preserved).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.training import feature_policy as fp
from dashbox_ml.training.trainer import Trainer
from dashbox_ml.features.derived_signals import attach_derived_signals


# ── helpers ───────────────────────────────────────────────────────────
def _featured() -> pd.DataFrame:
    ts = pd.date_range("2026-03-01", periods=6, freq="2h", tz="UTC")
    return pd.DataFrame({
        "city": ["nyc"] * 3 + ["lagos"] * 3,
        "bin": [20, 20, 21, 30, 30, 31],
        "timestamp": ts,
        "target_date": ["2026-03-02"] * 3 + ["2026-03-03"] * 3,
        "obs_source": ["NOAA", "open-meteo", "NOAA",
                       "open-meteo", "NOAA", "other"],
        "obs_valid_time": ts - pd.Timedelta(minutes=20),
        "obs_temp": [10.0, 11.0, 12.0, 25.0, 26.0, 27.0],
        "label_actual_temp_c": [12.0, 12.0, 12.0, 27.0, 27.0, 27.0],
    })


# ── 1. OFF = identity (byte-identical) ────────────────────────────────
def test_off_is_identity_same_object():
    df = _featured()
    out = attach_derived_signals(df, enabled=False,
                                 orderbook_dir="X", clean_markets_dir="Y")
    assert out is df, "D18 OFF must return the SAME object (no copy)"


def test_off_is_byte_identical_default():
    df = _featured()
    snap = df.copy(deep=True)
    out = attach_derived_signals(df)            # default enabled=False
    assert list(out.columns) == list(snap.columns)
    pd.testing.assert_frame_equal(out, snap)


# ── 2. feature_policy D18 firewall + backward compat ──────────────────
def test_legacy_policy_sets_unchanged():
    # D18 must not perturb the pre-D18 contract.
    assert fp.LEAK_COLS == {"winning_bin", "actual_temp_c"}
    assert "mid_price" in fp.PRICE_FEATURE_COLS
    assert fp.PRICE_EXOGENOUS_MODELS == {
        "m1_temp_regression", "m2_winning_bin",
        "m6_is_winning", "m7_is_impossible"}


def test_d18_groups_declared():
    assert fp.DERIVED_SIGNAL_GROUPS == {
        "l2_microstructure", "no_side", "midday_timing", "obs_provenance"}
    allc = fp.derived_signal_columns()
    assert "l2_microprice" in allc and "no_mid" in allc
    assert "midday_other_bins_elim" in allc and "obs_src_noaa" in allc
    # union == sum of the four groups, disjoint names
    assert allc == set().union(
        *(fp.derived_signal_columns(g) for g in fp.DERIVED_SIGNAL_GROUPS))


def test_market_derived_firewalled_off_outcome_models():
    out_banned = fp.banned_columns(price_exogenous=True)    # OUTCOME role
    ret_banned = fp.banned_columns(price_exogenous=False)   # RETURN role
    for grp in ("l2_microstructure", "no_side", "midday_timing"):
        cols = fp.derived_signal_columns(grp)
        assert cols <= out_banned, f"{grp} must be banned for outcome models"
        assert not (cols & ret_banned), f"{grp} must be allowed for return"


def test_obs_provenance_is_leak_safe_for_every_role():
    obs = fp.derived_signal_columns("obs_provenance")
    assert not (obs & fp.banned_columns(price_exogenous=True))
    assert not (obs & fp.banned_columns(price_exogenous=False))


def test_return_role_banned_set_still_just_leak():
    # Return models never lose anything new under D18 (they may use it
    # all) → their banned set is STILL exactly LEAK_COLS.
    assert fp.banned_columns(price_exogenous=False) == fp.LEAK_COLS


# ── 3. tripwire ───────────────────────────────────────────────────────
def test_assert_no_banned_tripwire_for_l2_on_outcome():
    with pytest.raises(RuntimeError, match="D4 policy"):
        fp.assert_no_banned(["obs_temp", "l2_microprice"], True, "m1")
    # allowed for a return model
    assert fp.assert_no_banned(["obs_temp", "l2_microprice"], False, "m3")
    # obs-provenance fine for an outcome model
    assert fp.assert_no_banned(["obs_temp", "obs_src_noaa"], True, "m1")


# ── 4. Trainer end-to-end firewall ────────────────────────────────────
def test_trainer_select_features_respects_d18():
    df = _featured()
    df["l2_microprice"] = 0.5            # would be circular for outcome
    df["obs_src_noaa"] = 1.0             # leak-safe everywhere
    common = dict(target_col="label_actual_temp_c",
                  model_type="regression",
                  params={"verbose": -1, "num_boost_round": 3})

    outcome = Trainer(model_name="m1", price_exogenous=True, **common)
    f_o = outcome._select_features(df)
    assert "l2_microprice" not in f_o          # firewalled off outcome
    assert "obs_src_noaa" in f_o               # provenance allowed

    ret = Trainer(model_name="m3", price_exogenous=False, **common)
    f_r = ret._select_features(df)
    assert "l2_microprice" in f_r              # allowed for return
    assert "obs_src_noaa" in f_r


# ── 5. ON path: only declared cols, joined 1:1 ────────────────────────
def _write_orderbook(d):
    ts = pd.date_range("2026-03-01", periods=6, freq="2h", tz="UTC")
    pd.DataFrame({
        "city": ["nyc"] * 3, "timestamp": ts[:3],
        "token_id": ["t"] * 3, "bin": [20, 20, 21], "side": ["YES"] * 3,
        "best_bid": [0.2, 0.21, 0.3], "best_ask": [0.22, 0.23, 0.32],
        "microprice": [0.21, 0.22, 0.31],
        "slip_buy_$100": [0.01, 0.01, 0.02],
        "slip_sell_$100": [0.01, 0.02, 0.01],
        "buy_filled_frac": [1.0, 1.0, 0.9],
        "sell_filled_frac": [1.0, 0.8, 1.0],
        "depth_bid_5": [300.0, 280.0, 150.0],
        "depth_ask_5": [320.0, 300.0, 160.0],
        "imbalance_5": [0.1, -0.1, 0.0],
        "size_to_move_100bps_ask": [500.0, 480.0, 200.0],
        "n_bid_levels": [4, 5, 3], "n_ask_levels": [5, 5, 4],
    }).to_parquet(d / "nyc.parquet", index=False)


def _write_clean_markets(d):
    ts = pd.date_range("2026-03-01", periods=3, freq="2h", tz="UTC")
    rows = []
    for side in ("YES", "NO"):
        rows.append(pd.DataFrame({
            "city": ["nyc"] * 3, "condition_id": ["c1"] * 3,
            "market_type": ["HIGH"] * 3, "target_date": ["2026-03-02"] * 3,
            "bin": [20, 20, 21], "side": [side] * 3, "timestamp": ts,
            "best_bid": [0.2, 0.21, 0.3], "best_ask": [0.22, 0.23, 0.32],
            "bid_depth": [100.0] * 3, "ask_depth": [100.0] * 3,
            "mid": [0.21, 0.22, 0.31], "is_dead_quote": [False] * 3,
            "midday_eliminated": [False, False, True],
            "midday_resolved_at": [pd.NaT, pd.NaT, ts[1]],
        }))
    pd.concat(rows, ignore_index=True).to_parquet(
        d / "nyc.parquet", index=False)


def test_on_path_only_declared_columns_and_1to1(tmp_path):
    ob = tmp_path / "ob"; ob.mkdir()
    cm = tmp_path / "cm"; cm.mkdir()
    _write_orderbook(ob)
    _write_clean_markets(cm)

    df = _featured()
    groups_before = set(df[["city", "target_date"]]
                        .astype(str).agg("|".join, axis=1))
    n0 = len(df)

    out = attach_derived_signals(
        df, enabled=True,
        orderbook_dir=str(ob), clean_markets_dir=str(cm))

    # 1:1 — no row multiplication, grouping preserved (group-disjoint safe)
    assert len(out) == n0, "D18 join must not change row count"
    groups_after = set(out[["city", "target_date"]]
                       .astype(str).agg("|".join, axis=1))
    assert groups_after == groups_before

    # only declared contract columns added
    added = set(out.columns) - set(df.columns)
    assert added, "ON path added nothing — wiring is dead"
    assert added <= fp.derived_signal_columns(), (
        f"undeclared columns leaked from the scaffold: "
        f"{sorted(added - fp.derived_signal_columns())}")
    # at least the L2 + provenance families actually attached
    assert "l2_microprice" in out.columns
    assert "obs_src_noaa" in out.columns


def test_on_path_missing_dirs_is_safe_noop_shape(tmp_path):
    # Defensive: enabled but no parquet present → must not crash, must
    # not multiply rows (only obs-provenance from in-frame cols may add).
    df = _featured()
    out = attach_derived_signals(
        df, enabled=True,
        orderbook_dir=str(tmp_path / "absent_ob"),
        clean_markets_dir=str(tmp_path / "absent_cm"))
    assert len(out) == len(df)
    assert set(out.columns) - set(df.columns) <= fp.derived_signal_columns()
