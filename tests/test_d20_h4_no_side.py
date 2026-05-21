"""D20.H.4 — NO-side boundary probe (deterministic).

`DEVELOPER_DEBT.md` D20.H.4; `D20_PROTOCOL.md` §4. Verifies:
  * AUC primitive on hand-crafted cases;
  * boundary extraction (winner + ±offset only);
  * SHARPER / INDISTINGUISHABLE / DULLER verdicts emerge correctly;
  * stratified bootstrap on `condition_id` is reproducible;
  * round-trip H.4 → H.6 renderer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.diagnostics.d20_no_side import (
    _binary_auc,
    _boundary_count_per_market,
    _boundary_rows,
    compute_no_side_boundary,
)
from dashbox_ml.diagnostics.d20_report import NoSideResult


# --- AUC primitive ---------------------------------------------------

def test_auc_perfect_separation_returns_one():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0,   0,   1,   1])
    assert _binary_auc(scores, labels) == pytest.approx(1.0)


def test_auc_reversed_returns_zero():
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    labels = np.array([0,   0,   1,   1])
    assert _binary_auc(scores, labels) == pytest.approx(0.0)


def test_auc_random_returns_half_in_balance():
    rng = np.random.default_rng(0)
    n = 1000
    scores = rng.uniform(0, 1, n)
    labels = rng.integers(0, 2, n)
    # tolerance allows ~stderr from random
    assert 0.45 < _binary_auc(scores, labels) < 0.55


def test_auc_single_class_returns_nan():
    scores = np.array([0.1, 0.5, 0.9])
    all_zero = np.array([0, 0, 0])
    all_one  = np.array([1, 1, 1])
    assert np.isnan(_binary_auc(scores, all_zero))
    assert np.isnan(_binary_auc(scores, all_one))


def test_auc_handles_ties_via_average_ranks():
    # Tie at score 0.5: half should be considered as positive of pair
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    labels = np.array([0,   1,   0,   1])
    # All scores equal → AUC = 0.5 (random)
    assert _binary_auc(scores, labels) == pytest.approx(0.5)


# --- boundary extraction --------------------------------------------

def _mk_market(market_id, winner, model_for_winner, model_for_boundary,
               market_for_winner=0.55, market_for_boundary=0.45,
               offsets=(-2, -1, 0, 1, 2), depths=None):
    rows = []
    for off in offsets:
        b = winner + off
        rows.append({
            "condition_id": market_id,
            "bin": b,
            "winner_bin": winner,
            "model_prob":  model_for_winner if off == 0
                            else model_for_boundary,
            "market_prob": market_for_winner if off == 0
                            else market_for_boundary,
            "no_depth": (depths.get(b, 1000.0) if depths
                         else 1000.0 + abs(off) * 100),
        })
    return rows


def test_boundary_rows_returns_only_winner_and_offset_one():
    rows = _mk_market("m1", winner=15, model_for_winner=0.8,
                      model_for_boundary=0.3)
    df = pd.DataFrame(rows)
    sub = _boundary_rows(df, "condition_id", "bin", "winner_bin", 1)
    # winner (15) + bins 14, 16
    assert set(sub["bin"]) == {14, 15, 16}
    assert sub["_is_winner"].sum() == 1


def test_boundary_count_per_market_returns_two_when_both_sides_present():
    rows = []
    for mid in ("m1", "m2"):
        rows.extend(_mk_market(mid, winner=15, model_for_winner=0.8,
                                model_for_boundary=0.3))
    df = pd.DataFrame(rows)
    counts = _boundary_count_per_market(df, "condition_id", "bin",
                                          "winner_bin", 1)
    assert dict(counts) == {"m1": 2, "m2": 2}


def test_boundary_count_excludes_unresolved_markets():
    rows = _mk_market("m1", winner=15, model_for_winner=0.8,
                      model_for_boundary=0.3)
    # Add an unresolved market (winner_bin NaN)
    for off in (-1, 0, 1):
        rows.append({"condition_id": "m_unresolved",
                     "bin": 10 + off, "winner_bin": np.nan,
                     "model_prob": 0.5, "market_prob": 0.5,
                     "no_depth": 1000.0})
    df = pd.DataFrame(rows)
    counts = _boundary_count_per_market(df, "condition_id", "bin",
                                          "winner_bin", 1)
    assert "m_unresolved" not in counts.index
    assert counts["m1"] == 2


# --- main entry: verdict tri-state ----------------------------------

def _mk_sharper_dataset(n_markets=40, seed=0):
    """Model partially separates winner from boundary; market is
    essentially random. Overlap on both is large enough that bootstrap
    variance is non-trivial → CI moves with seed."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_markets):
        winner = int(rng.integers(10, 21))
        for off in (-2, -1, 0, 1, 2):
            b = winner + off
            is_winner = (off == 0)
            # Model: winner ~0.65 mean, boundary ~0.35 mean, std 0.18
            # → significant overlap, AUC ≈ 0.75-0.85
            mp = np.clip(rng.normal(0.65 if is_winner else 0.35, 0.18),
                         0.01, 0.99)
            # Market: ~uniform around 0.5 → AUC ≈ 0.5
            kp = np.clip(rng.uniform(0.30, 0.70), 0.01, 0.99)
            rows.append({
                "condition_id": f"m{i}",
                "bin": b,
                "winner_bin": winner,
                "model_prob":  float(mp),
                "market_prob": float(kp),
                "no_depth": float(rng.uniform(500, 1500)),
            })
    return pd.DataFrame(rows)


def _mk_duller_dataset(n_markets=40, seed=1):
    """Market sharper than model — flip of sharper fixture."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_markets):
        winner = int(rng.integers(10, 21))
        for off in (-2, -1, 0, 1, 2):
            b = winner + off
            is_winner = (off == 0)
            # Model: essentially random
            mp = np.clip(rng.uniform(0.30, 0.70), 0.01, 0.99)
            # Market: partially separates (AUC ≈ 0.75-0.85)
            kp = np.clip(rng.normal(0.65 if is_winner else 0.35, 0.18),
                         0.01, 0.99)
            rows.append({
                "condition_id": f"m{i}",
                "bin": b,
                "winner_bin": winner,
                "model_prob":  float(mp),
                "market_prob": float(kp),
                "no_depth": float(rng.uniform(500, 1500)),
            })
    return pd.DataFrame(rows)


def _mk_random_dataset(n_markets=40, seed=2):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_markets):
        winner = int(rng.integers(10, 21))
        for off in (-2, -1, 0, 1, 2):
            rows.append({
                "condition_id": f"m{i}",
                "bin": winner + off,
                "winner_bin": winner,
                "model_prob":  float(rng.uniform(0.3, 0.7)),
                "market_prob": float(rng.uniform(0.3, 0.7)),
                "no_depth": 1000.0,
            })
    return pd.DataFrame(rows)


def test_verdict_sharper_when_model_separates_better_than_market():
    df = _mk_sharper_dataset(n_markets=40, seed=0)
    res, extras = compute_no_side_boundary(df, n_bootstrap=500,
                                           rng_seed=42)
    assert isinstance(res, NoSideResult)
    assert res.verdict == "SHARPER", res.b5_auc_gap_ci95


def test_verdict_duller_when_market_separates_better_than_model():
    df = _mk_duller_dataset(n_markets=40, seed=1)
    res, _ = compute_no_side_boundary(df, n_bootstrap=500, rng_seed=42)
    assert res.verdict == "DULLER", res.b5_auc_gap_ci95


def test_verdict_indistinguishable_when_both_random():
    df = _mk_random_dataset(n_markets=40, seed=2)
    res, _ = compute_no_side_boundary(df, n_bootstrap=500, rng_seed=42)
    assert res.verdict == "INDISTINGUISHABLE", res.b5_auc_gap_ci95


# --- B1 / B2 fidelity -----------------------------------------------

def test_b1_median_count_two_when_both_offsets_present():
    df = _mk_sharper_dataset(n_markets=10, seed=0)
    res, _ = compute_no_side_boundary(df, n_bootstrap=50, rng_seed=42)
    # Each synthetic market has bins winner±1, winner±2, winner → at
    # ±1 there are 2 boundary bins per market → median = 2
    assert res.b1_boundary_count_median == pytest.approx(2.0)


def test_b2_depth_median_uses_boundary_rows_only():
    """B2 should reflect the depth of boundary rows, not the winner row."""
    rows = []
    for mid in ("m1", "m2", "m3"):
        rows.extend(_mk_market(
            mid, winner=15, model_for_winner=0.8, model_for_boundary=0.3,
            offsets=(-1, 0, 1),
            depths={14: 100.0, 15: 9999.0, 16: 100.0}))   # winner inflated
    df = pd.DataFrame(rows)
    res, _ = compute_no_side_boundary(df, n_bootstrap=50, rng_seed=42)
    # Should be 100 (boundary), not the inflated 9999 (winner)
    assert res.b2_no_depth_median_usd == pytest.approx(100.0)


def test_b2_zero_when_no_depth_column_missing():
    df = _mk_sharper_dataset(n_markets=10, seed=0).drop(columns=["no_depth"])
    res, _ = compute_no_side_boundary(df, n_bootstrap=50, rng_seed=42)
    assert res.b2_no_depth_median_usd == 0.0


# --- bootstrap reproducibility --------------------------------------

def test_bootstrap_same_seed_same_ci():
    df = _mk_sharper_dataset(n_markets=20, seed=11)
    r1, _ = compute_no_side_boundary(df, n_bootstrap=200, rng_seed=42)
    r2, _ = compute_no_side_boundary(df, n_bootstrap=200, rng_seed=42)
    assert r1.b5_auc_gap_ci95 == r2.b5_auc_gap_ci95


def test_bootstrap_different_seed_different_ci():
    df = _mk_sharper_dataset(n_markets=20, seed=11)
    r1, _ = compute_no_side_boundary(df, n_bootstrap=200, rng_seed=42)
    r2, _ = compute_no_side_boundary(df, n_bootstrap=200, rng_seed=99)
    assert r1.b5_auc_gap_ci95 != r2.b5_auc_gap_ci95


# --- input validation -----------------------------------------------

def test_empty_predictions_raises():
    with pytest.raises(ValueError):
        compute_no_side_boundary(pd.DataFrame())


def test_missing_required_column_raises():
    df = pd.DataFrame({"foo": [1, 2]})
    with pytest.raises(ValueError):
        compute_no_side_boundary(df)


def test_single_market_rejected():
    rows = _mk_market("only_m", winner=15, model_for_winner=0.8,
                      model_for_boundary=0.3)
    df = pd.DataFrame(rows)
    with pytest.raises(ValueError):
        compute_no_side_boundary(df, n_bootstrap=10)


# --- extras ---------------------------------------------------------

def test_extras_includes_market_count_and_point_estimates():
    df = _mk_sharper_dataset(n_markets=20, seed=0)
    _, extras = compute_no_side_boundary(df, n_bootstrap=100, rng_seed=42)
    assert extras["n_markets"] == 20
    # Each market has 3 (winner, ±1) rows → 60 pairs total
    assert extras["n_pairs"] == 60
    assert "b3_point" in extras
    assert "b4_point" in extras
    assert "b5_point" in extras


# --- round-trip with renderer ---------------------------------------

def test_round_trip_with_h6_renderer():
    from dashbox_ml.diagnostics.d20_report import (
        EdgeCIResult, IntegrityResult, RegimeResult, render_d20_report,
    )
    df = _mk_sharper_dataset(n_markets=20, seed=0)
    no_side, _ = compute_no_side_boundary(df, n_bootstrap=200,
                                           rng_seed=42)
    body = render_d20_report(
        date="2026-06-18",
        integrity=IntegrityResult(
            i1_feature_policy=True, i2_group_split=True, i3_merge_asof=True,
            i4_gate_market_gap=True, i5_registry_health=True,
            i6_dead_quote_respected=True),
        edge_ci=EdgeCIResult(brier_skill_ci95=(0.0, 0.0),
                             hit_rate_above_breakeven_ci95=(0.0, 0.0),
                             breakeven_line=0.0),
        regime=RegimeResult(
            ece_drift_by_window_days={5: 0.05, 10: 0.06,
                                      15: 0.07, 20: 0.08},
            t_star_days=None),
        no_side=no_side,
    )
    assert "## Sub-item 4 — NO-side boundary" in body
    assert "B5 AUC gap CI95:" in body
    assert no_side.verdict in body
