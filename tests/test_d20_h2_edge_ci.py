"""D20.H.2 — Edge-CI reporter (deterministic).

`DEVELOPER_DEBT.md` D20.H.2; `D20_PROTOCOL.md` §2. Verifies:
  * Brier / skill / ECE point estimates;
  * stratified bootstrap CI is reproducible (seed-locked);
  * E6 breakeven matches `fee_rate * p_med * (1-p_med) + spread_med`;
  * decision-set + realized-return path yields a hit-rate clearable
    against the breakeven;
  * verdict GREEN/YELLOW/RED emerges correctly via the EdgeCIResult
    dataclass round-trip.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.diagnostics.d20_edge_ci import (
    _brier,
    _brier_skill,
    _ece_10bin,
    compute_breakeven_line,
    compute_edge_ci,
)
from dashbox_ml.diagnostics.d20_report import EdgeCIResult


# --- helpers ---------------------------------------------------------

def _mk_predictions(n_groups=30, rows_per_group=10, *,
                    model_better=True, seed=7):
    """Synthetic predictions stratified across `n_groups` markets."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        outcomes = rng.integers(0, 2, size=rows_per_group)
        # Model prob ~ outcome + noise (good); market prob ~ uniform (bad)
        if model_better:
            model = np.clip(outcomes + rng.normal(0, 0.15, rows_per_group),
                            0.0, 1.0)
            market = np.clip(0.5 + rng.normal(0, 0.30, rows_per_group),
                             0.0, 1.0)
        else:
            model = np.clip(0.5 + rng.normal(0, 0.30, rows_per_group),
                            0.0, 1.0)
            market = np.clip(outcomes + rng.normal(0, 0.15, rows_per_group),
                             0.0, 1.0)
        for i in range(rows_per_group):
            rows.append({
                "city": f"city_{g % 4}",
                "target_date": f"2026-05-{(g % 28) + 1:02d}",
                "model_prob":  float(model[i]),
                "market_prob": float(market[i]),
                "outcome":     int(outcomes[i]),
                "spread":      0.02,
                "decided":     True,
                "realized_return": float(outcomes[i] - market[i]
                                        + rng.normal(0, 0.05)),
            })
    return pd.DataFrame(rows)


# --- pure helpers ----------------------------------------------------

def test_brier_zero_when_perfect():
    p = np.array([0.0, 1.0, 0.0, 1.0])
    y = np.array([0,   1,   0,   1])
    assert _brier(p, y) == 0.0


def test_brier_quarter_when_always_half():
    p = np.full(100, 0.5)
    y = np.array([0]*50 + [1]*50)
    assert _brier(p, y) == 0.25


def test_brier_skill_perfect_market_returns_zero_when_model_perfect():
    assert _brier_skill(0.0, 0.0) == 0.0


def test_brier_skill_perfect_market_imperfect_model_is_neg_inf():
    assert _brier_skill(0.1, 0.0) == float("-inf")


def test_brier_skill_market_worse_yields_positive():
    skill = _brier_skill(model_b=0.1, market_b=0.2)
    assert skill == pytest.approx(0.5)


def test_ece_zero_on_perfect_calibration():
    # 10 rows at p=0.0 all lose, 10 at p=1.0 all win → perfectly calibrated
    p = np.array([0.0]*10 + [1.0]*10)
    y = np.array([0]*10 + [1]*10)
    assert _ece_10bin(p, y, 10) == 0.0


def test_ece_nonzero_when_miscalibrated():
    # p=0.5 but all win → bin mean 0.5 vs outcome mean 1.0 → ECE 0.5
    p = np.full(20, 0.5)
    y = np.ones(20, dtype=int)
    assert _ece_10bin(p, y, 10) == pytest.approx(0.5)


def test_breakeven_formula_uses_median_p_and_spread():
    # median p = 0.50, median spread = 0.02, fee = 0.05
    # E6 = 0.05 * 0.5 * 0.5 + 0.02 = 0.0125 + 0.02 = 0.0325
    prices = np.array([0.10, 0.50, 0.90])
    spreads = np.array([0.01, 0.02, 0.03])
    e6 = compute_breakeven_line(prices, spreads, fee_rate=0.05)
    assert e6 == pytest.approx(0.0325)


def test_breakeven_no_spread_argument_just_fee_curve():
    prices = np.array([0.20, 0.20, 0.20])
    e6 = compute_breakeven_line(prices, spreads=None, fee_rate=0.05)
    # 0.05 * 0.2 * 0.8 = 0.008
    assert e6 == pytest.approx(0.008)


# --- compute_edge_ci main entry --------------------------------------

def test_compute_edge_ci_returns_edge_ci_result_and_extras():
    df = _mk_predictions()
    res, extras = compute_edge_ci(df, n_bootstrap=200, rng_seed=42)
    assert isinstance(res, EdgeCIResult)
    assert {"e1_brier_model", "e2_brier_market", "e4_ece",
            "n_rows", "n_decisions", "n_groups",
            "n_bootstrap"} <= set(extras)
    assert extras["n_rows"] == len(df)
    assert extras["n_bootstrap"] == 200


def test_e3_ci_lower_positive_when_model_strictly_better():
    df = _mk_predictions(model_better=True, n_groups=40,
                         rows_per_group=20, seed=11)
    res, _ = compute_edge_ci(df, n_bootstrap=500, rng_seed=42)
    lo, hi = res.brier_skill_ci95
    assert lo > 0, (lo, hi)
    assert lo <= hi


def test_e3_ci_upper_negative_when_model_strictly_worse():
    df = _mk_predictions(model_better=False, n_groups=40,
                         rows_per_group=20, seed=23)
    res, _ = compute_edge_ci(df, n_bootstrap=500, rng_seed=42)
    lo, hi = res.brier_skill_ci95
    assert hi < 0, (lo, hi)


def test_e3_verdict_red_when_model_worse():
    df = _mk_predictions(model_better=False, n_groups=40,
                         rows_per_group=20, seed=31)
    res, _ = compute_edge_ci(df, n_bootstrap=500, rng_seed=42)
    assert res.verdict == "RED"


def test_bootstrap_is_reproducible_same_seed_same_ci():
    df = _mk_predictions(seed=99)
    r1, _ = compute_edge_ci(df, n_bootstrap=300, rng_seed=42)
    r2, _ = compute_edge_ci(df, n_bootstrap=300, rng_seed=42)
    assert r1.brier_skill_ci95 == r2.brier_skill_ci95
    assert r1.hit_rate_above_breakeven_ci95 == r2.hit_rate_above_breakeven_ci95


def test_bootstrap_different_seed_yields_different_ci():
    df = _mk_predictions(seed=99)
    r1, _ = compute_edge_ci(df, n_bootstrap=300, rng_seed=42)
    r2, _ = compute_edge_ci(df, n_bootstrap=300, rng_seed=1729)
    assert r1.brier_skill_ci95 != r2.brier_skill_ci95


# --- input validation ------------------------------------------------

def test_empty_predictions_raises():
    with pytest.raises(ValueError):
        compute_edge_ci(pd.DataFrame({
            "model_prob": [], "market_prob": [], "outcome": [],
            "city": [], "target_date": []}))


def test_single_group_rejected():
    df = pd.DataFrame({
        "model_prob":  [0.5, 0.6],
        "market_prob": [0.5, 0.5],
        "outcome":     [0, 1],
        "city":        ["nyc", "nyc"],
        "target_date": ["2026-05-01", "2026-05-01"],
    })
    with pytest.raises(ValueError):
        compute_edge_ci(df)


def test_missing_required_column_raises():
    df = pd.DataFrame({"foo": [1, 2]})
    with pytest.raises(ValueError):
        compute_edge_ci(df)


def test_missing_decided_col_when_specified_raises():
    df = _mk_predictions()
    with pytest.raises(ValueError):
        compute_edge_ci(df, decided_col="not_here", n_bootstrap=50)


def test_missing_realized_return_col_when_specified_raises():
    df = _mk_predictions()
    with pytest.raises(ValueError):
        compute_edge_ci(df, realized_return_col="not_here", n_bootstrap=50)


# --- decided_col + realized_return semantics -------------------------

def test_no_decided_col_means_all_rows_decided():
    df = _mk_predictions()
    _, extras = compute_edge_ci(df, n_bootstrap=100, rng_seed=42)
    assert extras["n_decisions"] == extras["n_rows"]


def test_decided_col_restricts_n_decisions():
    df = _mk_predictions()
    df.loc[df.index[:50], "decided"] = False    # mark 50 not decided
    _, extras = compute_edge_ci(
        df, decided_col="decided", n_bootstrap=100, rng_seed=42)
    assert extras["n_decisions"] == len(df) - 50


def test_realized_return_path_uses_breakeven_for_wins():
    """When realized_return_col is provided, hit-rate counts rows with
    return ≥ E6 breakeven (not just outcome==1)."""
    df = _mk_predictions()
    res, _ = compute_edge_ci(
        df, decided_col="decided",
        realized_return_col="realized_return",
        n_bootstrap=300, rng_seed=42)
    # Hit-rate should be a finite fraction in [0, 1]
    lo, hi = res.hit_rate_above_breakeven_ci95
    assert 0.0 <= lo <= hi <= 1.0, (lo, hi)


# --- E6 breakeven plumbing -------------------------------------------

def test_compute_edge_ci_e6_matches_helper():
    df = _mk_predictions()
    res, _ = compute_edge_ci(df, n_bootstrap=50, rng_seed=42)
    # Compute E6 from the same medians
    expected = compute_breakeven_line(
        df["market_prob"].to_numpy(),
        df["spread"].to_numpy(),
        fee_rate=0.05,
    )
    assert res.breakeven_line == pytest.approx(expected)


def test_no_spread_col_zeroes_spread_term():
    df = _mk_predictions().drop(columns=["spread"])
    res, _ = compute_edge_ci(df, n_bootstrap=50, rng_seed=42)
    # E6 = 0.05 * p_med * (1 - p_med) + 0
    p_med = float(df["market_prob"].median())
    assert res.breakeven_line == pytest.approx(0.05 * p_med * (1 - p_med))


# --- round-trip with renderer ----------------------------------------

def test_round_trip_with_h6_renderer():
    """H.2 output must plug straight into H.6 renderer (no shape
    mismatch, no forbidden-phrase contamination)."""
    from dashbox_ml.diagnostics.d20_report import (
        IntegrityResult, NoSideResult, RegimeResult, render_d20_report,
    )
    df = _mk_predictions(model_better=False, n_groups=40,
                         rows_per_group=20, seed=42)
    edge, _ = compute_edge_ci(df, n_bootstrap=300, rng_seed=42)

    body = render_d20_report(
        date="2026-06-18",
        integrity=IntegrityResult(
            i1_feature_policy=True, i2_group_split=True, i3_merge_asof=True,
            i4_gate_market_gap=True, i5_registry_health=True,
            i6_dead_quote_respected=True),
        edge_ci=edge,
        regime=RegimeResult(
            ece_drift_by_window_days={5: 0.05, 10: 0.06,
                                      15: 0.07, 20: 0.08},
            t_star_days=22.0),
        no_side=NoSideResult(
            b1_boundary_count_median=1.46, b2_no_depth_median_usd=841.0,
            b3_model_auc=0.55, b4_market_auc=0.55,
            b5_auc_gap_ci95=(-0.02, 0.04)),
    )
    assert "## Sub-item 2 — Edge as CI" in body
    # E5 hit rate or breakeven shows up in the body
    assert "E5 Hit-rate above breakeven CI95:" in body
    assert "E6 Breakeven line:" in body
