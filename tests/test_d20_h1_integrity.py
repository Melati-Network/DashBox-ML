"""D20.H.1 — Day-30 pipeline integrity harness (deterministic).

`DEVELOPER_DEBT.md` D20.H.1; `D20_PROTOCOL.md` §1. Verifies each I1–I6
check + the :func:`run_integrity_checks` orchestrator on small,
synthetic fixtures. No real training required.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from dashbox_ml.diagnostics.d20_integrity import (
    check_i1_feature_policy,
    check_i2_group_split,
    check_i3_merge_asof_one_to_one,
    check_i4_gate_behaviour,
    check_i5_registry_health,
    check_i6_dead_quote_respected,
    run_integrity_checks,
)


# =====================================================================
# I1 — feature_policy
# =====================================================================

def test_i1_passes_on_legal_lists():
    feats = {
        "m1_temp_regression": ["temp_c", "humidity", "obs_lag_minutes"],
        "m3_predicted_return_2h": ["mid_price", "spread_pct", "fc_disagreement"],
    }
    ok, detail = check_i1_feature_policy(feats)
    assert ok, detail
    assert "2 model(s) clean" in detail


def test_i1_fails_on_price_feature_in_outcome_model():
    feats = {
        "m1_temp_regression": ["temp_c", "mid_price"],     # m1 is outcome → price banned
        "m3_predicted_return_2h": ["temp_c", "mid_price"], # m3 is return → ok
    }
    ok, detail = check_i1_feature_policy(feats)
    assert not ok
    assert "m1_temp_regression" in detail


def test_i1_fails_on_leak_column_for_any_model():
    feats = {
        "m3_predicted_return_2h": ["temp_c", "winning_bin"],   # leak
    }
    ok, detail = check_i1_feature_policy(feats)
    assert not ok
    assert "winning_bin" in detail


def test_i1_empty_input_is_fail():
    ok, detail = check_i1_feature_policy({})
    assert not ok
    assert "empty" in detail


# =====================================================================
# I2 — group_split OVERLAP == 0
# =====================================================================

def _mk_split_df(folds, train_mask=None, holdout_id=None):
    rows = []
    for fid, groups in folds.items():
        for (city, td) in groups:
            rows.append({"city": city, "target_date": td, "fold": fid})
    df = pd.DataFrame(rows)
    if train_mask is not None:
        df["train"] = train_mask[:len(df)]
    return df


def test_i2_passes_when_folds_disjoint_and_holdout_clean():
    df = _mk_split_df({
        0: [("nyc", "2026-05-01"), ("nyc", "2026-05-02")],
        1: [("nyc", "2026-05-03"), ("hk",  "2026-05-04")],
        2: [("hk",  "2026-05-05"), ("ldn", "2026-05-06")],
    })
    ok, detail = check_i2_group_split(
        df, group_cols=("city", "target_date"),
        holdout_ids={"2026-05-99"},  # not present → clean
        holdout_col="target_date",
        n_folds=3,
    )
    assert ok, detail


def test_i2_fails_when_two_folds_share_a_market():
    df = _mk_split_df({
        0: [("nyc", "2026-05-01")],
        1: [("nyc", "2026-05-01")],   # SAME market as fold 0
    })
    ok, detail = check_i2_group_split(df, n_folds=2)
    assert not ok
    assert "overlap" in detail.lower()


def test_i2_fails_when_holdout_is_touched():
    df = _mk_split_df({
        0: [("nyc", "2026-05-01"), ("hk",  "2026-05-02")],
    })
    ok, detail = check_i2_group_split(
        df, holdout_ids={"2026-05-02"}, holdout_col="target_date", n_folds=1)
    assert not ok
    assert "holdout" in detail.lower()


def test_i2_fails_on_train_test_overlap():
    df = pd.DataFrame({
        "city":        ["nyc", "nyc"],
        "target_date": ["2026-05-01", "2026-05-01"],
        "train":       [True, False],     # same market on both sides
    })
    ok, detail = check_i2_group_split(df)
    assert not ok
    assert "train/test" in detail


def test_i2_fails_when_missing_group_col():
    df = pd.DataFrame({"city": ["nyc"]})  # no target_date
    ok, detail = check_i2_group_split(df)
    assert not ok
    assert "target_date" in detail


# =====================================================================
# I3 — merge_asof 1:1
# =====================================================================

def _mk_keyed(keys):
    return pd.DataFrame(keys, columns=["timestamp", "city", "bin"])


def test_i3_passes_on_clean_1_to_1():
    keys = [
        ("2026-05-21T00:00:00", "nyc", 15),
        ("2026-05-21T00:15:00", "nyc", 16),
    ]
    aligned = _mk_keyed(keys)
    orderbook = _mk_keyed(keys)
    clean = _mk_keyed(keys)
    ok, detail = check_i3_merge_asof_one_to_one(aligned, orderbook, clean)
    assert ok, detail
    assert "orderbook=1:1" in detail
    assert "clean_markets=1:1" in detail


def test_i3_fails_on_duplicate_aligned_rows():
    keys = [
        ("2026-05-21T00:00:00", "nyc", 15),
        ("2026-05-21T00:00:00", "nyc", 15),   # dup
    ]
    aligned = _mk_keyed(keys)
    ok, detail = check_i3_merge_asof_one_to_one(aligned)
    assert not ok
    assert "duplicate" in detail


def test_i3_fails_on_orphan_in_orderbook():
    aligned = _mk_keyed([("2026-05-21T00:00:00", "nyc", 15)])
    orderbook = _mk_keyed([("2026-05-21T01:00:00", "nyc", 99)])
    ok, detail = check_i3_merge_asof_one_to_one(aligned, orderbook)
    assert not ok
    assert "orphan" in detail


def test_i3_optional_inputs_recorded_as_skipped():
    aligned = _mk_keyed([("2026-05-21T00:00:00", "nyc", 15)])
    ok, detail = check_i3_merge_asof_one_to_one(aligned)
    assert ok
    assert "orderbook=skipped" in detail
    assert "clean_markets=skipped" in detail


# =====================================================================
# I4 — GATE behaviour
# =====================================================================

def _iso(h):
    return f"2026-05-21T{h:02d}:00:00+00:00"


def test_i4_passes_when_gate_classifies_correctly():
    results = [
        {"city": "active", "status": "OK", "issues": [],
         "obs_max": _iso(12), "fc_max": _iso(12), "tick_max": _iso(12)},
        # Stale weather + no recent ticks → D17 rule 2 candidate, D19
        # downgrades to MARKET_GAP, D17.V.1 does not touch it.
        {"city": "no_market_stale", "status": "OK", "issues": [],
         "obs_max": _iso(2), "fc_max": _iso(2), "tick_max": _iso(1)},
        # Fresh weather + no recent ticks → D17.V.1 catches as MARKET_GAP.
        {"city": "no_market_fresh", "status": "OK", "issues": [],
         "obs_max": _iso(12), "fc_max": _iso(12), "tick_max": _iso(2)},
    ]
    expected = {
        "active":           "OK",
        "no_market_stale":  "MARKET_GAP",
        "no_market_fresh":  "MARKET_GAP",
    }
    ok, detail = check_i4_gate_behaviour(results, expected, lag_h=6.0)
    assert ok, detail


def test_i4_fails_when_verdict_mismatch():
    results = [
        {"city": "x", "status": "OK", "issues": [], "tick_max": _iso(12)},
    ]
    expected = {"x": "MARKET_GAP"}  # impossible — only city, no cohort gap
    ok, detail = check_i4_gate_behaviour(results, expected, lag_h=6.0)
    assert not ok
    assert "expected='MARKET_GAP'" in detail


# =====================================================================
# I5 — registry health + snapshot
# =====================================================================

def _make_registry_fixture(root: Path, *,
                           with_active=True, with_snapshot=True):
    """Build a minimal valid (or selectively invalid) D8 fixture."""
    models_dir = root / "baseline_v1"
    models_dir.mkdir(parents=True, exist_ok=True)
    pkl = models_dir / "m1.pkl"
    pkl.write_bytes(b"stub")
    registry_path = models_dir / "registry.json"
    entries = []
    if with_active:
        entries.append({
            "model_name": "m1_temp_regression",
            "file_path": "m1.pkl",
            "is_active": True,
        })
    registry_path.write_text(json.dumps({"models": entries}))
    if with_snapshot:
        snaps = root / "_snapshots"
        (snaps / "baseline_v1_20260520T120000000000Z").mkdir(parents=True)
    return registry_path, models_dir


def test_i5_passes_on_healthy_registry_with_snapshot(tmp_path):
    reg, mdir = _make_registry_fixture(tmp_path)
    ok, detail = check_i5_registry_health(reg, mdir)
    assert ok, detail
    assert "1 snapshot" in detail


def test_i5_fails_when_no_active_registry(tmp_path):
    reg, mdir = _make_registry_fixture(tmp_path, with_active=False)
    ok, detail = check_i5_registry_health(reg, mdir)
    assert not ok
    assert "ACTIVE" in detail or "active" in detail


def test_i5_fails_when_no_snapshot(tmp_path):
    reg, mdir = _make_registry_fixture(tmp_path, with_snapshot=False)
    ok, detail = check_i5_registry_health(reg, mdir, require_snapshot=True)
    assert not ok
    assert "snapshot" in detail


def test_i5_snapshot_optional_when_disabled(tmp_path):
    reg, mdir = _make_registry_fixture(tmp_path, with_snapshot=False)
    ok, detail = check_i5_registry_health(reg, mdir, require_snapshot=False)
    assert ok, detail
    assert "registry OK" in detail


# =====================================================================
# I6 — is_dead_quote respected
# =====================================================================

def test_i6_passes_when_dead_rows_are_all_flagged():
    df = pd.DataFrame({
        "best_bid":     [0.40, 0.001, 0.50],
        "best_ask":     [0.60, 0.999, 0.55],
        "mid_price":    [0.50, 0.50,  0.525],
        "is_dead_quote": [False, True,  False],
    })
    ok, detail = check_i6_dead_quote_respected(df)
    assert ok, detail


def test_i6_fails_when_dead_pattern_unflagged():
    df = pd.DataFrame({
        "best_bid":     [0.40, 0.001],
        "best_ask":     [0.60, 0.999],
        "mid_price":    [0.50, 0.50],
        "is_dead_quote": [False, False],   # row 2 should be True
    })
    ok, detail = check_i6_dead_quote_respected(df)
    assert not ok
    assert "dead-quote pattern" in detail


def test_i6_fails_when_dead_col_missing():
    df = pd.DataFrame({"mid_price": [0.50], "best_bid": [0.001],
                       "best_ask": [0.999]})
    ok, detail = check_i6_dead_quote_respected(df)
    assert not ok
    assert "is_dead_quote" in detail


def test_i6_passes_when_no_mid_col_at_all():
    df = pd.DataFrame({"temp_c": [20.0, 21.5]})
    ok, detail = check_i6_dead_quote_respected(df)
    assert ok                                  # nothing to check


# =====================================================================
# Orchestrator
# =====================================================================

def test_orchestrator_returns_integrity_ok_when_all_inputs_clean(tmp_path):
    reg, mdir = _make_registry_fixture(tmp_path)
    keys = [("2026-05-21T00:00:00", "nyc", 15)]
    aligned = _mk_keyed(keys)
    res = run_integrity_checks(
        feature_lists={"m1_temp_regression": ["temp_c"]},
        split_df=_mk_split_df({
            0: [("nyc", "2026-05-01")],
            1: [("hk",  "2026-05-02")],
            2: [("ldn", "2026-05-03")],
        }),
        split_holdout_ids={"2026-05-99"},
        aligned=aligned,
        orderbook=_mk_keyed(keys),
        clean_markets=_mk_keyed(keys),
        gate_results=[
            {"city": "active", "status": "OK", "issues": [],
             "obs_max": _iso(12), "fc_max": _iso(12), "tick_max": _iso(12)},
        ],
        gate_expected={"active": "OK"},
        registry_path=reg,
        models_dir=mdir,
        dead_quote_df=pd.DataFrame({
            "best_bid":     [0.40],
            "best_ask":     [0.60],
            "mid_price":    [0.50],
            "is_dead_quote": [False],
        }),
    )
    assert res.verdict == "INTEGRITY_OK", res.details


def test_orchestrator_fails_loud_when_any_input_missing():
    res = run_integrity_checks()
    assert res.verdict == "INTEGRITY_FAIL"
    # All six should be flagged as "input not provided"
    for key in ("i1_feature_policy", "i2_group_split", "i3_merge_asof",
                "i4_gate_market_gap", "i5_registry_health",
                "i6_dead_quote_respected"):
        assert res.details[key] == "input not provided"


def test_orchestrator_single_failure_yields_integrity_fail(tmp_path):
    reg, mdir = _make_registry_fixture(tmp_path)
    keys = [("2026-05-21T00:00:00", "nyc", 15)]
    res = run_integrity_checks(
        feature_lists={"m1_temp_regression": ["mid_price"]},   # FAIL (only)
        split_df=_mk_split_df({
            0: [("nyc", "2026-05-01")], 1: [("hk", "2026-05-02")],
            2: [("ldn", "2026-05-03")],
        }),
        aligned=_mk_keyed(keys),
        gate_results=[{"city": "x", "status": "OK", "issues": [],
                       "tick_max": _iso(12)}],
        gate_expected={"x": "OK"},
        registry_path=reg, models_dir=mdir,
        dead_quote_df=pd.DataFrame({
            "best_bid": [0.40], "best_ask": [0.60],
            "mid_price": [0.50], "is_dead_quote": [False],
        }),
    )
    assert res.verdict == "INTEGRITY_FAIL"
    assert res.i1_feature_policy is False
    # other 5 must still pass to prove I1 alone is the cause
    assert res.i2_group_split is True
    assert res.i3_merge_asof is True
    assert res.i4_gate_market_gap is True
    assert res.i5_registry_health is True
    assert res.i6_dead_quote_respected is True


def test_orchestrator_result_round_trips_through_renderer(tmp_path):
    """Integrity orchestrator + report renderer interop."""
    from dashbox_ml.diagnostics.d20_report import (
        EdgeCIResult, NoSideResult, RegimeResult, render_d20_report,
    )
    reg, mdir = _make_registry_fixture(tmp_path)
    keys = [("2026-05-21T00:00:00", "nyc", 15)]
    integ = run_integrity_checks(
        feature_lists={"m1_temp_regression": ["temp_c"]},
        split_df=_mk_split_df({
            0: [("nyc", "2026-05-01")], 1: [("hk", "2026-05-02")],
            2: [("ldn", "2026-05-03")],
        }),
        aligned=_mk_keyed(keys),
        gate_results=[{"city": "active", "status": "OK", "issues": [],
                       "tick_max": _iso(12)}],
        gate_expected={"active": "OK"},
        registry_path=reg, models_dir=mdir,
        dead_quote_df=pd.DataFrame({
            "best_bid": [0.40], "best_ask": [0.60],
            "mid_price": [0.50], "is_dead_quote": [False],
        }),
    )
    body = render_d20_report(
        date="2026-06-18",
        integrity=integ,
        edge_ci=EdgeCIResult(brier_skill_ci95=(-0.01, 0.03),
                             hit_rate_above_breakeven_ci95=(0.0, 0.1),
                             breakeven_line=0.05),
        regime=RegimeResult(
            ece_drift_by_window_days={5: 0.04, 10: 0.05,
                                      15: 0.06, 20: 0.07},
            t_star_days=22.0),
        no_side=NoSideResult(
            b1_boundary_count_median=1.46, b2_no_depth_median_usd=841.0,
            b3_model_auc=0.60, b4_market_auc=0.58,
            b5_auc_gap_ci95=(-0.02, 0.04)),
    )
    assert "INTEGRITY_OK" in body
