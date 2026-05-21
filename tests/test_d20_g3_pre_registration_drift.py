"""D20.G.3 — Pre-registration drift detector (deterministic).

`DEVELOPER_DEBT.md` D20.G.3; `D20_PROTOCOL.md` §0 + §7. Verifies:
  * the current ``docs/D20_PROTOCOL.md`` byte-matches the locked hash;
  * all expected I/E/R/B metric IDs are present in the protocol text;
  * code-side thresholds (regime / no-side / holdout / bootstrap)
    match the lock;
  * a synthetic drift in the protocol file IS detected;
  * the failure message contains the operator-friendly "protocol drift
    — log §7 amendment" phrase.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dashbox_ml.diagnostics.d20_lock import (
    EXPECTED_METRIC_IDS,
    EXPECTED_THRESHOLDS,
    PROTOCOL_LOCK_DATE,
    PROTOCOL_PATH_REL,
    PROTOCOL_SHA256,
    compute_protocol_sha256,
    verify_protocol_lock,
)

REPO = Path(__file__).resolve().parent.parent


# --- guards on the lock module itself --------------------------------

def test_lock_date_is_iso():
    assert PROTOCOL_LOCK_DATE == "2026-05-21"


def test_expected_metric_id_count_matches_protocol_intent():
    """6 integrity + 6 edge-CI + 3 regime + 5 no-side = 20."""
    assert len(EXPECTED_METRIC_IDS) == 20


def test_expected_thresholds_set_contains_protocol_locks():
    for key in ("regime_stable_min_days", "regime_moderate_min_days",
                "no_side_sharper_min_b5", "holdout_tail_fraction",
                "ece_n_bins", "edge_ci_bootstrap_b",
                "regime_doubling_factor"):
        assert key in EXPECTED_THRESHOLDS


# --- live verification: current repo state must be clean -------------

def test_protocol_lock_clean_on_current_repo():
    """Single CI gate: if this fails, follow the message — append §7
    amendment + bump PROTOCOL_SHA256."""
    findings = verify_protocol_lock()
    assert findings == [], "\n".join(findings)


def test_recompute_hash_matches_locked():
    """Catch a sneaky byte-changing edit (e.g. CRLF/LF flip) that the
    hash check would surface."""
    actual = compute_protocol_sha256(REPO / PROTOCOL_PATH_REL)
    assert actual == PROTOCOL_SHA256, (
        f"PROTOCOL_SHA256 in d20_lock.py is {PROTOCOL_SHA256!r} but "
        f"actual file hashes to {actual!r}. Either revert the file or "
        f"append §7 amendment + bump PROTOCOL_SHA256."
    )


# --- synthetic drift detection ---------------------------------------

def test_detects_hash_drift(tmp_path):
    """An edited protocol file must surface the operator-friendly
    failure message."""
    p = tmp_path / "drifted.md"
    p.write_text(
        (REPO / PROTOCOL_PATH_REL).read_text(encoding="utf-8")
        + "\n\n<!-- accidental edit -->\n",
        encoding="utf-8")
    findings = verify_protocol_lock(protocol_path=p)
    assert any("protocol drift — log §7 amendment" in f
               for f in findings), findings
    assert any("SHA256 mismatch" in f for f in findings)


def test_detects_missing_metric_id(tmp_path):
    """Strip a metric ID line → must flag."""
    src = (REPO / PROTOCOL_PATH_REL).read_text(encoding="utf-8")
    # Remove the I3 row from the integrity table
    drifted = src.replace("| **I3** |", "| **XYZ** |")
    p = tmp_path / "no_i3.md"
    p.write_text(drifted, encoding="utf-8")
    findings = verify_protocol_lock(protocol_path=p, skip_hash=True)
    # Should report I3 missing (and XYZ as extra)
    joined = "\n".join(findings)
    assert "I3" in joined, findings


def test_skip_hash_lets_id_check_run_independently(tmp_path):
    """skip_hash=True must not silence the metric-ID / threshold
    cross-checks."""
    src = (REPO / PROTOCOL_PATH_REL).read_text(encoding="utf-8")
    drifted = src.replace("| **B5** |", "| **NEW_METRIC** |")
    p = tmp_path / "drifted.md"
    p.write_text(drifted, encoding="utf-8")
    findings = verify_protocol_lock(protocol_path=p, skip_hash=True)
    joined = "\n".join(findings)
    assert "B5" in joined or "missing" in joined


def test_missing_protocol_file_is_caught(tmp_path):
    findings = verify_protocol_lock(protocol_path=tmp_path / "no_file.md")
    assert any("missing" in f for f in findings)


# --- code-side threshold sentinels -----------------------------------

def test_holdout_fraction_drift_is_detected_via_introspection():
    """Verify the live D20.G.1 module exports the locked fraction."""
    from dashbox_ml.diagnostics.holdout_tail import DEFAULT_FRACTION
    assert float(DEFAULT_FRACTION) == \
        EXPECTED_THRESHOLDS["holdout_tail_fraction"]


def test_regime_thresholds_active_in_dataclass():
    """RegimeResult.verdict must hit the locked bands at the boundaries.

    Inversion in the verdict logic would surface here even if the
    constants in d20_lock.EXPECTED_THRESHOLDS were typo'd to match
    each other."""
    from dashbox_ml.diagnostics.d20_report import RegimeResult
    r_stable = RegimeResult(
        ece_drift_by_window_days={5: 0.04, 10: 0.05, 15: 0.06, 20: 0.07},
        t_star_days=EXPECTED_THRESHOLDS["regime_stable_min_days"])
    r_moderate = RegimeResult(
        ece_drift_by_window_days={5: 0.04, 10: 0.05, 15: 0.06, 20: 0.07},
        t_star_days=EXPECTED_THRESHOLDS["regime_moderate_min_days"])
    r_rapid = RegimeResult(
        ece_drift_by_window_days={5: 0.04, 10: 0.05, 15: 0.06, 20: 0.07},
        t_star_days=EXPECTED_THRESHOLDS["regime_moderate_min_days"] - 1)
    assert r_stable.verdict == "STABLE"
    assert r_moderate.verdict == "MODERATE"
    assert r_rapid.verdict == "RAPID"


def test_no_side_sharper_threshold_is_strict_gt():
    """SHARPER requires B5_lower **strictly greater than** 0.05 —
    a value AT 0.05 must be INDISTINGUISHABLE."""
    from dashbox_ml.diagnostics.d20_report import NoSideResult
    thr = EXPECTED_THRESHOLDS["no_side_sharper_min_b5"]
    at = NoSideResult(b1_boundary_count_median=0.0,
                      b2_no_depth_median_usd=0.0,
                      b3_model_auc=0.6, b4_market_auc=0.55,
                      b5_auc_gap_ci95=(thr, thr + 0.01))
    above = NoSideResult(b1_boundary_count_median=0.0,
                         b2_no_depth_median_usd=0.0,
                         b3_model_auc=0.6, b4_market_auc=0.55,
                         b5_auc_gap_ci95=(thr + 0.001, thr + 0.05))
    assert at.verdict == "INDISTINGUISHABLE"
    assert above.verdict == "SHARPER"
