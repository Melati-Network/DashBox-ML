"""D20.H.6 — Day-30 report renderer (deterministic).

`DEVELOPER_DEBT.md` D20.H.6; `D20_PROTOCOL.md` §5 (format) + §0 rule 4
(stamp). Verifies:
  * exact §5 H2 section order + headings;
  * the mandatory DIAGNOSTIC ONLY stamp + D6-date section;
  * verdict derivation per §1/§2/§3/§4 thresholds;
  * forbidden-phrases filter blocks contamination, including via
    operator-provided detail strings.
"""

from __future__ import annotations

import pytest

from dashbox_ml.diagnostics.d20_report import (
    EdgeCIResult,
    IntegrityResult,
    NoSideResult,
    RegimeResult,
    ReportContaminationError,
    STAMP,
    render_d20_report,
)


def _ok_integrity(**override):
    base = dict(
        i1_feature_policy=True, i2_group_split=True, i3_merge_asof=True,
        i4_gate_market_gap=True, i5_registry_health=True,
        i6_dead_quote_respected=True, details={},
    )
    base.update(override)
    return IntegrityResult(**base)


def _ok_edge():
    return EdgeCIResult(
        brier_skill_ci95=(-0.02, 0.05),                # straddles 0 → YELLOW
        hit_rate_above_breakeven_ci95=(0.10, 0.30),
        breakeven_line=0.05,
    )


def _ok_regime():
    return RegimeResult(
        ece_drift_by_window_days={5: 0.04, 10: 0.05, 15: 0.06, 20: 0.07},
        t_star_days=22.0,                              # STABLE
    )


def _ok_noside():
    return NoSideResult(
        b1_boundary_count_median=1.46, b2_no_depth_median_usd=841.0,
        b3_model_auc=0.60, b4_market_auc=0.58,
        b5_auc_gap_ci95=(-0.02, 0.04),                 # INDISTINGUISHABLE
    )


# --- structure: stamp + section ordering + D6 footer ---

def test_stamp_in_h1():
    body = render_d20_report(
        date="2026-06-18", integrity=_ok_integrity(), edge_ci=_ok_edge(),
        regime=_ok_regime(), no_side=_ok_noside())
    assert body.startswith("# D20 Day-30 Report — " + STAMP)


def test_section_order_matches_protocol_section_5():
    body = render_d20_report(
        date="2026-06-18", integrity=_ok_integrity(), edge_ci=_ok_edge(),
        regime=_ok_regime(), no_side=_ok_noside())
    order = [
        "## Sub-item 1 — Pipeline Integrity",
        "## Sub-item 2 — Edge as CI",
        "## Sub-item 3 — Regime half-life",
        "## Sub-item 4 — NO-side boundary",
        "## D6 status",
    ]
    positions = [body.index(h) for h in order]
    assert positions == sorted(positions), body


def test_d6_date_locked_into_footer():
    body = render_d20_report(
        date="2026-06-18", integrity=_ok_integrity(), edge_ci=_ok_edge(),
        regime=_ok_regime(), no_side=_ok_noside(),
        d6_fire_date="2026-08-03")
    assert "D6 fires ≈ 2026-08-03" in body


# --- integrity sub-item verdict + per-id PASS/FAIL ---

def test_integrity_all_pass_emits_integrity_ok():
    body = render_d20_report(
        date="2026-06-18", integrity=_ok_integrity(), edge_ci=_ok_edge(),
        regime=_ok_regime(), no_side=_ok_noside())
    assert "- Verdict: INTEGRITY_OK" in body
    for marker in ("I1 feature_policy", "I2 group_split",
                   "I3 merge_asof", "I4 GATE", "I5 model_guard", "I6 is_dead_quote"):
        assert marker in body


def test_integrity_single_fail_emits_integrity_fail():
    integrity = _ok_integrity(i3_merge_asof=False,
                              details={"i3_merge_asof": "12 orphan rows"})
    body = render_d20_report(
        date="2026-06-18", integrity=integrity, edge_ci=_ok_edge(),
        regime=_ok_regime(), no_side=_ok_noside())
    assert "- Verdict: INTEGRITY_FAIL" in body
    assert "I3 merge_asof D11↔D15↔aligned 1:1: FAIL — 12 orphan rows" in body


# --- edge-CI verdict tri-state ---

def test_edge_ci_green_requires_ci_lower_above_zero_and_hit_above_breakeven():
    edge = EdgeCIResult(
        brier_skill_ci95=(0.01, 0.05),                 # CI lower > 0
        hit_rate_above_breakeven_ci95=(0.10, 0.20),   # hit lower > breakeven
        breakeven_line=0.05,
    )
    body = render_d20_report(
        date="2026-06-18", integrity=_ok_integrity(), edge_ci=edge,
        regime=_ok_regime(), no_side=_ok_noside())
    assert "## Sub-item 2 — Edge as CI" in body
    assert "- Verdict: GREEN" in body


def test_edge_ci_red_when_upper_below_zero():
    edge = EdgeCIResult(
        brier_skill_ci95=(-0.05, -0.01),
        hit_rate_above_breakeven_ci95=(-0.10, 0.05),
        breakeven_line=0.05,
    )
    body = render_d20_report(
        date="2026-06-18", integrity=_ok_integrity(), edge_ci=edge,
        regime=_ok_regime(), no_side=_ok_noside())
    assert "- Verdict: RED" in body


def test_edge_ci_yellow_default_for_straddle():
    body = render_d20_report(
        date="2026-06-18", integrity=_ok_integrity(), edge_ci=_ok_edge(),
        regime=_ok_regime(), no_side=_ok_noside())
    assert "- Verdict: YELLOW" in body


def test_edge_ci_rejects_inverted_ci():
    with pytest.raises(ValueError):
        EdgeCIResult(
            brier_skill_ci95=(0.05, 0.01),             # lo > hi
            hit_rate_above_breakeven_ci95=(0.1, 0.2),
            breakeven_line=0.05,
        )


# --- regime verdict thresholds (20 / 10 days) ---

@pytest.mark.parametrize("t,expected", [
    (None, "STABLE"),
    (25.0, "STABLE"),
    (20.0, "STABLE"),                                  # boundary
    (15.0, "MODERATE"),
    (10.0, "MODERATE"),                                # boundary
    (5.0,  "RAPID"),
])
def test_regime_verdict_thresholds(t, expected):
    regime = RegimeResult(
        ece_drift_by_window_days={5: 0.04, 10: 0.05, 15: 0.06, 20: 0.07},
        t_star_days=t,
    )
    assert regime.verdict == expected
    # D13 implication is non-empty for every verdict
    assert regime.d13_implications


# --- NO-side verdict thresholds (B5 CI gap) ---

@pytest.mark.parametrize("b5,expected", [
    ((0.06, 0.10),  "SHARPER"),                        # lower > 0.05
    ((-0.05, -0.01), "DULLER"),                        # upper < 0
    ((-0.02, 0.04), "INDISTINGUISHABLE"),              # straddle
    ((0.00, 0.05),  "INDISTINGUISHABLE"),              # lower at zero
    ((0.05, 0.10),  "INDISTINGUISHABLE"),              # lower AT 0.05 (not >)
])
def test_no_side_verdict_thresholds(b5, expected):
    ns = NoSideResult(
        b1_boundary_count_median=1.5, b2_no_depth_median_usd=800.0,
        b3_model_auc=0.6, b4_market_auc=0.55, b5_auc_gap_ci95=b5,
    )
    assert ns.verdict == expected


def test_no_side_rejects_inverted_ci():
    with pytest.raises(ValueError):
        NoSideResult(
            b1_boundary_count_median=1.5, b2_no_depth_median_usd=800.0,
            b3_model_auc=0.6, b4_market_auc=0.55,
            b5_auc_gap_ci95=(0.10, 0.05),
        )


# --- forbidden-phrases filter ---

def test_forbidden_phrase_blocked_via_operator_detail():
    """An operator-provided detail string with a banned phrase must
    block the entire render, NOT slip through."""
    integrity = _ok_integrity(
        i1_feature_policy=False,
        details={"i1_feature_policy": "results look promising though"},
    )
    with pytest.raises(ReportContaminationError) as exc:
        render_d20_report(
            date="2026-06-18", integrity=integrity, edge_ci=_ok_edge(),
            regime=_ok_regime(), no_side=_ok_noside())
    assert "promising" in str(exc.value)
    assert "D20.H.6" in str(exc.value)


def test_forbidden_phrase_case_insensitive():
    integrity = _ok_integrity(details={"i1_feature_policy": "Executive Summary"})
    with pytest.raises(ReportContaminationError):
        render_d20_report(
            date="2026-06-18", integrity=integrity, edge_ci=_ok_edge(),
            regime=_ok_regime(), no_side=_ok_noside())


def test_clean_details_pass_through():
    integrity = _ok_integrity(
        details={"i2_group_split": "0 overlap across 5 folds + holdout"})
    body = render_d20_report(
        date="2026-06-18", integrity=integrity, edge_ci=_ok_edge(),
        regime=_ok_regime(), no_side=_ok_noside())
    assert "0 overlap across 5 folds + holdout" in body


# --- formatting basics ---

def test_ci_formatting_signs_and_4dp():
    edge = EdgeCIResult(
        brier_skill_ci95=(-0.01234, 0.05678),
        hit_rate_above_breakeven_ci95=(0.0, 0.1),
        breakeven_line=0.0432,
    )
    body = render_d20_report(
        date="2026-06-18", integrity=_ok_integrity(), edge_ci=edge,
        regime=_ok_regime(), no_side=_ok_noside())
    assert "[-0.0123, +0.0568]" in body
    assert "E6 Breakeven line: 0.0432" in body


def test_regime_ece_rendering_includes_all_windows():
    regime = RegimeResult(
        ece_drift_by_window_days={5: 0.04, 10: 0.05, 15: 0.06, 20: 0.07},
        t_star_days=18.0,
    )
    body = render_d20_report(
        date="2026-06-18", integrity=_ok_integrity(), edge_ci=_ok_edge(),
        regime=regime, no_side=_ok_noside())
    assert "5d=0.0400 | 10d=0.0500 | 15d=0.0600 | 20d=0.0700" in body


def test_t_star_none_renders_dash_not_zero():
    regime = RegimeResult(
        ece_drift_by_window_days={5: 0.04, 10: 0.05, 15: 0.06, 20: 0.07},
        t_star_days=None,
    )
    body = render_d20_report(
        date="2026-06-18", integrity=_ok_integrity(), edge_ci=_ok_edge(),
        regime=regime, no_side=_ok_noside())
    assert "R3 t*: —" in body
    # None → STABLE per the contract
    assert "STABLE" in body


def test_d10_stamp_present_in_body():
    """Independent of the H1, the body must reference the D10 rule."""
    body = render_d20_report(
        date="2026-06-18", integrity=_ok_integrity(), edge_ci=_ok_edge(),
        regime=_ok_regime(), no_side=_ok_noside())
    assert STAMP in body
    assert "diagnostic, not performance" in body
