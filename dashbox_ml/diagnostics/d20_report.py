"""D20.H.6 — Day-30 report renderer (strict §5 format).

`DEVELOPER_DEBT.md` D20.H.6; `D20_PROTOCOL.md` §5 + §0 rule 4.

Turns the four sub-item verdicts (I1–I6 / E1–E6 / R1–R3 / B1–B5) into
the exact `reports/D20_day30_<YYYY-MM-DD>.md` format mandated by the
locked protocol. Includes:

  * the mandatory **`DIAGNOSTIC ONLY — NOT PERFORMANCE (D10)`** stamp;
  * a **forbidden-phrases** filter (`promising`, `executive summary`,
    `extrapolate`/`ekstrapolasi`, …) — render raises
    :class:`ReportContaminationError` if any sneak in via free-form
    detail strings;
  * dataclass-driven verdict derivation so an implementation cannot
    accidentally output a verdict that contradicts its evidence.

The renderer is **pure** — no I/O. The Phase 1.5 runner
(`scripts/run_d20_day30.py`, D20.H.5) is responsible for writing the
file. This split lets H.6 be authored and tested before H.1–H.4 exist.

Synthetic-testable; never emits a number from real data outside the
DIAGNOSTIC ONLY label.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

STAMP = "DIAGNOSTIC ONLY — NOT PERFORMANCE (D10)"

#: Phrases the protocol forbids (`D20_PROTOCOL.md` §5 final note +
#: standing rule D10). Matched case-insensitively as substrings of the
#: rendered text. Add narrowly — false positives are worse than a
#: missed phrase because they will block real reports.
FORBIDDEN_PHRASES = (
    "promising",
    "executive summary",
    "ringkasan eksekutif",
    "extrapolate",
    "extrapolation",
    "ekstrapolasi",
    "looks great",
    "performance verified",
    "we are profitable",
)


class ReportContaminationError(RuntimeError):
    """A rendered report contains a phrase forbidden by `D20_PROTOCOL`
    §5 (final note) or the D10 standing rule. Block the write rather
    than persist a contaminated artefact."""


# --- result dataclasses (verdict derivation lives next to evidence) ---


@dataclass(frozen=True)
class IntegrityResult:
    """Sub-item 1 (I1–I6). Each field is a Boolean assertion outcome."""

    i1_feature_policy: bool
    i2_group_split: bool
    i3_merge_asof: bool
    i4_gate_market_gap: bool
    i5_registry_health: bool
    i6_dead_quote_respected: bool
    details: Dict[str, str] = field(default_factory=dict)

    def _all_pass(self) -> bool:
        return all((
            self.i1_feature_policy, self.i2_group_split, self.i3_merge_asof,
            self.i4_gate_market_gap, self.i5_registry_health,
            self.i6_dead_quote_respected,
        ))

    @property
    def verdict(self) -> str:
        return "INTEGRITY_OK" if self._all_pass() else "INTEGRITY_FAIL"


@dataclass(frozen=True)
class EdgeCIResult:
    """Sub-item 2 (E1–E6). Hit-rate and Brier-skill are reported with
    their 95 % CI; verdict per `D20_PROTOCOL.md` §2 thresholds."""

    brier_skill_ci95: Tuple[float, float]            # E3
    hit_rate_above_breakeven_ci95: Tuple[float, float]  # E5
    breakeven_line: float                            # E6

    def __post_init__(self):
        for name in ("brier_skill_ci95", "hit_rate_above_breakeven_ci95"):
            lo, hi = getattr(self, name)
            if lo > hi:
                raise ValueError(
                    f"{name}: CI lower {lo!r} > upper {hi!r}")

    @property
    def verdict(self) -> str:
        bs_lo, bs_hi = self.brier_skill_ci95
        hr_lo, _ = self.hit_rate_above_breakeven_ci95
        if bs_hi < 0:
            return "RED"
        if bs_lo > 0 and hr_lo > self.breakeven_line:
            return "GREEN"
        return "YELLOW"


@dataclass(frozen=True)
class RegimeResult:
    """Sub-item 3 (R1–R3). t* = half-life in days; absent → None."""

    ece_drift_by_window_days: Dict[int, float]       # R1: 5, 10, 15, 20
    t_star_days: Optional[float]                     # R3

    @property
    def verdict(self) -> str:
        t = self.t_star_days
        if t is None:
            # No half-life detected within the probed window — read as
            # "no doubling observed", i.e. stable in this probe.
            return "STABLE"
        if t >= 20.0:
            return "STABLE"
        if 10.0 <= t < 20.0:
            return "MODERATE"
        return "RAPID"

    @property
    def d13_implications(self) -> str:
        v = self.verdict
        if v == "STABLE":
            return "D13 train satu model statis (default arsitektur saat ini)"
        if v == "MODERATE":
            return ("D13 wajib pilih rolling retrain dengan period ≤ t*/2")
        return ("D13 + D6 strategi full rethink: bayar power dengan "
                "stationarity, mungkin segment per regime")


@dataclass(frozen=True)
class NoSideResult:
    """Sub-item 4 (B1–B5). Verdict on B5 (AUC gap, model − market)."""

    b1_boundary_count_median: float
    b2_no_depth_median_usd: float
    b3_model_auc: float
    b4_market_auc: float
    b5_auc_gap_ci95: Tuple[float, float]

    def __post_init__(self):
        lo, hi = self.b5_auc_gap_ci95
        if lo > hi:
            raise ValueError(
                f"b5_auc_gap_ci95: CI lower {lo!r} > upper {hi!r}")

    @property
    def verdict(self) -> str:
        lo, hi = self.b5_auc_gap_ci95
        if lo > 0.05:
            return "SHARPER"
        if hi < 0.0:
            return "DULLER"
        return "INDISTINGUISHABLE"


# --- renderer --------------------------------------------------------


def _check_forbidden(text: str) -> None:
    """Raise :class:`ReportContaminationError` if any forbidden phrase
    appears in the rendered text (case-insensitive substring match).

    Run AFTER the full template is assembled so the stamp, fixed
    headings and operator-provided detail strings are all checked
    together. Operator detail strings are the most common contamination
    vector; deny them too.
    """
    lower = text.lower()
    hits = [p for p in FORBIDDEN_PHRASES if p in lower]
    if hits:
        raise ReportContaminationError(
            f"D20.H.6: report contains forbidden phrase(s) {hits!r} "
            f"(D20_PROTOCOL.md §5 + D10). Remove/reword and re-render.")


def _fmt_ci(ci: Tuple[float, float]) -> str:
    lo, hi = ci
    return f"[{lo:+.4f}, {hi:+.4f}]"


def _fmt_int_details(integrity: IntegrityResult) -> str:
    """Per-ID lines for sub-item 1 (PASS|FAIL with optional details)."""
    lines = []
    for key, label in (
        ("i1_feature_policy", "I1 feature_policy.assert_no_banned"),
        ("i2_group_split", "I2 group_split OVERLAP=0"),
        ("i3_merge_asof", "I3 merge_asof D11↔D15↔aligned 1:1"),
        ("i4_gate_market_gap", "I4 GATE D17/D19 on market-gap"),
        ("i5_registry_health", "I5 model_guard.check_registry_health"),
        ("i6_dead_quote_respected", "I6 is_dead_quote respected"),
    ):
        passed = getattr(integrity, key)
        status = "PASS" if passed else "FAIL"
        suffix = integrity.details.get(key, "")
        suffix_str = f" — {suffix}" if suffix else ""
        lines.append(f"- {label}: {status}{suffix_str}")
    return "\n".join(lines)


def _fmt_ece_drift(ece: Dict[int, float]) -> str:
    if not ece:
        return "(no windows)"
    parts = [f"{w}d={v:.4f}" for w, v in sorted(ece.items())]
    return " | ".join(parts)


def render_d20_report(
    *,
    date: str,
    integrity: IntegrityResult,
    edge_ci: EdgeCIResult,
    regime: RegimeResult,
    no_side: NoSideResult,
    d6_fire_date: str = "2026-08-03",
) -> str:
    """Render the strict `D20_PROTOCOL.md` §5 day-30 report.

    Parameters
    ----------
    date
        YYYY-MM-DD of the report; embedded in the H1 stamp + filename
        suggestion.
    integrity, edge_ci, regime, no_side
        The four sub-item outcomes (built by D20.H.1/.2/.3/.4 runners).
    d6_fire_date
        The locked D6 calendar date carried into the "## D6 status"
        section unchanged.

    Returns
    -------
    str
        Markdown body suitable for `reports/D20_day30_<date>.md`. The
        caller writes the file; the renderer never touches disk.

    Raises
    ------
    ReportContaminationError
        If any forbidden phrase (§5 final note) appears in the
        assembled text — including in operator-provided
        `integrity.details` strings.
    """
    body = f"""# D20 Day-30 Report — {STAMP}

Date: {date}
Status: this report is **diagnostic, not performance**; no number below
may be quoted as a P&L claim. The D6 gate (≥ ~80 market-coverage days)
remains the only bar for any value claim.

## Sub-item 1 — Pipeline Integrity
{_fmt_int_details(integrity)}
- Verdict: {integrity.verdict}

## Sub-item 2 — Edge as CI
- E3 Brier skill score CI95: {_fmt_ci(edge_ci.brier_skill_ci95)}
- E5 Hit-rate above breakeven CI95: {_fmt_ci(edge_ci.hit_rate_above_breakeven_ci95)}
- E6 Breakeven line: {edge_ci.breakeven_line:.4f}
- Verdict: {edge_ci.verdict}

## Sub-item 3 — Regime half-life
- R1 ECE_drift(5d|10d|15d|20d): {_fmt_ece_drift(regime.ece_drift_by_window_days)}
- R3 t*: {('—' if regime.t_star_days is None else f'{regime.t_star_days:.1f} days')}
- Verdict: {regime.verdict} → {regime.d13_implications}

## Sub-item 4 — NO-side boundary
- B1 Boundary/market: {no_side.b1_boundary_count_median:.2f}
- B2 Depth median: ${no_side.b2_no_depth_median_usd:.0f}
- B3 model AUC: {no_side.b3_model_auc:.4f}
- B4 market AUC: {no_side.b4_market_auc:.4f}
- B5 AUC gap CI95: {_fmt_ci(no_side.b5_auc_gap_ci95)}
- Verdict: {no_side.verdict}

## D6 status
unchanged — D6 fires ≈ {d6_fire_date} regardless of any verdict above.
"""
    _check_forbidden(body)
    return body
