"""D20.G.3 — Pre-registration drift detector.

`DEVELOPER_DEBT.md` D20.G.3; `D20_PROTOCOL.md` §0 rules 1–2 + §7.

The protocol was **locked 2026-05-21**. Any change to §0–§5 after
**2026-06-15** must be logged in §7 Amendments — that is operator
discipline. This module turns that discipline into a CI check: if the
protocol file's content drifts, or if a metric ID / threshold
disappears from the protocol or no longer matches the code, the
detector returns drift findings and the CI test (D20.G.3) fails with
``"protocol drift — log §7 amendment"``.

How operators use this when a legitimate amendment lands:
  1. Append the amendment entry to ``D20_PROTOCOL.md`` §7.
  2. Recompute the SHA256 of ``docs/D20_PROTOCOL.md`` and bump
     ``PROTOCOL_SHA256`` below.
  3. If the amendment changed a metric ID set or a verdict
     threshold, also update the matching constant here.

Until that two-line ceremony is done, every CI run fails — exactly
the friction §0 rules 1–2 were designed to introduce.

Cross-refs: `D20_PROTOCOL.md` §0/§5/§7, D20.G family.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, FrozenSet, List, Tuple

# --- LOCK CONSTANTS (bump only via amendment ceremony, see docstring) -

PROTOCOL_LOCK_DATE = "2026-05-21"
PROTOCOL_AMENDMENT_FREEZE_DATE = "2026-06-15"
PROTOCOL_PATH_REL = Path("docs") / "D20_PROTOCOL.md"

#: SHA-256 of ``docs/D20_PROTOCOL.md`` as committed on the lock date.
#: Mismatch ⇒ protocol content has changed; operator must either revert
#: or amend §7 and bump this value with the new hash.
PROTOCOL_SHA256 = (
    "786be140779a5c353e8e23e81f0a458394c5ba228246c48e0ee943731c3637cb"
)

#: Every metric ID that must appear verbatim in the protocol text.
#: Drift here means a metric was renamed / dropped between protocol
#: and code — fix one of them.
EXPECTED_METRIC_IDS: FrozenSet[str] = frozenset({
    "I1", "I2", "I3", "I4", "I5", "I6",
    "E1", "E2", "E3", "E4", "E5", "E6",
    "R1", "R2", "R3",
    "B1", "B2", "B3", "B4", "B5",
})

#: Verdict thresholds the code uses. Each tuple is
#: ``(name, expected_value, source-module reason)``. Drift = the code
#: now uses a different bar than the protocol authorised.
EXPECTED_THRESHOLDS: Dict[str, float] = {
    "regime_stable_min_days": 20.0,     # RegimeResult.verdict STABLE
    "regime_moderate_min_days": 10.0,   # RegimeResult.verdict MODERATE
    "no_side_sharper_min_b5": 0.05,     # NoSideResult.verdict SHARPER
    "holdout_tail_fraction": 0.25,      # holdout_tail.DEFAULT_FRACTION
    "ece_n_bins": 10.0,                 # protocol §2/§3 + impl default
    "edge_ci_bootstrap_b": 1000.0,      # protocol §2 B=1000
    "regime_doubling_factor": 2.0,      # protocol §3 R3 definition
}


# --- helpers ---------------------------------------------------------


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def compute_protocol_sha256(path: Path) -> str:
    """SHA-256 of the protocol file (byte-exact, no normalisation)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _protocol_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _find_ids(text: str) -> FrozenSet[str]:
    """Pull every metric ID from a `| **<ID>** | ... |` table cell.

    Captures any ``L<n>`` where ``L`` is a single uppercase letter and
    ``n`` is one or more digits — by construction the only such bold
    tokens in the protocol are the I/E/R/B metric IDs.
    """
    return frozenset(re.findall(r"\|\s*\*\*([A-Z]\d+)\*\*\s*\|", text))


def _verify_code_side_thresholds() -> List[str]:
    """Cross-check that code constants used by harness/renderer match
    :data:`EXPECTED_THRESHOLDS`. A mismatch means the code drifted from
    the protocol intent independent of the protocol file."""
    findings: List[str] = []

    # holdout-tail fraction (D20.G.1)
    try:
        from dashbox_ml.diagnostics.holdout_tail import DEFAULT_FRACTION
    except Exception as exc:  # noqa: BLE001
        findings.append(f"holdout_tail import failed: {exc}")
    else:
        expected = EXPECTED_THRESHOLDS["holdout_tail_fraction"]
        if float(DEFAULT_FRACTION) != expected:
            findings.append(
                f"holdout_tail.DEFAULT_FRACTION drift: code={DEFAULT_FRACTION} "
                f"vs locked={expected}")

    # Regime thresholds are encoded inside RegimeResult.verdict
    # (compute_regime_halflife exposes doubling_factor default = 2.0).
    try:
        from dashbox_ml.diagnostics.d20_regime import compute_regime_halflife
        import inspect
        sig = inspect.signature(compute_regime_halflife)
        df_default = sig.parameters["doubling_factor"].default
    except Exception as exc:  # noqa: BLE001
        findings.append(f"d20_regime import / introspection failed: {exc}")
    else:
        expected = EXPECTED_THRESHOLDS["regime_doubling_factor"]
        if float(df_default) != expected:
            findings.append(
                f"d20_regime.compute_regime_halflife doubling_factor "
                f"drift: code={df_default} vs locked={expected}")

    # RegimeResult verdict bands (probe via class behaviour, not parse)
    try:
        from dashbox_ml.diagnostics.d20_report import RegimeResult
        stable_at_threshold = RegimeResult(
            ece_drift_by_window_days={5: 0.04, 10: 0.05,
                                       15: 0.06, 20: 0.07},
            t_star_days=EXPECTED_THRESHOLDS["regime_stable_min_days"]
        ).verdict
        moderate_at_threshold = RegimeResult(
            ece_drift_by_window_days={5: 0.04, 10: 0.05,
                                       15: 0.06, 20: 0.07},
            t_star_days=EXPECTED_THRESHOLDS["regime_moderate_min_days"]
        ).verdict
    except Exception as exc:  # noqa: BLE001
        findings.append(f"RegimeResult probing failed: {exc}")
    else:
        if stable_at_threshold != "STABLE":
            findings.append(
                f"RegimeResult verdict at t* = "
                f"{EXPECTED_THRESHOLDS['regime_stable_min_days']} "
                f"expected STABLE, got {stable_at_threshold}")
        if moderate_at_threshold != "MODERATE":
            findings.append(
                f"RegimeResult verdict at t* = "
                f"{EXPECTED_THRESHOLDS['regime_moderate_min_days']} "
                f"expected MODERATE, got {moderate_at_threshold}")

    # NoSideResult SHARPER threshold = 0.05 (just-above-threshold probe)
    try:
        from dashbox_ml.diagnostics.d20_report import NoSideResult
        thr = EXPECTED_THRESHOLDS["no_side_sharper_min_b5"]
        above = NoSideResult(
            b1_boundary_count_median=1.5, b2_no_depth_median_usd=800.0,
            b3_model_auc=0.6, b4_market_auc=0.55,
            b5_auc_gap_ci95=(thr + 0.001, thr + 0.05),
        ).verdict
        below = NoSideResult(
            b1_boundary_count_median=1.5, b2_no_depth_median_usd=800.0,
            b3_model_auc=0.6, b4_market_auc=0.55,
            b5_auc_gap_ci95=(thr, thr + 0.05),         # AT threshold
        ).verdict
    except Exception as exc:  # noqa: BLE001
        findings.append(f"NoSideResult probing failed: {exc}")
    else:
        if above != "SHARPER":
            findings.append(
                f"NoSideResult verdict at B5_lower={thr + 0.001} expected "
                f"SHARPER, got {above}")
        if below == "SHARPER":
            findings.append(
                f"NoSideResult verdict at B5_lower={thr} (AT threshold, "
                f"not above) expected NOT SHARPER, got {below}")

    return findings


# --- main entry point -----------------------------------------------


def verify_protocol_lock(
    protocol_path: Path = None,
    *,
    expected_sha256: str = None,
    skip_hash: bool = False,
) -> List[str]:
    """Return drift findings; empty list = locked & matching.

    Parameters
    ----------
    protocol_path
        Override the default ``docs/D20_PROTOCOL.md`` location.
    expected_sha256
        Override the locked hash (for self-tests).
    skip_hash
        Skip the byte-exact hash check (only verify IDs + code-side
        thresholds). Use sparingly — e.g. after a known whitespace
        normalisation pass.

    Returns
    -------
    list[str]
        Each string is a drift finding. CI / the G.3 test asserts
        this list is empty.
    """
    if protocol_path is None:
        protocol_path = _repo_root() / PROTOCOL_PATH_REL
    if expected_sha256 is None:
        expected_sha256 = PROTOCOL_SHA256

    findings: List[str] = []
    if not protocol_path.exists():
        findings.append(f"protocol file missing: {protocol_path}")
        return findings

    # 1. byte-exact hash (the strict layer)
    if not skip_hash:
        actual = compute_protocol_sha256(protocol_path)
        if actual != expected_sha256:
            findings.append(
                f"protocol drift — log §7 amendment: SHA256 mismatch. "
                f"Expected (locked {PROTOCOL_LOCK_DATE}) "
                f"{expected_sha256}, got {actual}. After appending an "
                f"amendment entry to §7, bump d20_lock.PROTOCOL_SHA256 "
                f"to the new hash.")

    # 2. metric IDs present in the protocol text
    text = _protocol_text(protocol_path)
    found_ids = _find_ids(text)
    missing = EXPECTED_METRIC_IDS - found_ids
    if missing:
        findings.append(
            f"protocol drift — log §7 amendment: metric ID(s) missing "
            f"from protocol: {sorted(missing)!r}")
    extra = found_ids - EXPECTED_METRIC_IDS
    if extra:
        findings.append(
            f"protocol drift — log §7 amendment: protocol has new "
            f"metric ID(s) {sorted(extra)!r} that the lock does not "
            f"recognise. Add them to EXPECTED_METRIC_IDS and ensure "
            f"corresponding code/test coverage exists.")

    # 3. code-side threshold drift (independent of the file)
    findings.extend(_verify_code_side_thresholds())

    return findings
