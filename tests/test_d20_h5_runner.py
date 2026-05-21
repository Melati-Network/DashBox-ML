"""D20.H.5 — Day-30 runner (deterministic).

`DEVELOPER_DEBT.md` D20.H.5; `D20_PROTOCOL.md` §5. Verifies:
  * synthetic dry-run end-to-end (H.1 + H.2 + placeholders → H.6
    → `reports/D20_day30_<date>.md`);
  * placeholders honestly indicate H.3/H.4 are pending;
  * filename + on-disk content match;
  * the CLI script writes the same body the runner returns;
  * forbidden-phrases filter is reachable via runner.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from dashbox_ml.diagnostics.d20_report import (
    NoSideResult,
    RegimeResult,
    ReportContaminationError,
)
from dashbox_ml.diagnostics.d20_runner import (
    Day30Output,
    build_synthetic_dry_run_inputs,
    run_day30,
)

REPO = Path(__file__).resolve().parent.parent


# --- synthetic dry-run end-to-end -----------------------------------

def test_dry_run_inputs_buildable():
    inp = build_synthetic_dry_run_inputs(seed=7)
    assert "predictions" in inp
    assert "feature_lists" in inp
    assert isinstance(inp["predictions"], pd.DataFrame)
    assert len(inp["predictions"]) > 0


def test_runner_end_to_end_writes_file(tmp_path):
    inp = build_synthetic_dry_run_inputs(seed=7)
    out = run_day30(date="2026-06-18", output_dir=tmp_path, **inp)
    assert isinstance(out, Day30Output)
    assert out.written_to == tmp_path / "D20_day30_2026-06-18.md"
    assert out.written_to.exists()
    on_disk = out.written_to.read_text(encoding="utf-8")
    assert on_disk == out.body                # written == returned
    assert "## Sub-item 1 — Pipeline Integrity" in on_disk
    assert "## Sub-item 2 — Edge as CI" in on_disk
    assert "## Sub-item 3 — Regime half-life" in on_disk
    assert "## Sub-item 4 — NO-side boundary" in on_disk
    assert "## D6 status" in on_disk


def test_runner_integrity_ok_on_clean_synthetic(tmp_path):
    inp = build_synthetic_dry_run_inputs(seed=7)
    out = run_day30(date="2026-06-18", output_dir=tmp_path, **inp)
    assert out.integrity.verdict == "INTEGRITY_OK", out.integrity.details


def test_runner_no_output_dir_means_no_write():
    inp = build_synthetic_dry_run_inputs(seed=7)
    out = run_day30(date="2026-06-18", **inp)
    assert out.written_to is None
    assert "## Sub-item 1" in out.body


# --- H.3 / H.4 placeholders ----------------------------------------

def test_runner_uses_placeholder_when_neither_regime_input_supplied():
    """No `regime` and no `regime_data` → STABLE placeholder fires."""
    inp = build_synthetic_dry_run_inputs(seed=7)
    inp.pop("regime_data", None)
    inp.pop("regime_kwargs", None)
    out = run_day30(date="2026-06-18", **inp)
    assert out.regime.verdict == "STABLE"
    assert out.regime.t_star_days is None
    assert out.regime_extras is None      # placeholder path → no extras


def test_runner_runs_real_h3_probe_when_regime_data_supplied():
    """`regime_data` in fixture → runner computes via H.3."""
    inp = build_synthetic_dry_run_inputs(seed=7)
    out = run_day30(date="2026-06-18", **inp)
    # H.3 ran → regime_extras populated
    assert out.regime_extras is not None
    assert "feature_corr_by_window_days" in out.regime_extras
    assert "baseline_window" in out.regime_extras
    # Verdict still surfaces correctly through the dataclass
    assert out.regime.verdict in ("STABLE", "MODERATE", "RAPID")
    # ECE map has every requested window
    assert set(out.regime.ece_drift_by_window_days) == {5, 10, 15, 20}


def test_runner_uses_placeholder_when_neither_no_side_input_supplied():
    """No `no_side` and no `no_side_data` → INDISTINGUISHABLE placeholder."""
    inp = build_synthetic_dry_run_inputs(seed=7)
    inp.pop("no_side_data", None)
    inp.pop("no_side_kwargs", None)
    out = run_day30(date="2026-06-18", **inp)
    assert out.no_side.verdict == "INDISTINGUISHABLE"
    assert out.no_side.b5_auc_gap_ci95 == (0.0, 0.0)
    assert out.no_side_extras is None


def test_runner_runs_real_h4_probe_when_no_side_data_supplied():
    """`no_side_data` in fixture → runner computes via H.4."""
    inp = build_synthetic_dry_run_inputs(seed=7)
    out = run_day30(date="2026-06-18", **inp)
    assert out.no_side_extras is not None
    assert "n_markets" in out.no_side_extras
    assert "b3_point" in out.no_side_extras
    # Synthetic fixture designed for SHARPER verdict
    assert out.no_side.verdict in ("SHARPER", "INDISTINGUISHABLE")


def test_runner_uses_supplied_h3_h4_results():
    inp = build_synthetic_dry_run_inputs(seed=7)
    custom_regime = RegimeResult(
        ece_drift_by_window_days={5: 0.04, 10: 0.05, 15: 0.06, 20: 0.07},
        t_star_days=15.0,                                    # MODERATE
    )
    custom_no_side = NoSideResult(
        b1_boundary_count_median=1.46, b2_no_depth_median_usd=841.0,
        b3_model_auc=0.65, b4_market_auc=0.58,
        b5_auc_gap_ci95=(0.06, 0.10),                        # SHARPER
    )
    out = run_day30(
        date="2026-06-18",
        regime=custom_regime, no_side=custom_no_side,
        **inp)
    assert out.regime.verdict == "MODERATE"
    assert out.no_side.verdict == "SHARPER"


# --- H.2 missing path ----------------------------------------------

def test_runner_handles_missing_predictions_with_placeholder():
    inp = build_synthetic_dry_run_inputs(seed=7)
    inp.pop("predictions")
    out = run_day30(date="2026-06-18", **inp)
    # YELLOW verdict (straddle 0) is the placeholder
    assert out.edge_ci.verdict == "YELLOW"
    assert out.edge_ci_extras.get("note", "").startswith("predictions")


def test_runner_empty_predictions_treated_same_as_missing():
    inp = build_synthetic_dry_run_inputs(seed=7)
    inp["predictions"] = pd.DataFrame()
    out = run_day30(date="2026-06-18", **inp)
    assert out.edge_ci.verdict == "YELLOW"


# --- H.1 input forwarding -------------------------------------------

def test_runner_integrity_fails_loud_when_input_missing(tmp_path):
    """Strip ONE H.1 input → INTEGRITY_FAIL; report still renders
    (just with the failure visible)."""
    inp = build_synthetic_dry_run_inputs(seed=7)
    inp.pop("feature_lists")
    out = run_day30(date="2026-06-18", output_dir=tmp_path, **inp)
    assert out.integrity.verdict == "INTEGRITY_FAIL"
    assert "I1 feature_policy" in out.body
    assert "FAIL" in out.body


# --- forbidden-phrases filter still active --------------------------

def test_runner_reraises_contamination_error_from_renderer(tmp_path):
    """An operator passing a poisoned regime detail must NOT slip
    through the runner."""
    inp = build_synthetic_dry_run_inputs(seed=7)
    # Build a custom integrity that contaminates the detail string.
    from dashbox_ml.diagnostics.d20_integrity import run_integrity_checks
    bad_integrity = run_integrity_checks(
        feature_lists={"m1_temp_regression": ["winning_bin"]},  # I1 fail
        # other inputs left None → fail with "input not provided"
    )
    # Inject a "promising" word into one of the detail strings.
    object.__setattr__(
        bad_integrity, "details",
        dict(bad_integrity.details,
             i1_feature_policy="looks promising though"))
    # Patch the orchestrator's H.1 by intercepting via a thin wrapper:
    import dashbox_ml.diagnostics.d20_runner as runner_mod
    original = runner_mod.run_integrity_checks

    def _stub(**_kwargs):
        return bad_integrity

    runner_mod.run_integrity_checks = _stub
    try:
        with pytest.raises(ReportContaminationError):
            run_day30(date="2026-06-18", **inp)
    finally:
        runner_mod.run_integrity_checks = original


# --- CLI script -----------------------------------------------------

def test_cli_dry_run_writes_report(tmp_path):
    """`python scripts/run_d20_day30.py --dry-run` produces a valid
    §5 markdown body at the expected path."""
    out_dir = tmp_path / "reports"
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "run_d20_day30.py"),
         "--dry-run", "--date", "2026-06-18",
         "--output", str(out_dir)],
        capture_output=True, text=True, timeout=60,
        env={"PYTHONPATH": str(REPO), **__import__("os").environ},
    )
    assert proc.returncode == 0, (proc.returncode, proc.stdout, proc.stderr)
    report = out_dir / "D20_day30_2026-06-18.md"
    assert report.exists(), proc.stdout
    body = report.read_text(encoding="utf-8")
    assert "DIAGNOSTIC ONLY — NOT PERFORMANCE (D10)" in body
    assert "## D6 status" in body
    assert "D6 fires ≈ 2026-08-03" in body
    # CLI summary line
    assert "integrity verdict:" in proc.stdout
    assert "PLUMBING ONLY" in proc.stdout


def test_cli_refuses_real_mode_until_adapter_lands(tmp_path):
    """Without --dry-run, the CLI must refuse loud — not silently
    produce a report from missing real data."""
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "run_d20_day30.py"),
         "--no-dry-run"],
        capture_output=True, text=True, timeout=30,
        env={"PYTHONPATH": str(REPO), **__import__("os").environ},
    )
    # argparse may not have a --no-dry-run; we test the explicit
    # programmatic flag instead by passing argv directly via Python.
    # The CLI default is --dry-run=True; so to simulate real-mode we
    # invoke main() with dry_run=False via a small inline runner:
    helper = (
        f"import sys; sys.path.insert(0, r'{REPO}');\n"
        "from scripts.run_d20_day30 import main\n"
        "import sys as _s\n"
        "class A: pass\n"
        "# Simulate `--dry-run` flipped off by patching argparse default.\n"
        "import argparse, scripts.run_d20_day30 as m\n"
        "orig = argparse.ArgumentParser.parse_args\n"
        "def fake(self, *a, **k):\n"
        "    ns = orig(self, *a, **k)\n"
        "    ns.dry_run = False\n"
        "    return ns\n"
        "argparse.ArgumentParser.parse_args = fake\n"
        "raise SystemExit(m.main())\n"
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", helper],
        capture_output=True, text=True, timeout=30,
        env={"PYTHONPATH": str(REPO), **__import__("os").environ},
    )
    assert proc2.returncode == 2
    assert "not yet wired" in proc2.stderr


# --- d6 date carried through ----------------------------------------

def test_runner_d6_fire_date_locked_into_body():
    inp = build_synthetic_dry_run_inputs(seed=7)
    out = run_day30(date="2026-06-18",
                    d6_fire_date="2026-08-03", **inp)
    assert "D6 fires ≈ 2026-08-03" in out.body
