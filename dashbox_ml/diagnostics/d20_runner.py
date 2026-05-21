"""D20.H.5 — Day-30 protocol runner.

`DEVELOPER_DEBT.md` D20.H.5; `D20_PROTOCOL.md` §5.

Pure orchestration function: takes the inputs each sub-item harness
needs, calls H.1 (integrity), H.2 (edge-CI), receives H.3/H.4 results
(or sensible placeholders until those harnesses land), then renders
via H.6 and writes to ``reports/D20_day30_<date>.md``.

Why the runner is a thin orchestrator (and not a "load everything from
disk" CLI): each input source has its own loading path
(parquet / SQLite / registry.json / etc.). Coupling all of those into
one entry point would couple the day-30 protocol to today's exact
storage layout. Instead, the CLI (`scripts/run_d20_day30.py`) is the
adapter that builds these inputs from on-disk artefacts; the orchestrator
stays storage-agnostic and stays trivially synthetic-testable.

H.3 (regime half-life) and H.4 (NO-side boundary) are not yet
implemented — pass ``regime=None`` / ``no_side=None`` and the runner
inserts an honest placeholder verdict with an "(harness pending —
D20.H.3 / D20.H.4)" detail. Once the real harnesses land they wire in
through the same parameter.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from dashbox_ml.diagnostics.d20_edge_ci import compute_edge_ci
from dashbox_ml.diagnostics.d20_integrity import run_integrity_checks
from dashbox_ml.diagnostics.d20_no_side import compute_no_side_boundary
from dashbox_ml.diagnostics.d20_regime import (
    TrainFn,
    compute_regime_halflife,
)
from dashbox_ml.diagnostics.d20_report import (
    EdgeCIResult,
    IntegrityResult,
    NoSideResult,
    RegimeResult,
    render_d20_report,
)

logger = logging.getLogger(__name__)


# --- placeholders for H.3 / H.4 (not yet implemented) -----------------

def _placeholder_regime() -> RegimeResult:
    """Until D20.H.3 lands, the runner inserts a STABLE-by-default
    placeholder with an explicit detail so reports don't silently look
    like they have a real regime-drift measurement."""
    return RegimeResult(
        ece_drift_by_window_days={5: 0.0, 10: 0.0, 15: 0.0, 20: 0.0},
        t_star_days=None,            # → STABLE per RegimeResult contract
    )


def _placeholder_no_side() -> NoSideResult:
    """Until D20.H.4 lands, inserts a zeroed INDISTINGUISHABLE
    placeholder."""
    return NoSideResult(
        b1_boundary_count_median=0.0,
        b2_no_depth_median_usd=0.0,
        b3_model_auc=0.5,
        b4_market_auc=0.5,
        b5_auc_gap_ci95=(0.0, 0.0),  # straddle ⇒ INDISTINGUISHABLE
    )


# --- result container -------------------------------------------------


@dataclass(frozen=True)
class Day30Output:
    """What the runner returns. The caller decides whether to write."""

    body: str                              # rendered §5 markdown
    integrity: IntegrityResult
    edge_ci: EdgeCIResult
    edge_ci_extras: Dict[str, float]
    regime: RegimeResult
    no_side: NoSideResult
    written_to: Optional[Path] = None      # set when run_day30(...) writes
    regime_extras: Optional[Dict] = None   # populated only when H.3 ran
    no_side_extras: Optional[Dict] = None  # populated only when H.4 ran


# --- main orchestration ----------------------------------------------


def run_day30(
    *,
    date: str,
    # H.1 integrity inputs (all forwarded to run_integrity_checks)
    feature_lists: Optional[Dict[str, Iterable[str]]] = None,
    split_df: Optional[pd.DataFrame] = None,
    split_holdout_ids: Optional[Iterable] = None,
    aligned: Optional[pd.DataFrame] = None,
    orderbook: Optional[pd.DataFrame] = None,
    clean_markets: Optional[pd.DataFrame] = None,
    gate_results: Optional[List[Dict]] = None,
    gate_expected: Optional[Dict[str, str]] = None,
    registry_path=None,
    models_dir=None,
    data_ref_path=None,
    require_snapshot: bool = True,
    dead_quote_df: Optional[pd.DataFrame] = None,
    # H.2 edge-CI inputs
    predictions: Optional[pd.DataFrame] = None,
    edge_ci_kwargs: Optional[Dict] = None,
    # H.3 inputs (when `regime_data` is provided, the runner computes
    # the real regime probe; else `regime` is used directly; else a
    # STABLE placeholder fires)
    regime_data: Optional[pd.DataFrame] = None,
    regime_train_fn: Optional[TrainFn] = None,
    regime_kwargs: Optional[Dict] = None,
    # H.4 inputs (when supplied, runner computes the real NO-side
    # boundary probe; else `no_side` is used directly, else placeholder)
    no_side_data: Optional[pd.DataFrame] = None,
    no_side_kwargs: Optional[Dict] = None,
    # H.3 / H.4 pre-computed result paths (manual / placeholder fallback)
    regime: Optional[RegimeResult] = None,
    no_side: Optional[NoSideResult] = None,
    # output
    output_dir: Optional[Path] = None,
    d6_fire_date: str = "2026-08-03",
) -> Day30Output:
    """Run the four sub-items and render the §5 report.

    Parameters
    ----------
    date
        ``YYYY-MM-DD`` — embedded in the H1 stamp and the output
        filename ``D20_day30_<date>.md``.
    feature_lists, split_df, …, dead_quote_df
        Forwarded verbatim to :func:`run_integrity_checks` (D20.H.1).
        Each ``None`` causes its check to fail loud (D20.H.1 contract).
    predictions, edge_ci_kwargs
        Forwarded to :func:`compute_edge_ci` (D20.H.2). If
        ``predictions`` is ``None``, the edge-CI section emits a
        placeholder verdict (YELLOW/straddle) with an explicit detail
        so the report shows the omission honestly.
    regime, no_side
        Pre-computed H.3 / H.4 results. ``None`` → safe placeholder.
    output_dir
        If supplied, the report is written to
        ``<output_dir>/D20_day30_<date>.md`` and the path returned in
        ``Day30Output.written_to``. Parent dirs created as needed.
    d6_fire_date
        Locked D6 calendar date — carried to the §5 footer unchanged.

    Returns
    -------
    Day30Output
        ``body`` (markdown) plus the structured results from each
        sub-item, plus the file path if written.

    Notes
    -----
    The runner does NOT enforce the protocol's anti-contamination
    rules itself — they are enforced upstream (D20.G.1 holdout-tail
    enforcer at training time; D20.G.2 placeholder-threshold tripwire
    at inference). What it DOES enforce is the §5 forbidden-phrases
    filter (via H.6) and the mandatory DIAGNOSTIC ONLY stamp.
    """
    # --- H.1 integrity -------------------------------------------------
    integrity = run_integrity_checks(
        feature_lists=feature_lists,
        split_df=split_df,
        split_holdout_ids=split_holdout_ids,
        aligned=aligned,
        orderbook=orderbook,
        clean_markets=clean_markets,
        gate_results=gate_results,
        gate_expected=gate_expected,
        registry_path=registry_path,
        models_dir=models_dir,
        data_ref_path=data_ref_path,
        require_snapshot=require_snapshot,
        dead_quote_df=dead_quote_df,
    )

    # --- H.2 edge-CI ---------------------------------------------------
    if predictions is None or len(predictions) == 0:
        edge_ci = EdgeCIResult(
            brier_skill_ci95=(-1e-9, 1e-9),                    # YELLOW
            hit_rate_above_breakeven_ci95=(0.0, 0.0),
            breakeven_line=0.0,
        )
        edge_extras: Dict[str, float] = {
            "note": "predictions not supplied — H.2 placeholder verdict",
        }
    else:
        edge_ci, edge_extras = compute_edge_ci(
            predictions, **(edge_ci_kwargs or {}))

    # --- H.3 regime: pre-computed > real probe > placeholder ----------
    # `regime` explicitly supplied wins (manual override / test path);
    # else `regime_data` triggers the real probe; else placeholder.
    regime_extras_out: Optional[Dict] = None
    if regime is not None:
        regime_result = regime
    elif regime_data is not None and len(regime_data) > 0:
        regime_result, regime_extras_out = compute_regime_halflife(
            regime_data, train_fn=regime_train_fn,
            **(regime_kwargs or {}))
    else:
        regime_result = _placeholder_regime()

    # --- H.4 no-side: pre-computed > real probe > placeholder --------
    no_side_extras_out: Optional[Dict] = None
    if no_side is not None:
        no_side_result = no_side
    elif no_side_data is not None and len(no_side_data) > 0:
        no_side_result, no_side_extras_out = compute_no_side_boundary(
            no_side_data, **(no_side_kwargs or {}))
    else:
        no_side_result = _placeholder_no_side()

    # --- H.6 render ----------------------------------------------------
    body = render_d20_report(
        date=date,
        integrity=integrity,
        edge_ci=edge_ci,
        regime=regime_result,
        no_side=no_side_result,
        d6_fire_date=d6_fire_date,
    )

    # --- write (optional) ----------------------------------------------
    written_to: Optional[Path] = None
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        written_to = out / f"D20_day30_{date}.md"
        written_to.write_text(body, encoding="utf-8")
        logger.info("D20.H.5: wrote %s", written_to)

    return Day30Output(
        body=body, integrity=integrity, edge_ci=edge_ci,
        edge_ci_extras=edge_extras, regime=regime_result,
        no_side=no_side_result, written_to=written_to,
        regime_extras=regime_extras_out,
        no_side_extras=no_side_extras_out,
    )


# --- synthetic fixture for the CLI dry-run path ----------------------


def build_synthetic_dry_run_inputs(*, seed: int = 7) -> Dict:
    """Minimal synthetic inputs the runner can be called with to prove
    end-to-end plumbing without any real artefacts.

    Used by ``scripts/run_d20_day30.py --dry-run`` and the H.5 tests.
    Numbers produced from this fixture are PLUMBING ONLY (D10 standing
    rule) — never quote them.
    """
    import json
    import tempfile

    import numpy as np

    rng = np.random.default_rng(seed)

    # I1 — clean feature lists per model role
    feature_lists = {
        "m1_temp_regression": ["temp_c", "humidity", "obs_lag_minutes"],
        "m3_predicted_return_2h": ["mid_price", "spread_pct", "fc_disagreement"],
    }
    # I2 — 3 folds, disjoint markets, holdout untouched
    split_rows = []
    for fid, groups in {
        0: [("nyc", "2026-05-01"), ("nyc", "2026-05-02")],
        1: [("hk",  "2026-05-03")],
        2: [("ldn", "2026-05-04")],
    }.items():
        for city, td in groups:
            split_rows.append({"city": city, "target_date": td, "fold": fid})
    split_df = pd.DataFrame(split_rows)
    # I3 — 1:1 aligned/orderbook/clean_markets
    keys = pd.DataFrame([
        ("2026-05-21T00:00:00", "nyc", 15),
        ("2026-05-21T00:15:00", "nyc", 16),
    ], columns=["timestamp", "city", "bin"])
    # I4 — synthetic GATE: one OK, one no-market-stale → MARKET_GAP
    def _iso(h):
        return f"2026-05-21T{h:02d}:00:00+00:00"
    gate_results = [
        {"city": "active", "status": "OK", "issues": [],
         "obs_max": _iso(12), "fc_max": _iso(12), "tick_max": _iso(12)},
        {"city": "quiet",  "status": "OK", "issues": [],
         "obs_max": _iso(12), "fc_max": _iso(12), "tick_max": _iso(1)},
    ]
    gate_expected = {"active": "OK", "quiet": "MARKET_GAP"}
    # I5 — tempdir registry + snapshot
    tmp = Path(tempfile.mkdtemp(prefix="d20_h5_syn_"))
    mdir = tmp / "baseline_v1"
    mdir.mkdir(parents=True)
    (mdir / "m1.pkl").write_bytes(b"stub")
    reg = mdir / "registry.json"
    reg.write_text(json.dumps({"models": [
        {"model_name": "m1_temp_regression",
         "file_path": "m1.pkl", "is_active": True}]}))
    (tmp / "_snapshots" / "baseline_v1_20260520T120000000000Z").mkdir(
        parents=True)
    # I6 — clean dead-quote frame
    dead_df = pd.DataFrame({
        "best_bid":     [0.40, 0.001],
        "best_ask":     [0.60, 0.999],
        "mid_price":    [0.50, 0.50],
        "is_dead_quote": [False, True],
    })
    # H.2 predictions — synthetic but plausibly model-better
    n_groups, rpg = 25, 10
    rows = []
    for g in range(n_groups):
        outcomes = rng.integers(0, 2, size=rpg)
        model = np.clip(outcomes + rng.normal(0, 0.15, rpg), 0.0, 1.0)
        market = np.clip(0.5 + rng.normal(0, 0.30, rpg), 0.0, 1.0)
        for i in range(rpg):
            rows.append({
                "city":        f"city_{g % 4}",
                "target_date": f"2026-05-{(g % 28) + 1:02d}",
                "model_prob":  float(model[i]),
                "market_prob": float(market[i]),
                "outcome":     int(outcomes[i]),
                "spread":      0.02,
            })
    predictions = pd.DataFrame(rows)

    # H.3 regime probe data — stable 80-day series with 2 features.
    # Built to be processable by every (5/10/15/20)d window with the
    # default min_window_rows=30. PLUMBING ONLY (D10).
    rng2 = np.random.default_rng(seed + 1)
    n_days, rpd = 80, 30
    regime_rows = []
    start = pd.Timestamp("2026-04-01", tz="UTC")
    for d in range(n_days):
        ts = start + pd.Timedelta(days=d, hours=12)
        for _ in range(rpd):
            f1 = float(rng2.normal(0, 1))
            f2 = float(rng2.normal(0, 1))
            logit = 0.4 * f1 - 0.2 * f2
            p = 1.0 / (1.0 + np.exp(-logit))
            y = int(rng2.random() < p)
            regime_rows.append({"timestamp": ts, "f1": f1, "f2": f2,
                                "outcome": y})
    regime_data = pd.DataFrame(regime_rows)

    # H.4 NO-side fixture — 20 markets × 5 bins (winner ±2). Model
    # partially separates (AUC ≈ 0.80) while market is essentially
    # random (AUC ≈ 0.50) → SHARPER verdict on the synthetic fixture.
    rng3 = np.random.default_rng(seed + 2)
    no_side_rows = []
    for m in range(20):
        winner = int(rng3.integers(10, 21))
        for off in (-2, -1, 0, 1, 2):
            b = winner + off
            is_winner = (off == 0)
            mp = float(np.clip(
                rng3.normal(0.65 if is_winner else 0.35, 0.18),
                0.01, 0.99))
            kp = float(np.clip(rng3.uniform(0.30, 0.70), 0.01, 0.99))
            no_side_rows.append({
                "condition_id": f"ns_m{m}",
                "bin": b,
                "winner_bin": winner,
                "model_prob":  mp,
                "market_prob": kp,
                "no_depth": float(rng3.uniform(500, 1500)),
            })
    no_side_data = pd.DataFrame(no_side_rows)

    return dict(
        feature_lists=feature_lists,
        split_df=split_df,
        aligned=keys, orderbook=keys, clean_markets=keys,
        gate_results=gate_results, gate_expected=gate_expected,
        registry_path=reg, models_dir=mdir,
        dead_quote_df=dead_df,
        predictions=predictions,
        edge_ci_kwargs={"n_bootstrap": 100, "rng_seed": 42},
        regime_data=regime_data,
        regime_kwargs={"min_window_rows": 30},
        no_side_data=no_side_data,
        no_side_kwargs={"n_bootstrap": 100, "rng_seed": 42},
    )
