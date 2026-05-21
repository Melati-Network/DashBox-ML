"""D20.H.2 — Day-30 edge-as-CI reporter (E1–E6).

`DEVELOPER_DEBT.md` D20.H.2; `D20_PROTOCOL.md` §2.

Answers the honest question *"Is `model_prob` more accurate than
`market_prob`, with enough confidence to clear breakeven cost?"* —
**not** *"is it profitable?"*. Every reported quantity carries a 95 %
CI (E3, E5) or is a single derived constant (E4, E6); the point
estimates E1 / E2 are intermediate.

Methodology (locked in `D20_PROTOCOL.md` §2):
  * **E1** Brier(model) = mean ``(model_prob - outcome)²`` over the
    evaluation window.
  * **E2** Brier(market) = ditto with ``market_prob``.
  * **E3** Brier skill score = ``1 - E1 / E2``; CI95 by **stratified
    bootstrap** on ``(city, target_date)`` with B=1000 (default).
  * **E4** ECE — 10-bin expected calibration error of ``model_prob``
    against the realised outcome.
  * **E5** Hit-rate above breakeven — within rows that *decided* to
    trade (``decided_col``), the realised win rate (or the fraction
    where realised return ≥ breakeven, if ``realized_return_col`` is
    provided). CI95 by the same stratified bootstrap.
  * **E6** Breakeven line — ``fee_rate · p_median · (1 − p_median) +
    spread_median`` in price-point space (D14 `cost_model.py`).

Output: an :class:`~dashbox_ml.diagnostics.d20_report.EdgeCIResult`
ready for the H.6 renderer (only E3/E5/E6 appear in §5; E1/E2/E4 are
returned as an ``extras`` dict for logging / breakdown).

Hard rule (D10 + D20 §0): no number from this module is performance;
the renderer's `DIAGNOSTIC ONLY` stamp accompanies any rendered output.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from dashbox_ml.diagnostics.d20_report import EdgeCIResult

logger = logging.getLogger(__name__)


# --- helpers ----------------------------------------------------------


def _brier(prob: np.ndarray, outcome: np.ndarray) -> float:
    return float(np.mean((prob - outcome) ** 2))


def _brier_skill(model_b: float, market_b: float) -> float:
    """1 - E1/E2; safe on degenerate market_b == 0."""
    if market_b == 0.0:
        # Market is perfect — model can only match or be worse.
        # Skill is 0 if model is also perfect, -inf otherwise.
        return 0.0 if model_b == 0.0 else float("-inf")
    return 1.0 - model_b / market_b


def _ece_10bin(prob: np.ndarray, outcome: np.ndarray, n_bins: int) -> float:
    """Expected Calibration Error on equal-width [0, 1] bins."""
    n = len(prob)
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(prob, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        if not mask.any():
            continue
        bin_n = int(mask.sum())
        ece += (bin_n / n) * abs(prob[mask].mean() - outcome[mask].mean())
    return float(ece)


def _stratified_resample_indices(
    groups: np.ndarray, rng: np.random.Generator,
) -> np.ndarray:
    """Sample groups WITH replacement, concatenate all member-row
    indices. Result length ≈ len(groups) on average."""
    uniq = np.unique(groups)
    sampled = rng.choice(uniq, size=len(uniq), replace=True)
    # Build group → indices map once
    by_group: Dict = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    idx = np.fromiter(
        (j for g in sampled for j in by_group[g]),
        dtype=np.int64,
    )
    return idx


# --- E6 breakeven -----------------------------------------------------


def compute_breakeven_line(
    prices: np.ndarray,
    spreads: Optional[np.ndarray],
    fee_rate: float,
) -> float:
    """E6: ``fee_rate * p_median * (1 - p_median) + spread_median``
    in price-point space (D14)."""
    p = float(np.nanmedian(prices)) if len(prices) else 0.5
    sp = (float(np.nanmedian(spreads)) if spreads is not None
          and len(spreads) else 0.0)
    return fee_rate * p * (1.0 - p) + sp


# --- main entry -------------------------------------------------------


def compute_edge_ci(
    predictions: pd.DataFrame,
    *,
    model_prob_col: str = "model_prob",
    market_prob_col: str = "market_prob",
    outcome_col: str = "outcome",
    decided_col: Optional[str] = None,
    realized_return_col: Optional[str] = None,
    spread_col: str = "spread",
    group_cols: Tuple[str, ...] = ("city", "target_date"),
    fee_rate: float = 0.05,
    n_bootstrap: int = 1000,
    rng_seed: int = 42,
    ece_n_bins: int = 10,
) -> Tuple[EdgeCIResult, Dict[str, float]]:
    """Compute the §2 edge-CI metrics E1–E6.

    Parameters
    ----------
    predictions
        Long frame of evaluation rows. Required columns:
        ``model_prob_col``, ``market_prob_col``, ``outcome_col``, and
        every column in ``group_cols``. Optional: ``decided_col``
        (Boolean — defaults to all rows decided),
        ``realized_return_col`` (else "win" = ``outcome == 1``),
        ``spread_col`` (else spread term = 0).
    fee_rate
        Per-side taker fee rate (D14 default 0.05 = Polymarket Weather).
    n_bootstrap
        Number of stratified-by-``group_cols`` bootstrap resamples
        (B = 1000 per protocol).
    rng_seed
        Bootstrap RNG seed; report is reproducible given identical
        input + seed.
    ece_n_bins
        Equal-width ECE bins (10 per protocol).

    Returns
    -------
    (result, extras)
        ``result`` — an :class:`EdgeCIResult` (E3, E5, E6) consumable
        by D20.H.6 renderer. ``extras`` — ``{'e1_brier_model', 'e2_
        brier_market', 'e4_ece', 'n_rows', 'n_decisions', 'n_groups'}``
        for downstream logging / breakdown.

    Raises
    ------
    ValueError
        ``predictions`` empty, a required column missing, or fewer than
        2 groups (stratified bootstrap is undefined on 1 group).
    """
    if len(predictions) == 0:
        raise ValueError("compute_edge_ci: predictions frame is empty")
    for col in (model_prob_col, market_prob_col, outcome_col, *group_cols):
        if col not in predictions.columns:
            raise ValueError(
                f"compute_edge_ci: missing column {col!r} "
                f"(have: {list(predictions.columns)})")

    df = predictions.copy()
    df["_group"] = df[list(group_cols)].astype(str).agg("|".join, axis=1)
    n_groups = df["_group"].nunique()
    if n_groups < 2:
        raise ValueError(
            f"compute_edge_ci: stratified bootstrap needs ≥ 2 groups "
            f"(got {n_groups})")

    model_prob = pd.to_numeric(df[model_prob_col], errors="coerce").to_numpy()
    market_prob = pd.to_numeric(df[market_prob_col], errors="coerce").to_numpy()
    outcome = pd.to_numeric(df[outcome_col], errors="coerce").to_numpy()
    groups = df["_group"].to_numpy()

    # E6 breakeven uses the entire window (the market_prob is the entry
    # price for the cheap side per EEE §9.1).
    spreads = (pd.to_numeric(df[spread_col], errors="coerce").to_numpy()
               if spread_col in df.columns else None)
    e6_breakeven = compute_breakeven_line(market_prob, spreads, fee_rate)

    # Point estimates E1 / E2 / E4 on the full window.
    e1 = _brier(model_prob, outcome)
    e2 = _brier(market_prob, outcome)
    e4_ece = _ece_10bin(model_prob, outcome, ece_n_bins)

    # E5 setup — within the "decided" subset, define a "win" indicator.
    if decided_col is None:
        decided = np.ones(len(df), dtype=bool)
    else:
        if decided_col not in df.columns:
            raise ValueError(
                f"compute_edge_ci: decided_col {decided_col!r} missing")
        decided = df[decided_col].astype(bool).to_numpy()
    if realized_return_col is not None:
        if realized_return_col not in df.columns:
            raise ValueError(
                f"compute_edge_ci: realized_return_col "
                f"{realized_return_col!r} missing")
        rr = pd.to_numeric(df[realized_return_col],
                           errors="coerce").to_numpy()
        # "Win" = realised return clears the breakeven line.
        wins = (rr >= e6_breakeven).astype(float)
    else:
        wins = outcome.astype(float)
    n_decisions = int(decided.sum())

    # --- bootstrap stratified by (city, target_date) ---
    rng = np.random.default_rng(rng_seed)
    bs_skill = np.empty(n_bootstrap, dtype=float)
    bs_hitrate = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        idx = _stratified_resample_indices(groups, rng)
        m_b = _brier(model_prob[idx], outcome[idx])
        k_b = _brier(market_prob[idx], outcome[idx])
        bs_skill[b] = _brier_skill(m_b, k_b)
        dec_b = decided[idx]
        if dec_b.any():
            bs_hitrate[b] = wins[idx][dec_b].mean()
        else:
            bs_hitrate[b] = np.nan

    def _ci(arr: np.ndarray) -> Tuple[float, float]:
        ok = arr[np.isfinite(arr)]
        if len(ok) == 0:
            return (float("nan"), float("nan"))
        lo, hi = np.percentile(ok, [2.5, 97.5])
        # The dataclass rejects lo > hi via __post_init__; clamp the
        # degenerate equal-percentile case to avoid spurious failure on
        # constant inputs.
        if lo > hi:
            lo = hi
        return (float(lo), float(hi))

    result = EdgeCIResult(
        brier_skill_ci95=_ci(bs_skill),
        hit_rate_above_breakeven_ci95=_ci(bs_hitrate),
        breakeven_line=e6_breakeven,
    )
    extras = {
        "e1_brier_model": e1,
        "e2_brier_market": e2,
        "e4_ece": e4_ece,
        "n_rows": int(len(df)),
        "n_decisions": n_decisions,
        "n_groups": int(n_groups),
        "n_bootstrap": int(n_bootstrap),
    }
    logger.info(
        "D20.H.2: E1=%.4f E2=%.4f E3_CI=%s E4_ECE=%.4f E5_CI=%s E6=%.4f "
        "(rows=%d decisions=%d groups=%d B=%d)",
        e1, e2, result.brier_skill_ci95, e4_ece,
        result.hit_rate_above_breakeven_ci95, e6_breakeven,
        extras["n_rows"], extras["n_decisions"], extras["n_groups"],
        extras["n_bootstrap"])
    return result, extras
