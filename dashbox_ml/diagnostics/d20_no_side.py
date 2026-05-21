"""D20.H.4 — Day-30 NO-side boundary-bin probe (B1–B5).

`DEVELOPER_DEBT.md` D20.H.4; `D20_PROTOCOL.md` §4; refinements in
`EDGE_INVESTIGATION.md` §3.3–§3.4.

Answers the honest question: *"Is `model_prob` sharper than market
consensus on the bin-winner-vs-boundary problem, with enough margin to
clear fee + lose-tail?"* — **not** *"is NO-side profitable?"*.

Methodology (locked in `D20_PROTOCOL.md` §4):
  * **B1** boundary count median per market — within each
    ``condition_id`` (one Polymarket weather market = HIGH or LOW for a
    given city/target_date), count bins whose distance to the winner
    bin equals ``boundary_offset`` (default 1). Median across markets.
  * **B2** NO depth distribution at cheapest ask — median NO-side
    ``no_depth_col`` across boundary-bin rows.
  * **B3** model AUC on (winner = 1, boundary = 0) labels, restricted
    to (winner, ±boundary_offset) rows.
  * **B4** market AUC on the same restricted set, using
    ``market_prob`` as score.
  * **B5** = B3 − B4 with **CI95 stratified bootstrap** on
    ``condition_id``.

Verdict per `D20_PROTOCOL.md` §4 (rendered by H.6's NoSideResult):
  * ``B5_lower > 0.05`` → SHARPER (model strictly sharper than market)
  * ``B5_upper < 0``    → DULLER  (model strictly worse)
  * else               → INDISTINGUISHABLE

Hard rule (D10 + D20 §0): numbers from this module are diagnostic, not
performance; renderer stamps every output DIAGNOSTIC ONLY.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from dashbox_ml.diagnostics.d20_report import NoSideResult

logger = logging.getLogger(__name__)


# --- AUC primitive (no sklearn dependency at module load) ------------


def _binary_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC of ``scores`` against binary ``labels`` (0/1).

    Returns ``NaN`` when ``labels`` contains only one class (AUC
    undefined on a single-class set). Computed via the rank formula
    (no sklearn dep so this module stays light).
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if scores.size == 0 or scores.size != labels.size:
        return float("nan")
    pos = labels == 1
    neg = labels == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Mann-Whitney U / (n_pos * n_neg). Average ranks handle ties.
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    sum_pos_ranks = float(ranks[pos].sum())
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


# --- per-market boundary extraction ----------------------------------


def _boundary_rows(
    df: pd.DataFrame, market_col: str, bin_col: str, winner_col: str,
    boundary_offset: int,
) -> pd.DataFrame:
    """Restrict ``df`` to rows where the bin is the winner OR at
    exactly ``boundary_offset`` from it. Adds a Boolean
    ``_is_winner`` column for downstream AUC labelling."""
    d = df.dropna(subset=[winner_col]).copy()
    d["_dist"] = (d[bin_col].astype(int) - d[winner_col].astype(int)).abs()
    d["_is_winner"] = (d["_dist"] == 0).astype(int)
    # Keep only winner and boundary rows
    return d[d["_dist"].isin([0, boundary_offset])].drop(columns=["_dist"])


def _boundary_count_per_market(
    df: pd.DataFrame, market_col: str, bin_col: str, winner_col: str,
    boundary_offset: int,
) -> pd.Series:
    """Number of distinct boundary bins observed per market."""
    d = df.dropna(subset=[winner_col]).copy()
    d["_dist"] = (d[bin_col].astype(int) - d[winner_col].astype(int)).abs()
    bnd = d[d["_dist"] == boundary_offset]
    if bnd.empty:
        return pd.Series([], dtype=float)
    return bnd.groupby(market_col)[bin_col].nunique()


# --- main entry ------------------------------------------------------


def compute_no_side_boundary(
    predictions: pd.DataFrame,
    *,
    market_id_col: str = "condition_id",
    bin_col: str = "bin",
    winner_bin_col: str = "winner_bin",
    model_prob_col: str = "model_prob",
    market_prob_col: str = "market_prob",
    no_depth_col: Optional[str] = "no_depth",
    boundary_offset: int = 1,
    n_bootstrap: int = 1000,
    rng_seed: int = 42,
) -> Tuple[NoSideResult, Dict[str, Any]]:
    """Compute the §4 NO-side boundary metrics B1–B5.

    Parameters
    ----------
    predictions
        Long frame with one row per ``(market, bin)``. Required:
        ``market_id_col``, ``bin_col``, ``winner_bin_col`` (constant
        per market), ``model_prob_col``, ``market_prob_col``.
        Optional: ``no_depth_col`` (else B2 = 0.0). Rows where the
        market has no winner (unresolved) are excluded.
    boundary_offset
        Distance from the winner that defines a "boundary" bin.
        Default 1 (the EEE-doc convention; bin 14 / 16 around winner
        15).
    n_bootstrap, rng_seed
        Stratified bootstrap on ``market_id_col`` — B=1000 default
        per protocol; reproducible by seed.

    Returns
    -------
    (result, extras)
        ``result`` — :class:`NoSideResult` (B1, B2, B3, B4, B5 CI) for
        H.6. ``extras`` — ``{"n_markets", "n_pairs", "b3_point",
        "b4_point", "b5_point"}`` for downstream logging / breakdown.

    Raises
    ------
    ValueError
        Empty frame, missing required column, or < 2 resolved markets
        (stratified bootstrap is undefined on 1 group).
    """
    if len(predictions) == 0:
        raise ValueError("compute_no_side_boundary: predictions empty")
    required = (market_id_col, bin_col, winner_bin_col,
                model_prob_col, market_prob_col)
    for col in required:
        if col not in predictions.columns:
            raise ValueError(
                f"compute_no_side_boundary: missing column {col!r} "
                f"(have: {list(predictions.columns)})")

    # B1 boundary count median
    counts = _boundary_count_per_market(
        predictions, market_id_col, bin_col, winner_bin_col,
        boundary_offset)
    b1_median = float(counts.median()) if not counts.empty else 0.0

    # Restrict to (winner, ±offset) pairs
    sub = _boundary_rows(predictions, market_id_col, bin_col,
                         winner_bin_col, boundary_offset)
    n_markets = int(sub[market_id_col].nunique())
    if n_markets < 2:
        raise ValueError(
            f"compute_no_side_boundary: stratified bootstrap needs ≥ 2 "
            f"resolved markets (got {n_markets})")

    # B2 NO depth median across boundary rows (only boundary, not winner)
    boundaries_only = sub[sub["_is_winner"] == 0]
    if no_depth_col is not None and no_depth_col in sub.columns:
        b2_depth_median = float(
            pd.to_numeric(boundaries_only[no_depth_col],
                          errors="coerce").median())
        if not np.isfinite(b2_depth_median):
            b2_depth_median = 0.0
    else:
        b2_depth_median = 0.0

    # Point estimates B3, B4 (and B5) on the full subset
    model = pd.to_numeric(sub[model_prob_col], errors="coerce").to_numpy()
    market = pd.to_numeric(sub[market_prob_col], errors="coerce").to_numpy()
    y = sub["_is_winner"].to_numpy()
    b3 = _binary_auc(model, y)
    b4 = _binary_auc(market, y)
    b5_point = b3 - b4 if (np.isfinite(b3) and np.isfinite(b4)) else float("nan")

    # Stratified bootstrap on market_id
    rng = np.random.default_rng(rng_seed)
    markets = sub[market_id_col].to_numpy()
    uniq_markets = np.unique(markets)
    # Pre-index rows by market for fast resampling
    market_to_idx: Dict = {m: np.where(markets == m)[0]
                            for m in uniq_markets}

    bs = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        sampled = rng.choice(uniq_markets, size=len(uniq_markets),
                             replace=True)
        idx = np.concatenate([market_to_idx[m] for m in sampled])
        m_auc = _binary_auc(model[idx], y[idx])
        k_auc = _binary_auc(market[idx], y[idx])
        bs[b] = (m_auc - k_auc) if (np.isfinite(m_auc)
                                    and np.isfinite(k_auc)) else np.nan

    finite = bs[np.isfinite(bs)]
    if finite.size == 0:
        b5_ci: Tuple[float, float] = (float("nan"), float("nan"))
    else:
        lo, hi = np.percentile(finite, [2.5, 97.5])
        if lo > hi:                              # numeric pathological
            lo = hi
        b5_ci = (float(lo), float(hi))

    result = NoSideResult(
        b1_boundary_count_median=b1_median,
        b2_no_depth_median_usd=b2_depth_median,
        b3_model_auc=float(b3) if np.isfinite(b3) else 0.5,
        b4_market_auc=float(b4) if np.isfinite(b4) else 0.5,
        b5_auc_gap_ci95=b5_ci,
    )
    extras = {
        "n_markets": n_markets,
        "n_pairs": int(len(sub)),
        "b3_point": float(b3) if np.isfinite(b3) else float("nan"),
        "b4_point": float(b4) if np.isfinite(b4) else float("nan"),
        "b5_point": b5_point,
        "n_bootstrap": int(n_bootstrap),
        "boundary_offset": int(boundary_offset),
    }
    logger.info(
        "D20.H.4: B1=%.2f B2=%.0f B3=%.4f B4=%.4f B5=%.4f CI=%s "
        "(markets=%d pairs=%d B=%d offset=%d)",
        b1_median, b2_depth_median, b3, b4, b5_point, b5_ci,
        n_markets, extras["n_pairs"], n_bootstrap, boundary_offset)
    return result, extras
