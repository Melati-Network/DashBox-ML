"""D20.H.3 — Day-30 regime half-life probe (R1–R3).

`DEVELOPER_DEBT.md` D20.H.3; `D20_PROTOCOL.md` §3.

Answers the honest question: *"How long is feature importance /
calibration stable before drift? Is the 80-day D6 target sufficient,
or is a short rolling retrain required?"* — **not** *"is it
profitable?"*.

Methodology (locked in `D20_PROTOCOL.md` §3):
  * **R1** ``ECE_drift(w)`` — for each window size ``w`` days, train on
    one ``w``-day window and predict the next; ECE over the predictions
    in the next window. Averaged across non-overlapping consecutive
    pairs available in the data.
  * **R2** ``feature_corr(w)`` — Spearman rank correlation of top-10
    feature importance between consecutive training windows. Averaged
    across pairs. Informational only (not used in the verdict).
  * **R3** ``t*`` (half-life) — smallest ``w`` where
    ``ECE_drift(w) ≥ 2 × ECE_drift(w_min)``. If no window doubles the
    baseline, ``t* = None`` (read as STABLE in the renderer).

Verdict per `D20_PROTOCOL.md` §3 thresholds (rendered by H.6's
``RegimeResult`` dataclass):
  * ``t* ≥ 20 d`` (or ``None``) → STABLE (static model viable for D6)
  * ``10 ≤ t* < 20`` → MODERATE (D13 wants rolling retrain ≤ t*/2)
  * ``t* < 10``    → RAPID (D13 + D6 strategy rethink)

The harness is parameter-driven and **synthetic-testable** via an
injectable ``train_fn``. A default LogReg trainer is provided for
ergonomics; callers wiring the real day-30 path inject their own
LightGBM / xgboost trainer. Output is a :class:`RegimeResult` ready for
the H.6 renderer.

Hard rule (D10 + D20 §0): numbers from this module are diagnostic, not
performance; the renderer stamps every output ``DIAGNOSTIC ONLY``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from dashbox_ml.diagnostics.d20_report import RegimeResult

logger = logging.getLogger(__name__)

#: Train-on-train, predict-on-test signature. Caller returns
#: ``(predict_proba(X) -> ndarray, {feature: importance})``.
TrainFn = Callable[[pd.DataFrame, pd.Series],
                   Tuple[Callable[[pd.DataFrame], np.ndarray],
                         Dict[str, float]]]


# --- shared metric helpers (inlined to keep d20_regime self-contained) ---


def _ece_10bin(prob: np.ndarray, outcome: np.ndarray, n_bins: int) -> float:
    """Expected calibration error, equal-width [0, 1] bins."""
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


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation (Pearson on ranks). No scipy dep."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 2 or b.size < 2 or a.size != b.size:
        return float("nan")
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    ma, mb = ra.mean(), rb.mean()
    num = ((ra - ma) * (rb - mb)).sum()
    den = float(np.sqrt(((ra - ma) ** 2).sum() * ((rb - mb) ** 2).sum()))
    if den == 0.0:
        return float("nan")
    return float(num / den)


# --- default trainer (sklearn LogReg) --------------------------------


def default_logreg_train_fn(
    X: pd.DataFrame, y: pd.Series,
) -> Tuple[Callable[[pd.DataFrame], np.ndarray], Dict[str, float]]:
    """Default trainer: sklearn ``LogisticRegression`` (liblinear).

    Returns ``(predict_proba_positive, {feature: |coef|})``. Callers
    that want LightGBM / xgboost / a calibrated stack inject their own
    ``TrainFn``.
    """
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError as exc:  # noqa: BLE001
        raise ImportError(
            "default_logreg_train_fn needs scikit-learn. Either install "
            "it or pass a custom train_fn to compute_regime_halflife."
        ) from exc
    feats = list(X.columns)
    # If only one class is in y_train, LogisticRegression refuses; emit
    # a constant predictor calibrated to that class's prevalence (1.0
    # or 0.0). Importance vector is uniform — this window contributes
    # to ECE_drift but not meaningfully to R2.
    if y.nunique() < 2:
        const = float(y.iloc[0])
        importance = {f: 1.0 / max(len(feats), 1) for f in feats}

        def _predict_const(Xq: pd.DataFrame) -> np.ndarray:
            return np.full(len(Xq), const, dtype=float)

        return _predict_const, importance
    model = LogisticRegression(max_iter=200, solver="liblinear")
    model.fit(X.values, y.values)
    coefs = np.abs(model.coef_[0])
    importance = {f: float(c) for f, c in zip(feats, coefs)}

    def _predict_proba(Xq: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(Xq.values)[:, 1]

    return _predict_proba, importance


# --- per-window pairs ------------------------------------------------


def _iter_non_overlapping_pairs(
    timestamps: pd.Series, window_days: int,
) -> List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Yield (train_start, train_end, test_end) for each
    non-overlapping (train, test) pair of size ``window_days``."""
    t_min = timestamps.min()
    t_max = timestamps.max()
    if pd.isna(t_min) or pd.isna(t_max):
        return []
    total_days = (t_max - t_min).total_seconds() / 86400.0
    n_pairs = int(total_days // window_days) - 1
    if n_pairs < 1:
        return []
    out = []
    for k in range(n_pairs):
        s = t_min + pd.Timedelta(days=k * window_days)
        m = t_min + pd.Timedelta(days=(k + 1) * window_days)
        e = t_min + pd.Timedelta(days=(k + 2) * window_days)
        out.append((s, m, e))
    return out


def _top_k_aligned(
    a: Dict[str, float], b: Dict[str, float], k: int,
) -> Tuple[List[float], List[float]]:
    """Top-k features by importance in ``a``, aligned to ``b``."""
    top = sorted(a.items(), key=lambda kv: -kv[1])[:k]
    ra = [v for _, v in top]
    rb = [b.get(name, 0.0) for name, _ in top]
    return ra, rb


# --- main entry ------------------------------------------------------


def compute_regime_halflife(
    data: pd.DataFrame,
    *,
    timestamp_col: str = "timestamp",
    target_col: str = "outcome",
    feature_cols: Optional[List[str]] = None,
    windows_days: Tuple[int, ...] = (5, 10, 15, 20),
    train_fn: Optional[TrainFn] = None,
    ece_n_bins: int = 10,
    min_window_rows: int = 30,
    doubling_factor: float = 2.0,
    importance_top_k: int = 10,
) -> Tuple[RegimeResult, Dict[str, Any]]:
    """Compute the §3 regime-drift metrics R1–R3.

    Parameters
    ----------
    data
        Long frame with ``timestamp_col``, ``target_col``, and the
        ``feature_cols`` (or every other column if ``feature_cols`` is
        ``None``).
    windows_days
        Window sizes in days (4-tuple per protocol default).
    train_fn
        ``(X_train, y_train) -> (predict_proba, importance)``. If
        ``None``, :func:`default_logreg_train_fn` is used.
    min_window_rows
        Pairs with fewer rows on either side are skipped (logged); the
        window's ECE_drift is the mean over the remaining pairs.
    doubling_factor
        R3 threshold = ``doubling_factor × ECE_drift(w_min)``. Protocol
        default = 2.0 (the "ECE doubles" definition).
    importance_top_k
        R2 ranks the top-k features by the FIRST window's importance,
        then aligns to the SECOND window's importance for the same
        feature names (per protocol "top-10").

    Returns
    -------
    (result, extras)
        ``result`` — :class:`RegimeResult` (R1 ECE map, R3 t*) ready
        for the H.6 renderer. ``extras`` — ``{"feature_corr_by_window_
        days": …, "n_pairs_by_window_days": …, "baseline_window":
        int, "baseline_ece": float}``.

    Raises
    ------
    ValueError
        Missing ``timestamp_col``/``target_col``, no feature columns,
        or no window in ``windows_days`` can form even one valid
        (train, test) pair.
    """
    if train_fn is None:
        train_fn = default_logreg_train_fn
    for col in (timestamp_col, target_col):
        if col not in data.columns:
            raise ValueError(
                f"compute_regime_halflife: missing column {col!r}")
    if feature_cols is None:
        feature_cols = [c for c in data.columns
                        if c not in (timestamp_col, target_col)]
    if not feature_cols:
        raise ValueError(
            "compute_regime_halflife: no feature columns to train on")

    df = data.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True,
                                       errors="coerce")
    df = (df.dropna(subset=[timestamp_col, target_col])
            .sort_values(timestamp_col)
            .reset_index(drop=True))
    if df.empty:
        raise ValueError("compute_regime_halflife: data empty after "
                         "coercion / dropna")

    ece_by_window: Dict[int, float] = {}
    corr_by_window: Dict[int, float] = {}
    n_pairs_by_window: Dict[int, int] = {}

    for w in windows_days:
        pairs = _iter_non_overlapping_pairs(df[timestamp_col], w)
        eces: List[float] = []
        importances: List[Dict[str, float]] = []
        for (t_start, t_mid, t_end) in pairs:
            mtr = (df[timestamp_col] >= t_start) & (df[timestamp_col] < t_mid)
            mte = (df[timestamp_col] >= t_mid)   & (df[timestamp_col] < t_end)
            train_df = df.loc[mtr]
            test_df  = df.loc[mte]
            if (len(train_df) < min_window_rows
                    or len(test_df) < min_window_rows):
                continue
            X_tr = train_df[feature_cols]
            y_tr = train_df[target_col].astype(int)
            X_te = test_df[feature_cols]
            y_te = test_df[target_col].astype(int).to_numpy()
            try:
                predict_fn, importance = train_fn(X_tr, y_tr)
                probs = np.asarray(predict_fn(X_te), dtype=float)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "D20.H.3 window=%d pair %s/%s: train/predict failed (%s)",
                    w, t_start.isoformat(), t_mid.isoformat(), exc)
                continue
            eces.append(_ece_10bin(probs, y_te.astype(float), ece_n_bins))
            importances.append(importance)
        ece_by_window[int(w)] = (float(np.mean(eces)) if eces
                                 else float("nan"))
        n_pairs_by_window[int(w)] = len(eces)
        if len(importances) >= 2:
            corrs: List[float] = []
            for i in range(len(importances) - 1):
                ra, rb = _top_k_aligned(importances[i], importances[i + 1],
                                        importance_top_k)
                c = _spearman(np.asarray(ra), np.asarray(rb))
                if np.isfinite(c):
                    corrs.append(c)
            corr_by_window[int(w)] = (float(np.mean(corrs)) if corrs
                                      else float("nan"))
        else:
            corr_by_window[int(w)] = float("nan")

    valid_w = [w for w in sorted(ece_by_window)
               if np.isfinite(ece_by_window[w])]
    if not valid_w:
        raise ValueError(
            "compute_regime_halflife: no window in "
            f"{tuple(windows_days)} could form a valid (train, test) "
            f"pair on this data (rows/min_window_rows={len(df)}/"
            f"{min_window_rows})")

    baseline_w = valid_w[0]
    baseline = ece_by_window[baseline_w]
    threshold = baseline * doubling_factor
    if baseline <= 0.0:
        # No measurable baseline; cannot detect doubling.
        t_star: Optional[float] = None
    else:
        doubled = [w for w in valid_w if ece_by_window[w] >= threshold]
        # Exclude the baseline window itself — it trivially equals
        # baseline so cannot be its own "doubled" point.
        doubled = [w for w in doubled if w != baseline_w]
        t_star = float(min(doubled)) if doubled else None

    result = RegimeResult(
        ece_drift_by_window_days=ece_by_window,
        t_star_days=t_star,
    )
    extras = {
        "feature_corr_by_window_days": corr_by_window,
        "n_pairs_by_window_days": n_pairs_by_window,
        "baseline_window": int(baseline_w),
        "baseline_ece": float(baseline),
        "doubling_factor": float(doubling_factor),
    }
    logger.info(
        "D20.H.3: ECE_drift=%s t*=%s (baseline w=%dd, ece=%.4f, "
        "doubling factor=%.2f)", ece_by_window, t_star, baseline_w,
        baseline, doubling_factor)
    return result, extras
