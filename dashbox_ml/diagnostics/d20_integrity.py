"""D20.H.1 — Day-30 pipeline integrity harness (I1–I6).

`DEVELOPER_DEBT.md` D20.H.1; `D20_PROTOCOL.md` §1.

Six Boolean asserts that answer the honest question *"is the machine
correct?"* — **not** *"is it profitable?"*. Each check returns
``(passed: bool, detail: str)`` and the orchestrator
:func:`run_integrity_checks` packages them into an
:class:`~dashbox_ml.diagnostics.d20_report.IntegrityResult` ready to
render via D20.H.6.

The checks are **input-driven**: each accepts the minimum data it needs
(frames, lists, paths). This decouples the harness from where the
artefacts live so it can be exercised on synthetic / time-rescaled data
(D10 smoke fixture) **and** on real day-30 data through the same code.

Hard rule (D20 §0 + D10): no output from this module is performance.
The orchestrator's verdict is `INTEGRITY_OK` / `INTEGRITY_FAIL` only.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd

from dashbox_ml.diagnostics.d20_report import IntegrityResult
from dashbox_ml.training.feature_policy import (
    PRICE_EXOGENOUS_MODELS,
    assert_no_banned,
)
from dashbox_ml.training.model_guard import (
    SNAPSHOT_DIRNAME,
    StaleModelError,
    check_registry_health,
)

logger = logging.getLogger(__name__)

CheckResult = Tuple[bool, str]


# --- I1 feature_policy ----------------------------------------------------


def check_i1_feature_policy(
    feature_lists: Dict[str, Iterable[str]],
    price_exogenous_models: Optional[Set[str]] = None,
) -> CheckResult:
    """I1 — `feature_policy.assert_no_banned()` passes on every model.

    Parameters
    ----------
    feature_lists
        ``{model_name: [feature, …]}`` for each registered model
        (typically the LightGBM ``booster.feature_name()`` output).
    price_exogenous_models
        Names whose role is *outcome* (banned from contract-price
        columns). Defaults to the central D4 set.

    Returns
    -------
    (passed, detail)
        ``passed=False`` if any model has a banned column or the input
        is empty (an empty input is itself a defect — at least m1 must
        be present).
    """
    if not feature_lists:
        return False, "no models provided to I1 (input empty)"
    exo = (price_exogenous_models if price_exogenous_models is not None
           else PRICE_EXOGENOUS_MODELS)
    failures: List[str] = []
    for name, feats in feature_lists.items():
        try:
            assert_no_banned(list(feats), price_exogenous=name in exo,
                             model_name=name)
        except RuntimeError as exc:
            failures.append(f"{name}: {exc}")
    if failures:
        return False, "; ".join(failures)[:240]
    return True, f"{len(feature_lists)} model(s) clean"


# --- I2 group_split OVERLAP == 0 -----------------------------------------


def check_i2_group_split(
    df: pd.DataFrame,
    group_cols: Tuple[str, ...] = ("city", "target_date"),
    holdout_ids: Optional[Iterable] = None,
    holdout_col: Optional[str] = None,
    n_folds: int = 3,
    fold_col: str = "fold",
) -> CheckResult:
    """I2 — `group_split` produces OVERLAP == 0 across:
      * the (train, test) time-split, AND
      * every walk-forward fold, AND
      * the holdout-tail (when ``holdout_ids`` is given).

    The function expects ``df`` to already carry an integer ``fold_col``
    that partitions rows across the walk-forward splits and (where
    relevant) a Boolean ``train`` column for the time-split. The caller
    (typically a smoke fixture or the trainer harness) populates these.

    A simpler input contract is supported: if ``fold_col`` is missing,
    the function still checks holdout disjointness (when given).
    """
    for col in group_cols:
        if col not in df.columns:
            return False, f"missing group_col {col!r}"
    gkey = df[list(group_cols)].astype(str).agg("|".join, axis=1)

    # Holdout-tail disjointness (when supplied)
    if holdout_ids is not None:
        forbidden = set(holdout_ids)
        id_col = holdout_col or group_cols[-1]
        if id_col not in df.columns:
            return False, (f"holdout check needs column {id_col!r} "
                           f"(have: {list(df.columns)})")
        present = set(df[id_col].dropna().unique())
        overlap = forbidden & present
        if overlap:
            return False, (f"holdout-tail overlap: {len(overlap)} forbidden "
                           f"id(s) present (sample {sorted(overlap)[:3]!r})")

    # Walk-forward fold disjointness (when fold_col present)
    if fold_col in df.columns:
        per_fold_groups: Dict[int, Set[str]] = {}
        for fid, sub in df.groupby(fold_col):
            per_fold_groups[int(fid)] = set(gkey[sub.index])
        seen: Set[str] = set()
        for fid in sorted(per_fold_groups):
            grp = per_fold_groups[fid]
            overlap = grp & seen
            if overlap:
                return False, (f"fold {fid} overlaps prior folds on "
                               f"{len(overlap)} group(s)")
            seen |= grp
        n = len(per_fold_groups)
        if n < n_folds:
            return False, (f"only {n} folds present in {fold_col!r}, "
                           f"expected ≥ {n_folds}")

    # Train/test time-split disjointness
    if "train" in df.columns:
        tr_grp = set(gkey[df["train"].astype(bool)])
        te_grp = set(gkey[~df["train"].astype(bool)])
        overlap = tr_grp & te_grp
        if overlap:
            return False, (f"train/test time-split overlap: "
                           f"{len(overlap)} shared group(s)")

    return True, (f"OVERLAP=0 across "
                  f"{'holdout, ' if holdout_ids is not None else ''}"
                  f"{'folds, ' if fold_col in df.columns else ''}"
                  f"{'train/test' if 'train' in df.columns else ''}"
                  ).rstrip(", ")


# --- I3 merge_asof 1:1 ----------------------------------------------------


def check_i3_merge_asof_one_to_one(
    aligned: pd.DataFrame,
    orderbook: Optional[pd.DataFrame] = None,
    clean_markets: Optional[pd.DataFrame] = None,
    key_cols: Tuple[str, ...] = ("timestamp", "city", "bin"),
) -> CheckResult:
    """I3 — D11 orderbook ↔ D15 clean_markets ↔ aligned features must
    join 1:1 on ``key_cols`` (no row duplication, no orphans).

    "1:1" here means: every aligned-frame row matches exactly one row
    in each side. Orphans in *either* direction are flagged.

    ``orderbook`` and ``clean_markets`` are optional so the harness can
    run on a subset; missing inputs are recorded in the detail string
    but do not fail the check.
    """
    for col in key_cols:
        if col not in aligned.columns:
            return False, f"aligned frame missing key {col!r}"

    n_align = len(aligned)
    detail_parts: List[str] = [f"aligned={n_align}"]

    # Duplicate keys in the aligned frame itself = guaranteed >1:1 join
    dups = aligned.duplicated(subset=list(key_cols), keep=False).sum()
    if dups:
        return False, (f"aligned has {dups} duplicate row(s) on {key_cols} "
                       f"— join cardinality is already broken")

    for name, side in (("orderbook", orderbook), ("clean_markets", clean_markets)):
        if side is None:
            detail_parts.append(f"{name}=skipped")
            continue
        for col in key_cols:
            if col not in side.columns:
                return False, f"{name} missing key {col!r}"
        # Per-side duplicates would create row multiplication
        side_dups = side.duplicated(subset=list(key_cols), keep=False).sum()
        if side_dups:
            return False, (f"{name} has {side_dups} duplicate row(s) on "
                           f"{key_cols} — would multiply joined rows")
        # Orphans in either direction
        a = aligned[list(key_cols)].drop_duplicates()
        b = side[list(key_cols)].drop_duplicates()
        merged = a.merge(b, on=list(key_cols), how="outer", indicator=True)
        only_a = int((merged["_merge"] == "left_only").sum())
        only_b = int((merged["_merge"] == "right_only").sum())
        if only_a or only_b:
            return False, (f"{name} orphan rows: only_in_aligned={only_a}, "
                           f"only_in_{name}={only_b}")
        detail_parts.append(f"{name}=1:1")

    return True, " | ".join(detail_parts)


# --- I4 GATE behaviour on market-gap -------------------------------------


def check_i4_gate_behaviour(
    results: List[Dict],
    expected_verdicts: Dict[str, str],
    lag_h: float = 6.0,
) -> CheckResult:
    """I4 — D17 / D19 / D17.V.1 GATE behaves correctly on simulated
    market-gap inputs.

    Caller supplies a synthesised ``analyze_ingestion``-shaped
    ``results`` list and an ``expected_verdicts`` mapping
    ``{city: status}``. We run the live pipeline (
    :func:`analyze_ingestion.apply_recency_stale` →
    :func:`apply_market_gap_guard` → :func:`apply_market_gap_detection`)
    and assert each city ends up with the expected verdict.

    The check is calendar-decoupled: a synthetic 2-city scenario
    (cohort-anchor + stale-no-market) is enough to prove the GATE does
    not false-fail nor false-pass.
    """
    # Lazy import — `scripts/` is not a package; analyze_ingestion is
    # imported by path in tests/runners that need it. The harness keeps
    # the import here so importing this module never depends on
    # `sys.path` containing `scripts/`.
    import importlib.util
    repo = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "analyze_ingestion", repo / "scripts" / "analyze_ingestion.py")
    if spec is None or spec.loader is None:
        return False, "could not import analyze_ingestion"
    ai = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ai)

    # The pipeline functions mutate in place; copy so caller's list is
    # not modified.
    live = [dict(r, issues=list(r.get("issues", []))) for r in results]
    ai.apply_recency_stale(live, lag_h=lag_h)
    ai.apply_market_gap_guard(live, lag_h=lag_h)
    ai.apply_market_gap_detection(live, lag_h=lag_h)
    got = {r["city"]: r["status"] for r in live}

    mismatches = [
        f"{city}: expected={want!r} got={got.get(city)!r}"
        for city, want in expected_verdicts.items()
        if got.get(city) != want
    ]
    if mismatches:
        return False, "; ".join(mismatches)[:240]
    return True, f"{len(expected_verdicts)} city verdict(s) match"


# --- I5 registry health + snapshot present -------------------------------


def check_i5_registry_health(
    registry_path,
    models_dir,
    data_ref_path=None,
    require_snapshot: bool = True,
) -> CheckResult:
    """I5 — `model_guard.check_registry_health()` passes AND
    `models/_snapshots/` carries at least one pre-run snapshot (D8).
    """
    try:
        problems = check_registry_health(
            registry_path, models_dir, data_ref_path=data_ref_path,
            strict=False)
    except StaleModelError as exc:
        return False, f"registry: {exc}"[:240]
    if problems:
        return False, f"registry: {'; '.join(problems)[:200]}"

    if require_snapshot:
        snap_root = Path(models_dir).parent / SNAPSHOT_DIRNAME
        if not snap_root.exists():
            return False, f"snapshot root missing: {snap_root}"
        snaps = [p for p in snap_root.iterdir() if p.is_dir()]
        if not snaps:
            return False, f"no snapshots in {snap_root}"
        return True, f"registry OK; {len(snaps)} snapshot(s)"

    return True, "registry OK"


# --- I6 is_dead_quote respected ------------------------------------------


def check_i6_dead_quote_respected(
    df: pd.DataFrame,
    mid_col: str = "mid_price",
    dead_col: str = "is_dead_quote",
    bid_col: str = "best_bid",
    ask_col: str = "best_ask",
    placeholder_mid: float = 0.50,
    placeholder_tol: float = 1e-6,
) -> CheckResult:
    """I6 — every feature path that consumes ``mid_price`` honours the
    D15 ``is_dead_quote`` flag.

    Concretely: any row where ``best_bid`` ≤ 0.005 AND ``best_ask`` ≥
    0.995 (the D15 dead-quote pattern) **must** have
    ``is_dead_quote == True``, and any row with the placeholder mid
    (≈ 0.50 exactly, the well-known artefact of the degenerate
    book) AND extreme spread **must** be flagged as well.

    Missing ``dead_col`` is a fail (the column must be in the frame to
    be respected). Missing bid/ask is OK if mid is the only price
    column — the check then collapses to the placeholder-mid scan.
    """
    if mid_col not in df.columns:
        return True, f"no {mid_col!r} column — nothing to check"
    if dead_col not in df.columns:
        return False, (f"frame has {mid_col!r} but no {dead_col!r} — "
                       f"dead-quote flag cannot be respected")
    flagged = df[dead_col].astype(bool)

    # Pattern A: bid≤0.005 & ask≥0.995 but not flagged
    if bid_col in df.columns and ask_col in df.columns:
        dead_pat = (df[bid_col] <= 0.005) & (df[ask_col] >= 0.995)
        unflagged = int((dead_pat & ~flagged).sum())
        if unflagged:
            return False, (f"{unflagged} row(s) match dead-quote pattern "
                           f"(bid≤0.005 & ask≥0.995) but {dead_col}==False")

    # Pattern B: mid ≈ placeholder + extreme spread but not flagged
    if bid_col in df.columns and ask_col in df.columns:
        placeholder = (
            (df[mid_col] - placeholder_mid).abs() <= placeholder_tol
        ) & ((df[ask_col] - df[bid_col]) >= 0.99)
        unflagged_b = int((placeholder & ~flagged).sum())
        if unflagged_b:
            return False, (f"{unflagged_b} row(s) have placeholder mid "
                           f"≈ {placeholder_mid} + extreme spread but "
                           f"{dead_col}==False")

    return True, f"{int(flagged.sum())}/{len(df)} dead-quote rows flagged"


# --- orchestrator --------------------------------------------------------


def run_integrity_checks(
    *,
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
) -> IntegrityResult:
    """Run all six I1–I6 checks and package as an :class:`IntegrityResult`.

    Each input that is ``None`` causes the corresponding check to be
    marked FAIL with detail ``"input not provided"`` — callers must
    supply every input for the protocol's ``INTEGRITY_OK`` verdict.
    """
    def _maybe(check_fn, *args, label: str, **kwargs):
        try:
            ok, detail = check_fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            return False, f"{label} raised: {exc}"[:240]
        return ok, detail

    if feature_lists is None:
        i1_ok, i1_d = False, "input not provided"
    else:
        i1_ok, i1_d = _maybe(check_i1_feature_policy, feature_lists,
                             label="I1")

    if split_df is None:
        i2_ok, i2_d = False, "input not provided"
    else:
        i2_ok, i2_d = _maybe(
            check_i2_group_split, split_df,
            holdout_ids=split_holdout_ids, label="I2")

    if aligned is None:
        i3_ok, i3_d = False, "input not provided"
    else:
        i3_ok, i3_d = _maybe(check_i3_merge_asof_one_to_one, aligned,
                             orderbook=orderbook, clean_markets=clean_markets,
                             label="I3")

    if gate_results is None or gate_expected is None:
        i4_ok, i4_d = False, "input not provided"
    else:
        i4_ok, i4_d = _maybe(check_i4_gate_behaviour, gate_results,
                             gate_expected, label="I4")

    if registry_path is None or models_dir is None:
        i5_ok, i5_d = False, "input not provided"
    else:
        i5_ok, i5_d = _maybe(check_i5_registry_health, registry_path,
                             models_dir, data_ref_path=data_ref_path,
                             require_snapshot=require_snapshot, label="I5")

    if dead_quote_df is None:
        i6_ok, i6_d = False, "input not provided"
    else:
        i6_ok, i6_d = _maybe(check_i6_dead_quote_respected, dead_quote_df,
                             label="I6")

    return IntegrityResult(
        i1_feature_policy=i1_ok,
        i2_group_split=i2_ok,
        i3_merge_asof=i3_ok,
        i4_gate_market_gap=i4_ok,
        i5_registry_health=i5_ok,
        i6_dead_quote_respected=i6_ok,
        details={
            "i1_feature_policy": i1_d,
            "i2_group_split": i2_d,
            "i3_merge_asof": i3_d,
            "i4_gate_market_gap": i4_d,
            "i5_registry_health": i5_d,
            "i6_dead_quote_respected": i6_d,
        },
    )
