"""D20.G.1 — Holdout-tail isolation enforcer.

`DEVELOPER_DEBT.md` D20.G.1; `D20_PROTOCOL.md` §0 rule 5:
    *25 % market terakhir (urut by `resolved_at`) di-set aside; tidak
    boleh disentuh sampai D6.*

This module materialises the rule in code so violating it requires an
explicit, loud opt-in (`unlock_holdout=True`) — never silent.

Vocabulary
----------
* A **market** is identified by ``condition_id`` (one per
  ``city, market_type, target_date`` — see D15).
* The **holdout-tail** is the **last `fraction` of resolved markets when
  sorted by `terminal_at`** (= the midday early-resolve time if present,
  else the final `resolved_at`; see D15). Unresolved markets are
  excluded from the ranking (no terminal time → cannot be "last").

API
---
* :func:`get_holdout_tail` — deterministic id set given a resolutions /
  clean_markets frame.
* :class:`HoldoutContamination` — raised when assertion fails.
* :func:`assert_no_holdout_touched` — gate at a pipeline boundary.

Designed to be wired at training / inference / backtest entry points.
Default behaviour is **byte-identical** to today (the gate is opt-in at
the caller level: pass the holdout set in or skip the call). Pre-D6 the
intent is that any code path that *would* touch holdout markets is
caught loud, not silent.
"""

from __future__ import annotations

import logging
import warnings
from typing import Iterable

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_FRACTION = 0.25
DEFAULT_MARKET_ID = "condition_id"
DEFAULT_TIME_COL = "terminal_at"


class HoldoutContamination(AssertionError):
    """Raised when a dataframe contains markets in the D20 holdout-tail.

    Subclass of :class:`AssertionError` so existing `pytest` /
    `assert`-based guards interoperate, but distinguishable in `try/
    except` for higher-level handlers (e.g. CI failure annotation).
    """


def get_holdout_tail(
    resolutions: pd.DataFrame,
    fraction: float = DEFAULT_FRACTION,
    market_id_col: str = DEFAULT_MARKET_ID,
    time_col: str = DEFAULT_TIME_COL,
) -> set:
    """Return the set of ``market_id_col`` values that constitute the
    D20 holdout-tail.

    Parameters
    ----------
    resolutions
        Frame containing at least ``market_id_col`` and ``time_col``.
        Typically the D15 ``clean_markets`` output (one row per
        ``(condition_id, bin, side)`` is fine — duplicates collapse).
    fraction
        Tail fraction in (0, 1]. Default = 0.25 (D20 §0 rule 5).
    market_id_col
        Column identifying a market (default ``"condition_id"``).
    time_col
        Column carrying the per-market terminal timestamp (default
        ``"terminal_at"``). Rows with NaT/None in this column are
        treated as **unresolved** and excluded from the ranking.

    Returns
    -------
    set
        ``market_id_col`` values for the markets in the holdout-tail.
        Empty set if no resolved markets exist.

    Notes
    -----
    * Determinism: secondary sort by ``market_id_col`` so a stable cut
      survives ties on ``time_col``. The same input frame always
      produces the same set.
    * Tie-handling at the 25-% cut: when the cut falls between two
      markets sharing the same ``time_col``, the deterministic
      secondary sort decides; rerunning produces an identical set.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction!r}")
    for col in (market_id_col, time_col):
        if col not in resolutions.columns:
            raise KeyError(
                f"resolutions frame is missing required column {col!r} "
                f"(has: {list(resolutions.columns)})")

    # Collapse to one row per market (unique resolution time per market;
    # if duplicates differ keep the LATEST so a backfilled midday→final
    # ordering is respected).
    per_market = (
        resolutions[[market_id_col, time_col]]
        .dropna(subset=[time_col])
        .sort_values(time_col)
        .drop_duplicates(subset=[market_id_col], keep="last")
    )
    if per_market.empty:
        return set()

    # Deterministic secondary key on the id so ties at the cut are stable.
    ordered = per_market.sort_values(
        by=[time_col, market_id_col], kind="mergesort"
    ).reset_index(drop=True)

    n = len(ordered)
    n_holdout = max(1, int(round(n * fraction)))
    tail = ordered.iloc[n - n_holdout:][market_id_col]
    return set(tail.tolist())


def assert_no_holdout_touched(
    df: pd.DataFrame,
    holdout_ids: Iterable,
    market_id_col: str = DEFAULT_MARKET_ID,
    *,
    unlock_holdout: bool = False,
    context: str = "",
) -> None:
    """Raise :class:`HoldoutContamination` if ``df`` references any
    holdout market.

    Parameters
    ----------
    df
        Frame to gate (features / labels / predictions / backtest input).
    holdout_ids
        Iterable of forbidden market ids (typically the output of
        :func:`get_holdout_tail`).
    market_id_col
        Column in ``df`` carrying the market id (default
        ``"condition_id"``).
    unlock_holdout
        Explicit opt-out. When ``True`` the gate degrades to a loud
        :mod:`warnings` + ``logger.warning`` message and returns
        without raising. Use **only** for the post-D6 final evaluation.
    context
        Free-form caller tag included in the error/warn message
        (e.g. ``"trainer.fit"``, ``"backtest.run"``).

    Notes
    -----
    * ``market_id_col`` missing from ``df`` is itself a defect (the
      gate cannot verify) → raises ``KeyError`` even if ``unlock`` is
      True. Better fail loud than silently let untracked rows pass.
    """
    if market_id_col not in df.columns:
        raise KeyError(
            f"holdout gate could not run: df is missing market_id_col "
            f"{market_id_col!r} (has: {list(df.columns)})")

    forbidden = set(holdout_ids)
    if not forbidden:
        return                                 # nothing to enforce

    present = set(df[market_id_col].dropna().unique())
    overlap = forbidden & present
    if not overlap:
        return

    tag = f" [{context}]" if context else ""
    msg = (
        f"D20.G.1 holdout-tail contamination{tag}: {len(overlap)} "
        f"forbidden market id(s) present in df "
        f"({sorted(overlap)[:5]!r}{'…' if len(overlap) > 5 else ''}). "
        f"D20_PROTOCOL.md §0 rule 5: the 25%% holdout-tail is set "
        f"aside until D6.")
    if unlock_holdout:
        warnings.warn(msg + " (UNLOCK_HOLDOUT=True — bypassing gate)",
                      stacklevel=2)
        logger.warning("%s (unlock_holdout=True)", msg)
        return
    raise HoldoutContamination(msg)
