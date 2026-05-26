"""Canonical quote-row filter for the ticks table (D33, 2026-05-26).

Pre-C42 (upstream dashbox repo), the collector wrote three different WS event
types into the same `ticks` row shape with no discriminator. ~30% of rows
that looked like valid quotes were actually `last_trade_price` tape prints
(written as `best_bid == best_ask == trade_price`), and a smaller fraction
were partial `price_change` updates (one side NULL). Downstream ML readers
that treated every passing-row as a quote were consuming corrupted signal.

C42 added a `source TEXT` column to `ticks` and tagged new rows with
`'book'` / `'trade'` (price_change events dropped at the adapter). The
backfill script (`scripts/c42_backfill_source.py` in the dashbox repo)
populates `source` for legacy rows from structural signature and recomputes
`best_bid` / `best_ask` from the `bids_json` / `asks_json` ladder.

This module provides a single canonical filter for all ML-side ingest paths
so the same semantics are enforced regardless of whether the call site is
the Python aligner, a DuckDB SQL view, or an ad-hoc sqlite SELECT.

Filter semantics — a row is RETAINED iff ALL of the following hold:

  1. `best_bid` and `best_ask` are both NOT NULL.
       Drops `price_change` partial rows (one side NULL).
  2. NOT (`best_bid == best_ask` AND `0.001 < best_bid < 0.999`).
       Drops `last_trade_price` tape ghosts in the typical price range.
       The exclusion of the (0.001, 0.999) range preserves legitimate
       book snapshots of an empty book where bid == ask == placeholder.
  3. If a `source` column exists: row must have `source == 'book'` OR
     `source IS NULL` (legacy, not yet backfilled).
       The structural test (rule 2) doubles as a safety net for NULL rows.

In SQL form (DuckDB / SQLite both speak this dialect):

    best_bid IS NOT NULL
    AND best_ask IS NOT NULL
    AND NOT (best_bid = best_ask
             AND best_bid > 0.001 AND best_bid < 0.999)
    AND (source IS NULL OR source = 'book')   -- omit if column missing

This is intentionally permissive on legacy NULL-source rows: the structural
test catches the dominant contamination case (trade ghosts), and emitting a
hard error would block ML pipelines on partially-backfilled archives. A
warning is logged instead, pointing the operator at the backfill script.
"""

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


def filter_quote_rows(
    df: pd.DataFrame,
    city: Optional[str] = None,
    quiet: bool = False,
) -> pd.DataFrame:
    """Return a copy of `df` with non-quote rows removed.

    See module docstring for the filter rules. `city` is purely cosmetic
    (logged with WARNs). `quiet` suppresses INFO/WARN logs — used in tests
    and tight loops.
    """
    if df is None or df.empty:
        return df.copy() if df is not None else df

    n_in = len(df)
    out = df

    # Rule 1: both prices present (drops 'level' partial rows)
    has_bid = out["best_bid"].notna()
    has_ask = out["best_ask"].notna()
    out = out[has_bid & has_ask]

    # Rule 2: structural ghost filter (drops 'trade' tape prints in the
    # typical price range; preserves empty-book placeholder bid=0.001/
    # ask=0.999 because those have bid != ask).
    bb = out["best_bid"]
    ba = out["best_ask"]
    is_trade_ghost = (bb == ba) & (bb > 0.001) & (bb < 0.999)
    out = out[~is_trade_ghost]

    # Rule 3: source-label filter (if column exists)
    if "source" in out.columns:
        n_null = int(out["source"].isna().sum())
        keep = out["source"].isin(["book"]) | out["source"].isna()
        n_dropped_by_label = (~keep).sum()
        out = out[keep]
        if n_null > 0 and not quiet:
            logger.warning(
                "%s: %d ticks have source=NULL (legacy, not backfilled). "
                "Structural filter applied; run "
                "`python scripts/c42_backfill_source.py` to tag them.",
                city or "<unknown>", n_null,
            )
        if n_dropped_by_label > 0 and not quiet:
            logger.info(
                "%s: dropped %d ticks by source label (non-'book' / non-NULL)",
                city or "<unknown>", int(n_dropped_by_label),
            )
    elif not quiet:
        logger.warning(
            "%s: ticks frame has no `source` column. Applying structural "
            "ghost filter only. Upstream collector + backfill should add it.",
            city or "<unknown>",
        )

    n_out = len(out)
    if not quiet and n_in > 0:
        logger.info(
            "%s: filter_quote_rows kept %d/%d (%.1f%%) ticks",
            city or "<unknown>", n_out, n_in, n_out / n_in * 100.0,
        )

    return out.copy()


# Canonical SQL filter fragment. Use with care — the call site must already
# have a WHERE clause (or use `WHERE 1=1` prefix). Both DuckDB and SQLite
# accept this verbatim. Does NOT include the standard price-validity rules
# (best_bid > 0.001, best_ask >= best_bid) — those are orthogonal and should
# remain in their existing positions.
SQL_QUOTE_FILTER = (
    "best_bid IS NOT NULL "
    "AND best_ask IS NOT NULL "
    "AND NOT (best_bid = best_ask "
    "         AND best_bid > 0.001 AND best_bid < 0.999) "
    "AND (source IS NULL OR source = 'book')"
)


# Variant for engines/schemas that don't have the `source` column yet.
# Identical to SQL_QUOTE_FILTER minus the source clause; structural rules
# still catch the dominant contamination case.
SQL_QUOTE_FILTER_NO_SOURCE = (
    "best_bid IS NOT NULL "
    "AND best_ask IS NOT NULL "
    "AND NOT (best_bid = best_ask "
    "         AND best_bid > 0.001 AND best_bid < 0.999)"
)
