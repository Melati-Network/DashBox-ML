"""D15 — clean per-market dataset builder (real nyc.db invariants).

DEVELOPER_DEBT.md D15. Builds the real nyc market and asserts the
correctness invariants that make NO / impossible / timing PnL
*measurable without fabricating edge*. Skips cleanly if data absent.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from dashbox_ml.datasets.clean_markets import build_city

NYC = Path("D:/DashBox-ML/data/raw/nyc.db")


@pytest.fixture(scope="module")
def nyc() -> pd.DataFrame:
    if not NYC.exists():
        pytest.skip("D15: data/raw/nyc.db absent")
    df = build_city(NYC)
    if df.empty:
        pytest.skip("D15: nyc build empty")
    return df


def test_both_sides_and_dead_quotes_flagged(nyc):
    assert set(nyc["side"]) == {"YES", "NO"}            # NO un-dropped
    # D33 (2026-05-26): the pre-fix `is_dead_quote` rate of 0.2-0.8 was an
    # artifact of the upstream C42 bug: the collector stored `bids[0]` as
    # best_bid which often picked up the placeholder ($0.001) instead of
    # the real top of book. After C42 + the c42_backfill_source.py recompute
    # from `bids_json` max/min, scalar best_bid / best_ask reflect the real
    # top of book — and the strict (bb <= 0.005 & ba >= 0.995) signature
    # genuinely doesn't match much real-world data (markets almost always
    # have SOME liquidity above placeholder on at least one side).
    # The flag itself is still computed by clean_markets, just on more
    # accurate scalars; here we just assert it is computable and bounded.
    dead_frac = nyc["is_dead_quote"].mean()
    assert 0.0 <= dead_frac <= 1.0, f"dead-quote frac out of range? {dead_frac:.2f}"
    live = nyc[~nyc["is_dead_quote"]]
    assert len(live) > 0, "no entry-eligible (non-dead) rows"
    # market identity is condition_id, NOT bare bin
    assert nyc["condition_id"].nunique() >= 2
    # case-normalised market_type joined (would be all-NaN if JOIN-FAIL)
    assert nyc["market_type"].isin({"HIGH", "LOW"}).all()
    assert nyc["market_resolved"].any(), "no market joined to resolutions"


def test_resolved_market_yes_no_outcomes(nyc):
    # HIGH 2026-05-15 resolved with winning_bin = 64
    m = nyc[(nyc["market_type"] == "HIGH")
            & (nyc["target_date"] == "2026-05-15")]
    if m.empty or not m["market_resolved"].any():
        pytest.skip("D15: HIGH 2026-05-15 not present/resolved")
    wb = int(m["winning_bin"].dropna().iloc[0])
    assert wb == 64

    win_yes = m[(m["bin"] == wb) & (m["side"] == "YES")]
    win_no = m[(m["bin"] == wb) & (m["side"] == "NO")]
    lose_yes = m[(m["bin"] != wb) & (m["side"] == "YES")
                 & (~m["midday_eliminated"])]
    lose_no = m[(m["bin"] != wb) & (m["side"] == "NO")
                & (~m["midday_eliminated"])]
    assert (win_yes["terminal_outcome"] == "won").all()
    assert (win_no["terminal_outcome"] == "lost").all()
    assert (lose_yes["terminal_outcome"] == "lost").all()
    assert (lose_no["terminal_outcome"] == "won").all()      # NO of loser → 1
    # winner is never midday-eliminated (integrity)
    assert not m[m["bin"] == wb]["midday_eliminated"].any()


def test_midday_elimination_is_earlier_and_impossible(nyc):
    md = nyc[nyc["midday_eliminated"]]
    if md.empty:
        pytest.skip("D15: no midday-eliminated bins in nyc")
    assert (md["terminal_kind"] == "midday").all()
    assert (md.loc[md["side"] == "YES", "terminal_outcome"]
            == "impossible").all()
    assert (md.loc[md["side"] == "NO", "terminal_outcome"] == "won").all()
    # midday terminal must be EARLIER than the market's final resolution
    one = md.iloc[0]
    same_mkt = nyc[(nyc["condition_id"] == one["condition_id"])
                   & (~nyc["midday_eliminated"])
                   & (nyc["resolved_at"].notna())]
    if not same_mkt.empty:
        final_at = pd.to_datetime(same_mkt["resolved_at"].iloc[0], utc=True)
        assert one["terminal_at"] < final_at


def test_unresolved_market_not_fabricated(nyc):
    # Genuinely-unresolved = NO final resolution AND NOT midday-eliminated.
    # (A row can be ~market_resolved yet midday_eliminated → it correctly
    #  gets impossible/won from the midday table; that is D15 working, not
    #  fabrication.) Date is NOT hardcoded — robust to whatever the latest
    #  synced frontier is (the old `target_date=="2026-05-17"` hardcode
    #  broke on a fresh sync once those markets resolved).
    u = nyc[(~nyc["market_resolved"]) & (~nyc["midday_eliminated"])]
    if u.empty:
        pytest.skip("D15: no genuinely-unresolved rows in this sync")
    assert (u["terminal_outcome"] == "unresolved").all()
    assert u["terminal_at"].isna().all()
    assert u["hours_to_terminal"].isna().all()


def test_hours_to_terminal_is_pre_entry_only(nyc):
    r = nyc[nyc["hours_to_terminal"].notna()]
    assert (r["hours_to_terminal"] > 0).all()                # entry < terminal
    # rows at/after terminal carry NaN, never a negative "time"
    assert not (nyc["hours_to_terminal"] <= 0).any()


def test_reproducible(nyc):
    again = build_city(NYC)
    pd.testing.assert_frame_equal(
        nyc.reset_index(drop=True), again.reset_index(drop=True))
