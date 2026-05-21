"""D20.G.1 — Holdout-tail isolation enforcer (deterministic).

`DEVELOPER_DEBT.md` D20.G.1; `D20_PROTOCOL.md` §0 rule 5. Verifies:
  * the holdout set is a deterministic 25 % tail by `terminal_at`;
  * unresolved markets are excluded from the ranking;
  * ``assert_no_holdout_touched`` raises on contamination;
  * ``unlock_holdout=True`` degrades to a loud warning (never silent);
  * a frame missing the id column fails loud even when "unlocked".
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from dashbox_ml.diagnostics.holdout_tail import (
    DEFAULT_FRACTION,
    HoldoutContamination,
    assert_no_holdout_touched,
    get_holdout_tail,
)


def _mk(ids, times):
    """Build a one-row-per-market resolutions frame."""
    return pd.DataFrame({
        "condition_id": ids,
        "terminal_at":  pd.to_datetime(times, utc=True, errors="coerce"),
    })


# ── deterministic tail selection ─────────────────────────────────────
def test_default_fraction_is_25_percent():
    assert DEFAULT_FRACTION == 0.25


def test_tail_is_last_quarter_by_time():
    df = _mk(
        ["m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8"],
        ["2026-05-01", "2026-05-02", "2026-05-03", "2026-05-04",
         "2026-05-05", "2026-05-06", "2026-05-07", "2026-05-08"],
    )
    holdout = get_holdout_tail(df, fraction=0.25)
    # 8 markets * 0.25 = 2 → last two by time
    assert holdout == {"m7", "m8"}


def test_unresolved_markets_excluded_from_ranking():
    df = _mk(
        ["a", "b", "c", "unresolved_x", "unresolved_y"],
        ["2026-05-01", "2026-05-02", "2026-05-03", None, None],
    )
    holdout = get_holdout_tail(df, fraction=0.5)   # tail = 2 of the 3 resolved
    assert holdout == {"b", "c"}
    assert "unresolved_x" not in holdout
    assert "unresolved_y" not in holdout


def test_duplicates_collapse_to_one_row_per_market():
    """A real clean_markets frame has many rows per condition_id (per
    bin × side). The holdout must be computed per market, not per row."""
    df = pd.DataFrame({
        "condition_id": ["a"]*4 + ["b"]*4 + ["c"]*4 + ["d"]*4,
        "terminal_at":  pd.to_datetime(
            ["2026-05-01"]*4 + ["2026-05-02"]*4
            + ["2026-05-03"]*4 + ["2026-05-04"]*4, utc=True),
        "bin":  [10, 11, 12, 13] * 4,
        "side": ["YES", "NO", "YES", "NO"] * 4,
    })
    holdout = get_holdout_tail(df, fraction=0.25)
    assert holdout == {"d"}                  # 1/4 of 4 = 1


def test_tie_breaking_is_deterministic():
    """Ties on terminal_at resolved by secondary sort on market id."""
    df = _mk(
        ["m_z", "m_a", "m_m"],
        ["2026-05-01", "2026-05-01", "2026-05-01"],
    )
    # All same time → secondary sort by condition_id → tail = {m_z}
    holdout_1 = get_holdout_tail(df, fraction=1/3)
    holdout_2 = get_holdout_tail(df, fraction=1/3)   # same input → same out
    assert holdout_1 == holdout_2 == {"m_z"}


def test_empty_resolutions_returns_empty():
    df = _mk([], [])
    assert get_holdout_tail(df) == set()


def test_all_unresolved_returns_empty():
    df = _mk(["a", "b"], [None, None])
    assert get_holdout_tail(df) == set()


def test_at_least_one_market_held_out():
    """fraction=0.25 on 2 markets rounds to 0 — but the floor is 1
    (cannot have a zero-market holdout)."""
    df = _mk(["a", "b"], ["2026-05-01", "2026-05-02"])
    holdout = get_holdout_tail(df, fraction=0.25)
    assert holdout == {"b"}                  # the later one


def test_invalid_fraction_raises():
    df = _mk(["a"], ["2026-05-01"])
    with pytest.raises(ValueError):
        get_holdout_tail(df, fraction=0.0)
    with pytest.raises(ValueError):
        get_holdout_tail(df, fraction=1.5)


def test_missing_columns_raise():
    df = pd.DataFrame({"foo": [1, 2]})
    with pytest.raises(KeyError):
        get_holdout_tail(df)


# ── assert_no_holdout_touched gate ───────────────────────────────────
def test_assert_passes_when_no_overlap():
    df = pd.DataFrame({"condition_id": ["a", "b", "c"]})
    assert_no_holdout_touched(df, holdout_ids={"x", "y"})   # no raise


def test_assert_raises_on_overlap():
    df = pd.DataFrame({"condition_id": ["a", "b", "forbidden_1"]})
    with pytest.raises(HoldoutContamination) as exc:
        assert_no_holdout_touched(
            df, holdout_ids={"forbidden_1"}, context="trainer.fit")
    assert "forbidden_1" in str(exc.value)
    assert "trainer.fit" in str(exc.value)
    assert "D20.G.1" in str(exc.value)
    assert "rule 5" in str(exc.value)


def test_assert_empty_holdout_is_noop():
    df = pd.DataFrame({"condition_id": ["a"]})
    assert_no_holdout_touched(df, holdout_ids=set())    # no raise


def test_assert_missing_market_id_raises_even_unlocked():
    """Cannot verify a frame without the id column — fail loud even
    when unlock_holdout=True (the gate's *unverifiability* is itself a
    defect; bypassing it is worse)."""
    df = pd.DataFrame({"foo": [1, 2]})
    with pytest.raises(KeyError):
        assert_no_holdout_touched(
            df, holdout_ids={"any"}, unlock_holdout=True)


def test_unlock_holdout_warns_loud_but_does_not_raise():
    df = pd.DataFrame({"condition_id": ["a", "forbidden_2"]})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert_no_holdout_touched(
            df, holdout_ids={"forbidden_2"},
            unlock_holdout=True, context="post_d6_eval")
        # exactly one UserWarning, message contains the contamination
        # detail and the unlock flag
        assert len(w) == 1
        msg = str(w[0].message)
        assert "forbidden_2" in msg
        assert "UNLOCK_HOLDOUT" in msg
        assert "post_d6_eval" in msg


def test_overlap_count_in_message_is_clipped_for_readability():
    """A very large overlap should be summarised, not dump 1k ids."""
    forbidden = {f"m_{i:04d}" for i in range(100)}
    df = pd.DataFrame({"condition_id": sorted(forbidden)})
    with pytest.raises(HoldoutContamination) as exc:
        assert_no_holdout_touched(df, holdout_ids=forbidden)
    s = str(exc.value)
    assert "100 forbidden market" in s
    assert "…" in s                          # ellipsis on the id sample


# ── round-trip: get_holdout_tail → assert_no_holdout_touched ────────
def test_holdout_round_trip_blocks_training_on_tail():
    """Realistic flow: derive holdout from resolutions, then assert
    the training frame excludes those ids → must pass when training is
    on the head, must raise when it pulls a tail market."""
    resolutions = _mk(
        ["m1", "m2", "m3", "m4"],
        ["2026-05-01", "2026-05-02", "2026-05-03", "2026-05-04"],
    )
    holdout = get_holdout_tail(resolutions, fraction=0.25)
    assert holdout == {"m4"}

    train_clean = pd.DataFrame({"condition_id": ["m1", "m2", "m3"]})
    assert_no_holdout_touched(train_clean, holdout)          # ok

    train_contaminated = pd.DataFrame({"condition_id": ["m1", "m2", "m4"]})
    with pytest.raises(HoldoutContamination):
        assert_no_holdout_touched(train_contaminated, holdout)
