"""D33 — canonical quote-row filter applied at every ML-side ingest path.

Tests the helper `dashbox_ml.utils.tick_filter.filter_quote_rows` directly
and verifies that it is wired into the chokepoint ingest paths so the
~30% trade-tape ghost contamination introduced by the upstream C42 issue
is dropped before any feature engineering / labeling / backtest sees it.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from dashbox_ml.utils.tick_filter import (
    SQL_QUOTE_FILTER,
    SQL_QUOTE_FILTER_NO_SOURCE,
    filter_quote_rows,
)


# --------------------------------------------------------------------------- #
# Helper-level tests
# --------------------------------------------------------------------------- #


def _make_mixed_df() -> pd.DataFrame:
    """A 6-row fixture covering every C42 classification:
      - source='book' / quote
      - source='trade' / ghost (bid==ask)
      - source='level' / partial (one side NULL)
      - source='book' / empty-book placeholder (bid=0.001, ask=0.999)
      - source=NULL  / structural ghost (bid==ask, legacy)
      - source=NULL  / structural book (bid != ask, legacy)
    Expected: rows 0, 3, 5 survive (book label OR legacy structural book).
    """
    return pd.DataFrame([
        {"id": 0, "best_bid": 0.40, "best_ask": 0.60, "source": "book"},
        {"id": 1, "best_bid": 0.42, "best_ask": 0.42, "source": "trade"},
        {"id": 2, "best_bid": 0.50, "best_ask": None, "source": "level"},
        {"id": 3, "best_bid": 0.001, "best_ask": 0.999, "source": "book"},
        {"id": 4, "best_bid": 0.50, "best_ask": 0.50, "source": None},
        {"id": 5, "best_bid": 0.30, "best_ask": 0.70, "source": None},
    ])


def test_d33_filter_keeps_only_book_and_legacy_structural_book():
    df = _make_mixed_df()
    out = filter_quote_rows(df, quiet=True)
    assert sorted(out["id"].tolist()) == [0, 3, 5], (
        f"expected ids [0,3,5], got {sorted(out['id'].tolist())}"
    )


def test_d33_filter_drops_trade_ghost():
    df = pd.DataFrame([
        {"best_bid": 0.42, "best_ask": 0.42, "source": "trade"},
        {"best_bid": 0.42, "best_ask": 0.42, "source": None},  # legacy ghost
    ])
    out = filter_quote_rows(df, quiet=True)
    assert len(out) == 0, "trade ghosts must be dropped (labeled OR legacy)"


def test_d33_filter_drops_level_partial():
    df = pd.DataFrame([
        {"best_bid": 0.5, "best_ask": None, "source": "level"},
        {"best_bid": None, "best_ask": 0.5, "source": "level"},
        {"best_bid": 0.5, "best_ask": None, "source": None},
    ])
    out = filter_quote_rows(df, quiet=True)
    assert len(out) == 0, "level partials must be dropped"


def test_d33_filter_keeps_empty_book_placeholder():
    """bid=0.001, ask=0.999 is the empty-book placeholder. It's a real
    book snapshot at the time, just an illiquid book. Must NOT be filtered
    out — the structural exclusion bid==ask AND in (0.001, 0.999) was
    designed to preserve this case (since bid != ask here)."""
    df = pd.DataFrame([
        {"best_bid": 0.001, "best_ask": 0.999, "source": "book"},
        {"best_bid": 0.001, "best_ask": 0.999, "source": None},  # legacy
    ])
    out = filter_quote_rows(df, quiet=True)
    assert len(out) == 2, "empty-book placeholders must be kept"


def test_d33_filter_no_source_column_falls_back_to_structural():
    """For DataFrames that come from pre-C42 schemas, the source column may
    not exist at all. The structural filter (bid != ask, both not NULL)
    must still catch the dominant trade-ghost contamination."""
    df = pd.DataFrame([
        {"best_bid": 0.40, "best_ask": 0.60},  # book — keep
        {"best_bid": 0.42, "best_ask": 0.42},  # ghost — drop
        {"best_bid": 0.50, "best_ask": None},  # partial — drop
    ])
    out = filter_quote_rows(df, quiet=True)
    assert len(out) == 1
    assert out["best_bid"].iloc[0] == 0.40


def test_d33_filter_empty_df_returns_empty():
    out = filter_quote_rows(pd.DataFrame(), quiet=True)
    assert out is not None and out.empty


def test_d33_filter_returns_copy_not_view():
    """Defensive: modifying the returned frame must not retroactively
    affect the caller's input. Prior bug-class: chained pandas indexing
    sometimes returns a view, leading to SettingWithCopyWarning + spooky
    aliasing across pipeline stages."""
    df = _make_mixed_df()
    out = filter_quote_rows(df, quiet=True)
    out["best_bid"] = 999.0
    assert (df["best_bid"] != 999.0).all(), (
        "filter_quote_rows must return a copy; caller's frame was mutated"
    )


# --------------------------------------------------------------------------- #
# Integration: filter is wired at every ML-side ingest chokepoint
# --------------------------------------------------------------------------- #


def test_d33_aligner_imports_and_uses_filter_quote_rows():
    """Aligner.process_city must call filter_quote_rows. Static guard so
    a refactor that removes the call lights up CI."""
    src = open(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "dashbox_ml", "aligner", "core.py",
        ),
        encoding="utf-8",
    ).read()
    assert "from dashbox_ml.utils.tick_filter import filter_quote_rows" in src
    assert "filter_quote_rows(" in src


def test_d33_clean_markets_imports_and_uses_filter_quote_rows():
    src = open(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "dashbox_ml", "datasets", "clean_markets.py",
        ),
        encoding="utf-8",
    ).read()
    assert "from dashbox_ml.utils.tick_filter import filter_quote_rows" in src
    assert "filter_quote_rows(" in src


def test_d33_city_engine_sql_filters_ghosts():
    """The DuckDB SQL view used by per-city features must reject trade
    ghosts and level partials in its WHERE clause."""
    src = open(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "dashbox_ml", "features", "city_engine.py",
        ),
        encoding="utf-8",
    ).read()
    assert "best_bid IS NOT NULL" in src
    assert "best_ask IS NOT NULL" in src
    # The structural trade-ghost exclusion
    assert "NOT (best_bid = best_ask" in src
    # The source-label filter (DuckDB has the column post-D33 migration)
    assert "source IS NULL OR source = 'book'" in src


def test_d33_duckdb_adapter_schema_has_source_and_view_filters_ghosts():
    """DuckDB adapter must (a) include `source VARCHAR` in CREATE TABLE,
    (b) ALTER it in for existing tables, (c) apply the ghost filter in the
    hourly-resampled view."""
    src = open(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "dashbox_ml", "ingestion", "duckdb_adapter.py",
        ),
        encoding="utf-8",
    ).read()
    assert "source VARCHAR" in src
    assert "ALTER TABLE ticks ADD COLUMN source" in src
    assert "ticks_hourly_resampled" in src
    # The view's WHERE has the structural ghost filter
    view_start = src.index("CREATE OR REPLACE VIEW ticks_hourly_resampled")
    view_end = src.index('"""', view_start + 1)
    view_body = src[view_start:view_end]
    assert "best_bid IS NOT NULL" in view_body
    assert "NOT (best_bid = best_ask" in view_body
    assert "source IS NULL OR source = 'book'" in view_body


def test_d33_orderbook_features_sql_filters_ghosts():
    """The streaming orderbook-features extractor must filter at SQL WHERE
    so per-row JSON parsing is skipped for known-bad rows."""
    src = open(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "dashbox_ml", "datasets", "orderbook_features.py",
        ),
        encoding="utf-8",
    ).read()
    assert "PRAGMA table_info(ticks)" in src
    assert "best_bid IS NOT NULL" in src
    assert "NOT (best_bid = best_ask" in src


def test_d33_quality_checker_reports_source_distribution():
    """The data-quality checker must surface the C42 source distribution
    so operators can see ghost / partial counts in audit reports."""
    src = open(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "dashbox_ml", "quality", "checker.py",
        ),
        encoding="utf-8",
    ).read()
    assert "source_distribution" in src
    assert "c42_backfill_source.py" in src.lower() or "c42_backfill_source" in src


# --------------------------------------------------------------------------- #
# End-to-end: an in-memory SQLite DB with mixed-source ticks flows through
# the filter and only retains book rows.
# --------------------------------------------------------------------------- #


def test_d33_end_to_end_sqlite_filter_round_trip(tmp_path):
    """Build a tiny SQLite DB matching the post-C42 ticks schema, insert one
    row per source class, then run the filter via the canonical helper.
    Verifies the helper interoperates with the actual schema shape."""
    db = tmp_path / "unit.db"
    conn = sqlite3.connect(str(db))
    conn.executescript("""
        CREATE TABLE ticks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, token_id TEXT, bin INTEGER, side TEXT,
            best_bid REAL, best_ask REAL,
            bid_depth REAL, ask_depth REAL,
            bids_json TEXT, asks_json TEXT,
            source TEXT
        );
    """)
    conn.executemany(
        "INSERT INTO ticks (timestamp, token_id, bin, side, best_bid, best_ask, source) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("t1", "tk", 50, "YES", 0.40, 0.60, "book"),     # keep
            ("t2", "tk", 50, "YES", 0.42, 0.42, "trade"),    # drop
            ("t3", "tk", 50, "YES", 0.50, None, "level"),    # drop
            ("t4", "tk", 50, "YES", 0.001, 0.999, "book"),   # keep (placeholder)
            ("t5", "tk", 50, "YES", 0.50, 0.50, None),       # drop (legacy ghost)
            ("t6", "tk", 50, "YES", 0.30, 0.70, None),       # keep (legacy book)
        ],
    )
    conn.commit()
    df = pd.read_sql_query("SELECT * FROM ticks", conn)
    conn.close()

    out = filter_quote_rows(df, city="unit", quiet=True)
    assert sorted(out["timestamp"].tolist()) == ["t1", "t4", "t6"]


def test_d33_sql_filter_constant_runs_against_real_schema(tmp_path):
    """The SQL_QUOTE_FILTER constant must execute against the canonical
    post-C42 SQLite schema (source TEXT column present) without errors."""
    db = tmp_path / "unit.db"
    conn = sqlite3.connect(str(db))
    conn.execute("""
        CREATE TABLE ticks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, best_bid REAL, best_ask REAL,
            source TEXT
        );
    """)
    conn.execute("INSERT INTO ticks (timestamp, best_bid, best_ask, source) "
                 "VALUES ('t', 0.4, 0.6, 'book')")
    conn.execute("INSERT INTO ticks (timestamp, best_bid, best_ask, source) "
                 "VALUES ('t', 0.5, 0.5, 'trade')")
    conn.commit()
    cnt = conn.execute(
        f"SELECT COUNT(*) FROM ticks WHERE {SQL_QUOTE_FILTER}"
    ).fetchone()[0]
    conn.close()
    assert cnt == 1


def test_d33_sql_filter_no_source_constant_runs_against_legacy_schema(tmp_path):
    """The SQL_QUOTE_FILTER_NO_SOURCE constant must execute against the
    pre-C42 schema (no source column) without errors."""
    db = tmp_path / "unit.db"
    conn = sqlite3.connect(str(db))
    conn.execute("""
        CREATE TABLE ticks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, best_bid REAL, best_ask REAL
        );
    """)
    conn.execute("INSERT INTO ticks (timestamp, best_bid, best_ask) "
                 "VALUES ('t', 0.4, 0.6)")
    conn.execute("INSERT INTO ticks (timestamp, best_bid, best_ask) "
                 "VALUES ('t', 0.5, 0.5)")
    conn.commit()
    cnt = conn.execute(
        f"SELECT COUNT(*) FROM ticks WHERE {SQL_QUOTE_FILTER_NO_SOURCE}"
    ).fetchone()[0]
    conn.close()
    assert cnt == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
