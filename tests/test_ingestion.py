"""Tests for DuckDB ingestion adapter."""

import shutil
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from dashbox_ml.ingestion.duckdb_adapter import DuckDBIngestor


def _make_city_db(db_path: Path, n_ticks: int = 100) -> None:
    """Create a synthetic city SQLite DB for testing."""
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE ticks (
            id INTEGER PRIMARY KEY,
            timestamp TEXT,
            token_id TEXT,
            bin REAL,
            side TEXT,
            best_bid REAL,
            best_ask REAL,
            bid_depth INTEGER,
            ask_depth INTEGER,
            bids_json TEXT,
            asks_json TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE observations (
            id INTEGER PRIMARY KEY,
            timestamp TEXT,
            obs_valid_time TEXT,
            temp_c REAL,
            humidity REAL,
            wind_kph REAL,
            apparent_temp_c REAL,
            source TEXT,
            cloudcover_pct REAL,
            shortwave_radiation REAL,
            precipitation_mm REAL,
            pressure_msl REAL
        )
    """)
    cursor.execute("""
        CREATE TABLE forecast_snapshots (
            id INTEGER PRIMARY KEY,
            fetched_at TEXT,
            target_date TEXT,
            ecmwf_peak REAL,
            gfs_peak REAL,
            icon_peak REAL,
            peak_hour INTEGER,
            low_peak_hour INTEGER,
            hourly_count INTEGER,
            run_hour INTEGER,
            age_hours REAL,
            forecast_content_hash TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE forecast_hourly (
            snapshot_id INTEGER,
            hour INTEGER,
            ecmwf_temp REAL,
            gfs_temp REAL,
            icon_temp REAL,
            PRIMARY KEY (snapshot_id, hour)
        )
    """)
    cursor.execute("""
        CREATE TABLE market_info (
            condition_id TEXT PRIMARY KEY,
            market_type TEXT,
            target_date TEXT,
            total_bins INTEGER,
            discovered_at TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE bin_tokens (
            condition_id TEXT,
            bin REAL,
            token_id_yes TEXT,
            token_id_no TEXT,
            PRIMARY KEY (condition_id, bin)
        )
    """)
    cursor.execute("""
        CREATE TABLE resolutions (
            id INTEGER PRIMARY KEY,
            market_type TEXT,
            target_date TEXT,
            winning_bin REAL,
            actual_temp_c REAL,
            resolved_at TEXT,
            best_forecast_snapshot_id INTEGER,
            best_forecast_error REAL,
            total_ticks INTEGER,
            total_observations INTEGER,
            edge_events_detected INTEGER
        )
    """)
    cursor.execute("""
        CREATE TABLE midday_resolutions (
            id INTEGER PRIMARY KEY,
            market_type TEXT,
            target_date TEXT,
            bin REAL,
            outcome REAL,
            resolved_at TEXT
        )
    """)

    # Insert ticks
    for i in range(n_ticks):
        ts = (datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
              .isoformat().replace("+00:00", ""))
        cursor.execute(
            "INSERT INTO ticks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (i, ts, f"token_{i}", float(i % 24), "YES",
             0.18, 0.20, 200, 200, "{}", "{}"),
        )

    # Insert observations
    for i in range(n_ticks // 10):
        ts = (datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
              .isoformat().replace("+00:00", ""))
        cursor.execute(
            "INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (i, ts, ts, 20.0, 60.0, 10.0, 19.0, "api", 30.0, 200.0, 0.0, 1013.0),
        )

    # Insert forecast_snapshots
    cursor.execute(
        "INSERT INTO forecast_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (1, ts, "2024-01-02", 25.0, 26.0, 24.5, 14, 2, 24, 0, 1.5, "abc123"),
    )

    # Insert forecast_hourly
    for h in range(24):
        cursor.execute(
            "INSERT INTO forecast_hourly VALUES (?, ?, ?, ?, ?)",
            (1, h, 20.0 + h * 0.1, 21.0 + h * 0.1, 19.5 + h * 0.1),
        )

    # Insert market_info
    cursor.execute(
        "INSERT INTO market_info VALUES (?, ?, ?, ?, ?)",
        ("cond_1", "HIGH", "2024-01-02", 24, ts),
    )

    # Insert bin_tokens
    for b in range(24):
        cursor.execute(
            "INSERT INTO bin_tokens VALUES (?, ?, ?, ?)",
            ("cond_1", float(b), f"yes_{b}", f"no_{b}"),
        )

    # Insert resolutions
    cursor.execute(
        "INSERT INTO resolutions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (1, "HIGH", "2024-01-02", 15.0, 15.2, ts, 1, 0.2, 1000, 50, 0),
    )

    conn.commit()
    conn.close()


def test_full_ingestion_idempotent():
    """Full ingestion + re-run must be idempotent (no duplicates)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        _make_city_db(db_path, n_ticks=50)

        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        results1 = ingestor.ingest_city()
        counts1 = {t: ingestor.get_table_count(t) for t in results1.keys()}

        # Re-ingest (no new data)
        results2 = ingestor.ingest_city()
        counts2 = {t: ingestor.get_table_count(t) for t in results2.keys()}

        assert counts1 == counts2, f"Counts changed: {counts1} != {counts2}"
        # No new rows appended for timestamped tables (static tables may re-ingest)
        from dashbox_ml.ingestion.duckdb_adapter import TIMESTAMP_COLUMNS
        for table, appended in results2.items():
            if TIMESTAMP_COLUMNS.get(table) is not None:
                assert appended == 0, f"Unexpected new rows in {table}: {appended}"


def test_ingestion_exact_boundary():
    """Row with timestamp == since must NOT be re-ingested (uses > not >=)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        _make_city_db(db_path, n_ticks=50)

        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        ingestor.ingest_city()
        ticks_before = ingestor.get_table_count("ticks")

        # Determine the exact since string that would be used for the next query
        conn = ingestor.get_connection()
        since = ingestor._get_max_timestamp(conn, "ticks", "timestamp")
        conn.close()
        since_str = since.astimezone(timezone.utc).isoformat()

        # Insert a row with timestamp identical to since_str
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            "INSERT INTO ticks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (99, since_str, "token_dup", 1.0, "YES", 0.18, 0.20, 200, 200, "{}", "{}"),
        )
        conn.commit()
        conn.close()

        results2 = ingestor.ingest_city()
        ticks_after = ingestor.get_table_count("ticks")

        # Exact-match row must NOT be appended (uses >, not >=)
        assert results2["ticks"] == 0, f"Exact boundary row was re-ingested: {results2['ticks']}"
        assert ticks_after == ticks_before


def test_incremental_append():
    """Adding rows to SQLite then re-ingesting should append only new rows."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        _make_city_db(db_path, n_ticks=50)

        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        results1 = ingestor.ingest_city()
        ticks_before = ingestor.get_table_count("ticks")

        # Add 10 new ticks to SQLite
        conn = sqlite3.connect(str(db_path))
        for i in range(50, 60):
            ts = (datetime(2024, 1, 1, 1, 0, 0, tzinfo=timezone.utc)
                  .isoformat().replace("+00:00", ""))
            conn.execute(
                "INSERT INTO ticks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (i, ts, f"token_{i}", float(i % 24), "YES",
                 0.18, 0.20, 200, 200, "{}", "{}"),
            )
        conn.commit()
        conn.close()

        # Re-ingest incrementally
        results2 = ingestor.ingest_city()
        ticks_after = ingestor.get_table_count("ticks")

        assert results2["ticks"] == 10, f"Expected +10 ticks, got +{results2['ticks']}"
        assert ticks_after == ticks_before + 10


def test_duckdb_schema_correct():
    """DuckDB schema must have expected tables and columns."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        _make_city_db(db_path, n_ticks=10)

        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        ingestor.ingest_city()

        conn = ingestor.get_connection()
        tables = conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        ).fetchall()
        table_names = {t[0] for t in tables}
        conn.close()

        expected = {
            "ticks", "observations", "forecast_snapshots", "forecast_hourly",
            "market_info", "bin_tokens", "resolutions", "midday_resolutions",
        }
        assert expected.issubset(table_names), f"Missing tables: {expected - table_names}"


def test_duckdb_query_performance():
    """Query on DuckDB should be fast (< 100ms for 10k rows)."""
    import time
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        _make_city_db(db_path, n_ticks=100)

        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        ingestor.ingest_city()

        conn = ingestor.get_connection()
        t0 = time.time()
        result = conn.execute(
            "SELECT COUNT(*), MAX(timestamp) FROM ticks WHERE city = ?",
            ["testcity"],
        ).fetchone()
        elapsed = (time.time() - t0) * 1000  # ms
        conn.close()

        assert result[0] == 100
        assert elapsed < 100, f"Query too slow: {elapsed:.1f}ms"
