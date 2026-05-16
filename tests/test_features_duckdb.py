"""Tests for CityFeatureEngine (Phase 2: DuckDB SQL-based feature engine)."""

import json
import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from dashbox_ml.aligner.core import Aligner
from dashbox_ml.features.city_engine import CityFeatureEngine
from dashbox_ml.features.factory import FeatureFactory
from dashbox_ml.ingestion.duckdb_adapter import DuckDBIngestor


def _make_rich_city_db(db_path: Path, n_ticks: int = 100) -> None:
    """Create a synthetic city SQLite DB with varied timestamps for rolling tests."""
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

    base_ts = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    target_date = "2024-01-02"

    # Insert ticks: spread over 3 hours, 2-minute intervals, 3 bins
    bins = [10.0, 15.0, 20.0]
    for i in range(n_ticks):
        ts = (base_ts + timedelta(minutes=i * 2)).isoformat().replace("+00:00", "")
        bin_val = bins[i % len(bins)]
        token_id = f"token_{int(bin_val)}"
        best_bid = 0.30 + (i % 10) * 0.01
        best_ask = best_bid + 0.02
        cursor.execute(
            "INSERT INTO ticks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (i, ts, token_id, bin_val, "YES", best_bid, best_ask, 200, 200, "{}", "{}"),
        )

    # Insert observations: every 15 minutes
    for i in range(n_ticks // 5):
        ts = (base_ts + timedelta(minutes=i * 15)).isoformat().replace("+00:00", "")
        # obs_valid_time left NULL for parity tests (exercises backward-compat
        # fallback to obs_time). The dedupe-oracle test uses its own data.
        cursor.execute(
            "INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (i, ts, None, 20.0 + i * 0.1, 60.0, 10.0, 19.0, "api", 30.0, 200.0, 0.0, 1013.0),
        )

    # Insert forecast_snapshots: 3 snapshots over the period
    for i in range(3):
        ts = (base_ts + timedelta(hours=i)).isoformat().replace("+00:00", "")
        cursor.execute(
            "INSERT INTO forecast_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (i, ts, target_date, 25.0 + i * 0.5, 26.0 + i * 0.3, 24.5 + i * 0.2, 14, 2, 24, 0, float(i), None),
        )

    # Insert forecast_hourly for each snapshot
    for snapshot_id in range(3):
        for h in range(24):
            cursor.execute(
                "INSERT INTO forecast_hourly VALUES (?, ?, ?, ?, ?)",
                (snapshot_id, h,
                 20.0 + h * 0.1, 21.0 + h * 0.1, 19.5 + h * 0.1),
            )

    # Insert market_info
    cursor.execute(
        "INSERT INTO market_info VALUES (?, ?, ?, ?, ?)",
        ("cond_1", "daily", target_date, 24,
         base_ts.isoformat().replace("+00:00", "")),
    )

    # Insert bin_tokens for each bin
    for bin_val in bins:
        cursor.execute(
            "INSERT INTO bin_tokens VALUES (?, ?, ?, ?)",
            ("cond_1", bin_val, f"token_{int(bin_val)}", f"notoken_{int(bin_val)}"),
        )

    # Insert resolutions
    cursor.execute(
        "INSERT INTO resolutions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (1, "daily", target_date, 15.0, 25.0,
         (base_ts + timedelta(days=1)).isoformat().replace("+00:00", ""),
         0, 0.0, 0, 0, 0),
    )

    conn.commit()
    conn.close()


def test_city_engine_schema_and_smoke():
    """CityFeatureEngine should produce expected columns without crashing."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        cache_dir = Path(tmpdir) / "features"
        registry_dir = Path(tmpdir) / "registry"

        _make_rich_city_db(db_path, n_ticks=50)
        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        ingestor.ingest_city()

        engine = CityFeatureEngine(
            city="testcity",
            duckdb_path=duckdb_dir / "testcity.duckdb",
            cache_dir=cache_dir,
            registry_dir=registry_dir,
        )
        n = engine.run()
        assert n > 0, "Expected some rows to be written"

        df = engine.get_cached_df()
        assert not df.empty

        # Core feature columns should exist
        expected_features = [
            "mid_price",
            "spread",
            "spread_pct",
            "depth_imbalance",
            "book_imbalance",
            "price_velocity_1h",
            "price_volatility_1h",
            "price_mean_1h",
            "dew_point_delta",
            "heat_budget_proxy",
            "fc_consensus",
            "fc_disagreement",
            "delta_obs_fc",
            "delta_fc_bin",
            "hour_sin",
            "hour_cos",
            "day_of_week",
            "hours_to_resolve",
            "bin_normalized",
            "bin_dist_consensus",
            "price_vs_fc",
            "obs_vel_x_price_vel",
        ]
        for col in expected_features:
            assert col in df.columns, f"Missing feature column: {col}"

        # Timestamp should be parsed
        assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])


def test_city_engine_vs_feature_factory_oracle():
    """CityFeatureEngine output should match FeatureFactory on same base data."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        cache_dir = Path(tmpdir) / "features"
        registry_dir = Path(tmpdir) / "registry"

        _make_rich_city_db(db_path, n_ticks=100)

        # --- Old path: Aligner + FeatureFactory ---
        aligner = Aligner(raw_data_path=str(db_path.parent))
        aligned = aligner.process_city(db_path)
        assert aligned is not None and not aligned.empty
        old_features = FeatureFactory().transform(aligned)

        # --- New path: Ingest → CityFeatureEngine ---
        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        ingestor.ingest_city()

        engine = CityFeatureEngine(
            city="testcity",
            duckdb_path=duckdb_dir / "testcity.duckdb",
            cache_dir=cache_dir,
            registry_dir=registry_dir,
        )
        engine.run()
        new_features = engine.get_cached_df()

        # Row counts should match (both apply same filters; backward compat
        # via NULL obs_valid_time skips dedupe in parity test data)
        assert len(old_features) == len(new_features), (
            f"Row count mismatch: old={len(old_features)}, new={len(new_features)}"
        )

        # Compare feature columns (ignore label columns and identifiers)
        # NOTE: fc_hourly_* are excluded because the old aligner has a latent
        # bug where it renames ticks.id to fc_snapshot_id instead of using
        # forecast_snapshots.id. The new DuckDB engine uses the correct
        # snapshot_id, producing correct fc_hourly_* values.
        ignore_cols = {
            "winning_bin",
            "actual_temp_c",
            "resolved_actual_temp_c",
            "city",
            "market_type",
            "target_date",
            "token_id",
            "condition_id",
            "side",
            "id",
            "id_obs",
            "id_fc",
            "id_res",
            "fc_snapshot_id",
            "fc_time",
            "obs_time",
            "obs_valid_time",
            "tick_hour",
            "fc_hourly_ecmwf",
            "fc_hourly_gfs",
            "fc_hourly_icon",
        }

        common_cols = [
            c for c in old_features.columns
            if c in new_features.columns and c not in ignore_cols
        ]

        # Sort both by timestamp and bin for row-by-row comparison
        old_sorted = old_features.sort_values(["timestamp", "bin"]).reset_index(drop=True)
        new_sorted = new_features.sort_values(["timestamp", "bin"]).reset_index(drop=True)

        for col in common_cols:
            old_vals = old_sorted[col]
            new_vals = new_sorted[col]

            if pd.api.types.is_numeric_dtype(old_vals):
                # Use allclose for floats, exact for ints
                if old_vals.dtype == "int64" or old_vals.dtype == "int32":
                    assert (old_vals.fillna(-999) == new_vals.fillna(-999)).all(), (
                        f"Column {col} mismatch (int)"
                    )
                else:
                    diff = (old_vals.fillna(0) - new_vals.fillna(0)).abs()
                    max_diff = diff.max()
                    assert max_diff < 1e-9, (
                        f"Column {col} max_diff={max_diff} > 1e-9"
                    )
            else:
                # Non-numeric: compare as string
                assert (
                    old_vals.astype(str).fillna("NULL")
                    == new_vals.astype(str).fillna("NULL")
                ).all(), f"Column {col} mismatch (non-numeric)"


def test_city_engine_incremental_correctness():
    """Incremental recompute should match full recompute.

    Uses n_ticks=500 (1000 min ~ 16.7h) so the dataset exceeds the 12h query
    window and truly exercises the incremental boundary.
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        cache_dir = Path(tmpdir) / "features"
        registry_dir = Path(tmpdir) / "registry"

        # 500 ticks @ 2-min = 1000 min = ~16.7h (> 12h query window)
        _make_rich_city_db(db_path, n_ticks=500)
        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        ingestor.ingest_city()

        # Full compute
        engine = CityFeatureEngine(
            city="testcity",
            duckdb_path=duckdb_dir / "testcity.duckdb",
            cache_dir=cache_dir,
            registry_dir=registry_dir,
        )
        n_full = engine.run()
        assert n_full > 0
        full_df = engine.get_cached_df().copy()

        # Add 50 more ticks (100 min more)
        conn = sqlite3.connect(str(db_path))
        base_ts = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        for i in range(500, 550):
            ts = (base_ts + timedelta(minutes=i * 2)).isoformat().replace("+00:00", "")
            bin_val = [10.0, 15.0, 20.0][i % 3]
            best_bid = 0.30 + (i % 10) * 0.01
            best_ask = best_bid + 0.02
            conn.execute(
                "INSERT INTO ticks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (i, ts, f"token_{int(bin_val)}", bin_val, "YES",
                 best_bid, best_ask, 200, 200, "{}", "{}"),
            )
        conn.commit()
        conn.close()

        # Re-ingest (incremental)
        ingestor2 = DuckDBIngestor("testcity", db_path, duckdb_dir)
        ingestor2.ingest_city()

        # Incremental feature compute
        n_incr = engine.run()
        assert n_incr > 0, "Expected some new rows from incremental run"
        incremental_df = engine.get_cached_df().copy()

        # Full recompute for comparison
        engine_full = CityFeatureEngine(
            city="testcity",
            duckdb_path=duckdb_dir / "testcity.duckdb",
            cache_dir=Path(tmpdir) / "features_full",
            registry_dir=Path(tmpdir) / "registry_full",
        )
        engine_full.run(force_full=True)
        full_recompute_df = engine_full.get_cached_df().copy()

        # Row counts should match
        assert len(incremental_df) == len(full_recompute_df), (
            f"Incremental row count mismatch: {len(incremental_df)} vs {len(full_recompute_df)}"
        )

        # Compare all numeric columns
        common_cols = [c for c in incremental_df.columns if c in full_recompute_df.columns]
        incremental_sorted = incremental_df.sort_values(["timestamp", "bin"]).reset_index(drop=True)
        full_sorted = full_recompute_df.sort_values(["timestamp", "bin"]).reset_index(drop=True)

        for col in common_cols:
            if pd.api.types.is_numeric_dtype(incremental_sorted[col]):
                diff = (
                    incremental_sorted[col].fillna(0) - full_sorted[col].fillna(0)
                ).abs()
                max_diff = diff.max()
                assert max_diff < 1e-9, (
                    f"Incremental mismatch in {col}: max_diff={max_diff}"
                )


def test_city_engine_idempotent():
    """Running twice with no new data should produce identical cache."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        cache_dir = Path(tmpdir) / "features"
        registry_dir = Path(tmpdir) / "registry"

        _make_rich_city_db(db_path, n_ticks=50)
        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        ingestor.ingest_city()

        engine = CityFeatureEngine(
            city="testcity",
            duckdb_path=duckdb_dir / "testcity.duckdb",
            cache_dir=cache_dir,
            registry_dir=registry_dir,
        )
        n1 = engine.run()
        assert n1 > 0

        n2 = engine.run()
        assert n2 == 0, f"Expected 0 new rows on re-run, got {n2}"

        df1 = pd.read_parquet(engine.cache_path)
        # Re-run should not change the cache
        n3 = engine.run()
        assert n3 == 0
        df2 = pd.read_parquet(engine.cache_path)
        pd.testing.assert_frame_equal(df1, df2)


def test_obs_valid_time_lag_and_dedupe_oracle():
    """Oracle: obs_lag_minutes must use obs_valid_time, and dedupe must drop stale duplicates.

    Scenario (Open-Meteo 15-min interval):
      - obs_valid_time=05:00 → 3 ticks at 05:00, 05:10, 05:20 (same interval, stale)
      - obs_valid_time=05:30 → 1 tick at 05:35 (new interval)
    Expected:
      - lag for 05:00 tick = 0 min
      - lag for 05:10 tick = 10 min (not 0)
      - lag for 05:35 tick = 5 min
      - dedupe keeps first per (obs_valid_time, bin), drops 05:10 and 05:20 duplicates
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        cache_dir = Path(tmpdir) / "features"
        registry_dir = Path(tmpdir) / "registry"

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

        base = datetime(2024, 1, 1, 5, 0, 0, tzinfo=timezone.utc)

        # Ticks: 3 at bin=15.0 with same obs_valid_time (stale), 1 at bin=15.0 with new obs_valid_time
        ticks = [
            (0, (base + timedelta(minutes=0)).isoformat().replace("+00:00", ""), "token_15", 15.0, "YES", 0.30, 0.32, 100, 100, "{}", "{}"),
            (1, (base + timedelta(minutes=10)).isoformat().replace("+00:00", ""), "token_15", 15.0, "YES", 0.31, 0.33, 100, 100, "{}", "{}"),
            (2, (base + timedelta(minutes=20)).isoformat().replace("+00:00", ""), "token_15", 15.0, "YES", 0.32, 0.34, 100, 100, "{}", "{}"),
            (3, (base + timedelta(minutes=35)).isoformat().replace("+00:00", ""), "token_15", 15.0, "YES", 0.33, 0.35, 100, 100, "{}", "{}"),
        ]
        for t in ticks:
            cursor.execute(
                "INSERT INTO ticks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", t,
            )

        # Observations: 2 rows with different obs_valid_time
        valid_0500 = base.isoformat().replace("+00:00", "")
        valid_0530 = (base + timedelta(minutes=30)).isoformat().replace("+00:00", "")
        cursor.execute(
            "INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (0, valid_0500, valid_0500, 7.6, 60.0, 10.0, 7.0, "open-meteo", 30.0, 200.0, 0.0, 1013.0),
        )
        cursor.execute(
            "INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (1, valid_0530, valid_0530, 7.5, 60.0, 10.0, 7.0, "open-meteo", 30.0, 200.0, 0.0, 1013.0),
        )

        # Forecast snapshot
        cursor.execute(
            "INSERT INTO forecast_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (0, valid_0500, "2024-01-02", 25.0, 26.0, 24.5, 14, 2, 24, 0, 1.5, "hashA"),
        )
        for h in range(24):
            cursor.execute(
                "INSERT INTO forecast_hourly VALUES (?, ?, ?, ?, ?)",
                (0, h, 20.0 + h * 0.1, 21.0 + h * 0.1, 19.5 + h * 0.1),
            )

        cursor.execute(
            "INSERT INTO market_info VALUES (?, ?, ?, ?, ?)",
            ("cond_1", "HIGH", "2024-01-02", 24, valid_0500),
        )
        cursor.execute(
            "INSERT INTO bin_tokens VALUES (?, ?, ?, ?)",
            ("cond_1", 15.0, "token_15", "notoken_15"),
        )
        cursor.execute(
            "INSERT INTO resolutions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (1, "HIGH", "2024-01-02", 15.0, 25.0, valid_0500, 0, 0.0, 4, 2, 0),
        )

        conn.commit()
        conn.close()

        # Ingest and run feature engine
        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        ingestor.ingest_city()

        engine = CityFeatureEngine(
            city="testcity",
            duckdb_path=duckdb_dir / "testcity.duckdb",
            cache_dir=cache_dir,
            registry_dir=registry_dir,
        )
        n = engine.run()
        df = engine.get_cached_df()

        # Assertions
        assert "obs_lag_minutes" in df.columns
        assert "obs_valid_time" in df.columns

        # Sort by timestamp for deterministic checks
        df = df.sort_values("timestamp").reset_index(drop=True)

        # All 4 ticks must be present (NO dedupe — C-1 fix)
        assert len(df) == 4, (
            f"Expected 4 rows (no dedupe), got {len(df)}"
        )

        # Tick 1 (05:00): lag should be 0 (fresh)
        assert df.loc[0, "obs_lag_minutes"] == 0.0, (
            f"Expected lag=0 for fresh tick, got {df.loc[0, 'obs_lag_minutes']}"
        )

        # Tick 2 (05:10): lag should be 10 min (stale, same obs_valid_time)
        assert df.loc[1, "obs_lag_minutes"] == 10.0, (
            f"Expected lag=10 for stale tick, got {df.loc[1, 'obs_lag_minutes']}"
        )

        # Tick 3 (05:20): lag should be 20 min (stale, same obs_valid_time)
        assert df.loc[2, "obs_lag_minutes"] == 20.0, (
            f"Expected lag=20 for stale tick, got {df.loc[2, 'obs_lag_minutes']}"
        )

        # Tick 4 (05:35): lag should be 5 min (35 - 30)
        assert df.loc[3, "obs_lag_minutes"] == 5.0, (
            f"Expected lag=5 for 05:35 tick, got {df.loc[3, 'obs_lag_minutes']}"
        )



def test_ingestion_into_preexisting_duckdb_schema():
    """CRITICAL-2: Ingesting into a DuckDB created BEFORE obs_valid_time existed
    must not crash. The _ensure_schema migration should add the column."""
    import duckdb
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        duckdb_dir.mkdir(parents=True, exist_ok=True)
        duckdb_path = duckdb_dir / "testcity.duckdb"

        # Create a DuckDB with the OLD schema (no obs_valid_time)
        # Must match the full old schema so _query_aligned SELECT works.
        conn = duckdb.connect(str(duckdb_path))
        conn.execute("""
            CREATE TABLE observations (
                city VARCHAR,
                id BIGINT,
                timestamp TIMESTAMPTZ,
                temp_c DOUBLE,
                humidity DOUBLE,
                wind_kph DOUBLE,
                apparent_temp_c DOUBLE,
                source VARCHAR,
                cloudcover_pct DOUBLE,
                shortwave_radiation DOUBLE,
                precipitation_mm DOUBLE,
                pressure_msl DOUBLE,
                PRIMARY KEY (city, timestamp)
            )
        """)
        conn.execute("""
            CREATE TABLE ticks (
                city VARCHAR,
                id BIGINT,
                timestamp TIMESTAMPTZ,
                token_id VARCHAR,
                bin DOUBLE,
                side VARCHAR,
                best_bid DOUBLE,
                best_ask DOUBLE,
                bid_depth BIGINT,
                ask_depth BIGINT,
                PRIMARY KEY (city, timestamp, token_id)
            )
        """)
        conn.close()

        # Create minimal SQLite
        sqlite_conn = sqlite3.connect(str(db_path))
        sqlite_conn.execute("""
            CREATE TABLE ticks (
                id INTEGER PRIMARY KEY, timestamp TEXT, token_id TEXT, bin REAL,
                side TEXT, best_bid REAL, best_ask REAL, bid_depth INTEGER,
                ask_depth INTEGER, bids_json TEXT, asks_json TEXT
            )
        """)
        sqlite_conn.execute("""
            CREATE TABLE observations (
                id INTEGER PRIMARY KEY, timestamp TEXT, obs_valid_time TEXT,
                temp_c REAL, humidity REAL, wind_kph REAL, apparent_temp_c REAL,
                source TEXT, cloudcover_pct REAL, shortwave_radiation REAL,
                precipitation_mm REAL, pressure_msl REAL
            )
        """)
        sqlite_conn.execute("""
            CREATE TABLE forecast_snapshots (
                id INTEGER PRIMARY KEY, fetched_at TEXT, target_date TEXT,
                ecmwf_peak REAL, gfs_peak REAL, icon_peak REAL, peak_hour INTEGER,
                low_peak_hour INTEGER, hourly_count INTEGER, run_hour INTEGER,
                age_hours REAL, forecast_content_hash TEXT
            )
        """)
        sqlite_conn.execute("""
            CREATE TABLE forecast_hourly (
                snapshot_id INTEGER, hour INTEGER, ecmwf_temp REAL,
                gfs_temp REAL, icon_temp REAL, PRIMARY KEY (snapshot_id, hour)
            )
        """)
        sqlite_conn.execute("""
            CREATE TABLE market_info (
                condition_id TEXT PRIMARY KEY, market_type TEXT, target_date TEXT,
                total_bins INTEGER, discovered_at TEXT
            )
        """)
        sqlite_conn.execute("""
            CREATE TABLE bin_tokens (
                condition_id TEXT, bin REAL, token_id_yes TEXT, token_id_no TEXT,
                PRIMARY KEY (condition_id, bin)
            )
        """)
        sqlite_conn.execute("""
            CREATE TABLE resolutions (
                id INTEGER PRIMARY KEY, market_type TEXT, target_date TEXT,
                winning_bin REAL, actual_temp_c REAL, resolved_at TEXT,
                best_forecast_snapshot_id INTEGER, best_forecast_error REAL,
                total_ticks INTEGER, total_observations INTEGER,
                edge_events_detected INTEGER
            )
        """)
        sqlite_conn.execute("""
            CREATE TABLE midday_resolutions (
                id INTEGER PRIMARY KEY, market_type TEXT, target_date TEXT,
                bin REAL, outcome REAL, resolved_at TEXT
            )
        """)

        ts = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc).isoformat().replace("+00:00", "")
        sqlite_conn.execute(
            "INSERT INTO ticks VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (1, ts, "tok1", 15.0, "YES", 0.3, 0.32, 100, 100, "{}", "{}"),
        )
        sqlite_conn.execute(
            "INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (1, ts, ts, 20.0, 60.0, 10.0, 19.0, "api", 30.0, 200.0, 0.0, 1013.0),
        )
        sqlite_conn.execute(
            "INSERT INTO forecast_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (1, ts, "2024-01-02", 25.0, 26.0, 24.5, 14, 2, 24, 0, 1.5, None),
        )
        sqlite_conn.execute(
            "INSERT INTO market_info VALUES (?,?,?,?,?)",
            ("cond_1", "HIGH", "2024-01-02", 24, ts),
        )
        sqlite_conn.execute(
            "INSERT INTO bin_tokens VALUES (?,?,?,?)",
            ("cond_1", 15.0, "tok1", "ntok1"),
        )
        sqlite_conn.execute(
            "INSERT INTO resolutions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (1, "HIGH", "2024-01-02", 15.0, 25.0, ts, 1, 0.2, 1, 1, 0),
        )
        sqlite_conn.commit()
        sqlite_conn.close()

        # Ingestor should migrate the old DuckDB schema automatically
        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        ingestor.ingest_city()

        # Verify column now exists
        conn = duckdb.connect(str(duckdb_path))
        cols = conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'observations'"
        ).fetchall()
        conn.close()
        col_names = [c[0] for c in cols]
        assert "obs_valid_time" in col_names, (
            f"obs_valid_time not migrated into old DuckDB. Columns: {col_names}"
        )

        # CityFeatureEngine._query_aligned must not crash
        engine = CityFeatureEngine(
            city="testcity",
            duckdb_path=duckdb_path,
            cache_dir=Path(tmpdir) / "features",
            registry_dir=Path(tmpdir) / "registry",
        )
        n = engine.run()
        assert n > 0, "Expected rows written after migration"


def test_obs_lag_rowwise_coalesce():
    """MEDIUM-2: Rows with NULL obs_valid_time must fall back to obs_time row-wise."""
    import duckdb
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        cache_dir = Path(tmpdir) / "features"
        registry_dir = Path(tmpdir) / "registry"

        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE ticks (
                id INTEGER PRIMARY KEY, timestamp TEXT, token_id TEXT, bin REAL,
                side TEXT, best_bid REAL, best_ask REAL, bid_depth INTEGER,
                ask_depth INTEGER, bids_json TEXT, asks_json TEXT
            )
        """)
        cursor.execute("""
            CREATE TABLE observations (
                id INTEGER PRIMARY KEY, timestamp TEXT, obs_valid_time TEXT,
                temp_c REAL, humidity REAL, wind_kph REAL, apparent_temp_c REAL,
                source TEXT, cloudcover_pct REAL, shortwave_radiation REAL,
                precipitation_mm REAL, pressure_msl REAL
            )
        """)
        cursor.execute("""
            CREATE TABLE forecast_snapshots (
                id INTEGER PRIMARY KEY, fetched_at TEXT, target_date TEXT,
                ecmwf_peak REAL, gfs_peak REAL, icon_peak REAL, peak_hour INTEGER,
                low_peak_hour INTEGER, hourly_count INTEGER, run_hour INTEGER,
                age_hours REAL, forecast_content_hash TEXT
            )
        """)
        cursor.execute("""
            CREATE TABLE forecast_hourly (
                snapshot_id INTEGER, hour INTEGER, ecmwf_temp REAL,
                gfs_temp REAL, icon_temp REAL, PRIMARY KEY (snapshot_id, hour)
            )
        """)
        cursor.execute("""
            CREATE TABLE market_info (
                condition_id TEXT PRIMARY KEY, market_type TEXT, target_date TEXT,
                total_bins INTEGER, discovered_at TEXT
            )
        """)
        cursor.execute("""
            CREATE TABLE bin_tokens (
                condition_id TEXT, bin REAL, token_id_yes TEXT, token_id_no TEXT,
                PRIMARY KEY (condition_id, bin)
            )
        """)
        cursor.execute("""
            CREATE TABLE resolutions (
                id INTEGER PRIMARY KEY, market_type TEXT, target_date TEXT,
                winning_bin REAL, actual_temp_c REAL, resolved_at TEXT,
                best_forecast_snapshot_id INTEGER, best_forecast_error REAL,
                total_ticks INTEGER, total_observations INTEGER,
                edge_events_detected INTEGER
            )
        """)
        cursor.execute("""
            CREATE TABLE midday_resolutions (
                id INTEGER PRIMARY KEY, market_type TEXT, target_date TEXT,
                bin REAL, outcome REAL, resolved_at TEXT
            )
        """)

        base = datetime(2024, 1, 1, 5, 0, 0, tzinfo=timezone.utc)
        ts1 = base.isoformat().replace("+00:00", "")
        ts2 = (base + timedelta(minutes=10)).isoformat().replace("+00:00", "")

        # Tick 1 at 05:00, Tick 2 at 05:10
        cursor.execute(
            "INSERT INTO ticks VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (0, ts1, "tok1", 15.0, "YES", 0.3, 0.32, 100, 100, "{}", "{}"),
        )
        cursor.execute(
            "INSERT INTO ticks VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (1, ts2, "tok1", 15.0, "YES", 0.31, 0.33, 100, 100, "{}", "{}"),
        )

        # Observation 1: WITH obs_valid_time (05:00 → lag 0)
        cursor.execute(
            "INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (0, ts1, ts1, 7.6, 60.0, 10.0, 7.0, "open-meteo", 30.0, 200.0, 0.0, 1013.0),
        )
        # Observation 2: WITHOUT obs_valid_time (NULL → should fall back to obs_time = 05:00)
        cursor.execute(
            "INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (1, ts1, None, 7.5, 60.0, 10.0, 7.0, "open-meteo", 30.0, 200.0, 0.0, 1013.0),
        )

        cursor.execute(
            "INSERT INTO forecast_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (0, ts1, "2024-01-02", 25.0, 26.0, 24.5, 14, 2, 24, 0, 1.5, None),
        )
        cursor.execute(
            "INSERT INTO market_info VALUES (?,?,?,?,?)",
            ("cond_1", "HIGH", "2024-01-02", 24, ts1),
        )
        cursor.execute(
            "INSERT INTO bin_tokens VALUES (?,?,?,?)",
            ("cond_1", 15.0, "tok1", "ntok1"),
        )
        cursor.execute(
            "INSERT INTO resolutions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (1, "HIGH", "2024-01-02", 15.0, 25.0, ts1, 0, 0.0, 2, 2, 0),
        )

        conn.commit()
        conn.close()

        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        ingestor.ingest_city()

        engine = CityFeatureEngine(
            city="testcity",
            duckdb_path=duckdb_dir / "testcity.duckdb",
            cache_dir=cache_dir,
            registry_dir=registry_dir,
        )
        n = engine.run()
        df = engine.get_cached_df()

        # Both rows must have finite obs_lag_minutes (not NaN)
        assert df["obs_lag_minutes"].notna().all(), (
            f"obs_lag_minutes contains NaN: {df['obs_lag_minutes'].tolist()}"
        )
        # Tick at 05:00: lag 0; tick at 05:10: lag 10 (fallback to obs_time)
        lags = sorted(df["obs_lag_minutes"].tolist())
        assert lags[0] == 0.0, f"Expected lag 0, got {lags}"
        assert lags[1] == 10.0, f"Expected lag 10, got {lags}"


def test_fc_issue_time_oracle():
    """Oracle: 3 fetches with identical content → same fc_issue_time; lag rises monotonically.

    Snapshot 0 (t=0h, hash="A") → issue_time = 0h
    Snapshot 1 (t=3h, hash="A") → issue_time = 0h  (same content)
    Snapshot 2 (t=6h, hash="A") → issue_time = 0h  (same content)
    Snapshot 3 (t=9h, hash="B") → issue_time = 9h  (new content)

    Ticks at 1h, 4h, 7h, 10h → lags = 1h, 4h, 7h, 1h (monoton for same hash).
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        cache_dir = Path(tmpdir) / "features"
        registry_dir = Path(tmpdir) / "registry"

        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        for ddl in [
            """CREATE TABLE ticks (id INTEGER PRIMARY KEY, timestamp TEXT, token_id TEXT,
               bin REAL, side TEXT, best_bid REAL, best_ask REAL, bid_depth INTEGER,
               ask_depth INTEGER, bids_json TEXT, asks_json TEXT)""",
            """CREATE TABLE observations (id INTEGER PRIMARY KEY, timestamp TEXT,
               obs_valid_time TEXT, temp_c REAL, humidity REAL, wind_kph REAL,
               apparent_temp_c REAL, source TEXT, cloudcover_pct REAL,
               shortwave_radiation REAL, precipitation_mm REAL, pressure_msl REAL)""",
            """CREATE TABLE forecast_snapshots (
               id INTEGER PRIMARY KEY, fetched_at TEXT, target_date TEXT,
               ecmwf_peak REAL, gfs_peak REAL, icon_peak REAL, peak_hour INTEGER,
               low_peak_hour INTEGER, hourly_count INTEGER, run_hour INTEGER,
               age_hours REAL, forecast_content_hash TEXT)""",
            """CREATE TABLE forecast_hourly (
               snapshot_id INTEGER, hour INTEGER, ecmwf_temp REAL,
               gfs_temp REAL, icon_temp REAL, PRIMARY KEY (snapshot_id, hour))""",
            """CREATE TABLE market_info (
               condition_id TEXT PRIMARY KEY, market_type TEXT, target_date TEXT,
               total_bins INTEGER, discovered_at TEXT)""",
            """CREATE TABLE bin_tokens (
               condition_id TEXT, bin REAL, token_id_yes TEXT, token_id_no TEXT,
               PRIMARY KEY (condition_id, bin))""",
            """CREATE TABLE resolutions (
               id INTEGER PRIMARY KEY, market_type TEXT, target_date TEXT,
               winning_bin REAL, actual_temp_c REAL, resolved_at TEXT,
               best_forecast_snapshot_id INTEGER, best_forecast_error REAL,
               total_ticks INTEGER, total_observations INTEGER,
               edge_events_detected INTEGER)""",
        ]:
            cursor.execute(ddl)

        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

        # 4 ticks
        for i, offset in enumerate([1, 4, 7, 10]):
            ts = (base + timedelta(hours=offset)).isoformat().replace("+00:00", "")
            cursor.execute(
                "INSERT INTO ticks VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (i, ts, "tok1", 15.0, "YES", 0.3 + i * 0.01, 0.32 + i * 0.01, 100, 100, "{}", "{}"),
            )

        # 1 observation (needed for ASOF join)
        obs_ts = base.isoformat().replace("+00:00", "")
        cursor.execute(
            "INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (0, obs_ts, obs_ts, 20.0, 60.0, 10.0, 19.0, "api", 30.0, 200.0, 0.0, 1013.0),
        )

        # 4 snapshots: 3 identical hash, 1 different
        for i, (offset, hsh) in enumerate([(0, "hashA"), (3, "hashA"), (6, "hashA"), (9, "hashB")]):
            ts = (base + timedelta(hours=offset)).isoformat().replace("+00:00", "")
            cursor.execute(
                "INSERT INTO forecast_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (i, ts, "2024-01-02", 25.0 + i, 26.0, 24.5, 14, 2, 24, 0, 0.0, hsh),
            )
            for h in range(24):
                cursor.execute(
                    "INSERT INTO forecast_hourly VALUES (?,?,?,?,?)",
                    (i, h, 20.0 + h * 0.1 + i, 21.0 + h * 0.1, 19.5 + h * 0.1),
                )

        cursor.execute(
            "INSERT INTO market_info VALUES (?,?,?,?,?)",
            ("cond_1", "HIGH", "2024-01-02", 24, obs_ts),
        )
        cursor.execute(
            "INSERT INTO bin_tokens VALUES (?,?,?,?)",
            ("cond_1", 15.0, "tok1", "ntok1"),
        )
        cursor.execute(
            "INSERT INTO resolutions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (1, "HIGH", "2024-01-02", 15.0, 25.0, obs_ts, 0, 0.0, 4, 1, 0),
        )

        conn.commit()
        conn.close()

        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        ingestor.ingest_city()

        engine = CityFeatureEngine(
            city="testcity",
            duckdb_path=duckdb_dir / "testcity.duckdb",
            cache_dir=cache_dir,
            registry_dir=registry_dir,
        )
        n = engine.run()
        df = engine.get_cached_df()

        assert "fc_issue_time" in df.columns
        assert "fc_lag_hours" in df.columns
        assert "fc_content_age_hours" in df.columns

        df = df.sort_values("timestamp").reset_index(drop=True)

        # Row count must NOT drop (guard against dedupe)
        assert len(df) == 4, f"Expected 4 rows, got {len(df)}"

        # Issue time for snapshots 0,1,2 (same hash) = snapshot 0 fetched_at
        issue_a = df["fc_issue_time"].iloc[0]
        assert issue_a == pd.Timestamp("2024-01-01 00:00:00+0000"), f"issue A wrong: {issue_a}"
        assert df["fc_issue_time"].iloc[1] == issue_a
        assert df["fc_issue_time"].iloc[2] == issue_a

        # Issue time for snapshot 3 (new hash) = its own fetched_at
        issue_b = df["fc_issue_time"].iloc[3]
        assert issue_b == pd.Timestamp("2024-01-01 09:00:00+0000"), f"issue B wrong: {issue_b}"

        # Lags: 1h, 4h, 7h, 1h (monoton for same hash, resets for new hash)
        lags = df["fc_lag_hours"].tolist()
        assert lags[0] == 1.0, f"Expected lag 1, got {lags}"
        assert lags[1] == 4.0, f"Expected lag 4, got {lags}"
        assert lags[2] == 7.0, f"Expected lag 7, got {lags}"
        assert lags[3] == 1.0, f"Expected lag 1 (new hash), got {lags}"


def test_fc_preexisting_duckdb_migration():
    """CRITICAL-2 analog: ingest into old DuckDB schema (no forecast_content_hash)."""
    import duckdb
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        duckdb_dir.mkdir(parents=True, exist_ok=True)
        duckdb_path = duckdb_dir / "testcity.duckdb"

        # Build a full schema via _ensure_schema, then drop the new column
        # to simulate a pre-existing DB.
        from dashbox_ml.ingestion.duckdb_adapter import DuckDBIngestor
        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        conn = ingestor._get_duckdb_connection()
        ingestor._ensure_schema(conn)
        conn.execute("ALTER TABLE forecast_snapshots DROP COLUMN forecast_content_hash")
        conn.close()

        sqlite_conn = sqlite3.connect(str(db_path))
        for ddl in [
            "CREATE TABLE ticks (id INTEGER PRIMARY KEY, timestamp TEXT, token_id TEXT, bin REAL, side TEXT, best_bid REAL, best_ask REAL, bid_depth INTEGER, ask_depth INTEGER, bids_json TEXT, asks_json TEXT)",
            "CREATE TABLE observations (id INTEGER PRIMARY KEY, timestamp TEXT, obs_valid_time TEXT, temp_c REAL, humidity REAL, wind_kph REAL, apparent_temp_c REAL, source TEXT, cloudcover_pct REAL, shortwave_radiation REAL, precipitation_mm REAL, pressure_msl REAL)",
            "CREATE TABLE forecast_snapshots (id INTEGER PRIMARY KEY, fetched_at TEXT, target_date TEXT, ecmwf_peak REAL, gfs_peak REAL, icon_peak REAL, peak_hour INTEGER, low_peak_hour INTEGER, hourly_count INTEGER, run_hour INTEGER, age_hours REAL, forecast_content_hash TEXT)",
            "CREATE TABLE forecast_hourly (snapshot_id INTEGER, hour INTEGER, ecmwf_temp REAL, gfs_temp REAL, icon_temp REAL, PRIMARY KEY (snapshot_id, hour))",
            "CREATE TABLE market_info (condition_id TEXT PRIMARY KEY, market_type TEXT, target_date TEXT, total_bins INTEGER, discovered_at TEXT)",
            "CREATE TABLE bin_tokens (condition_id TEXT, bin REAL, token_id_yes TEXT, token_id_no TEXT, PRIMARY KEY (condition_id, bin))",
            "CREATE TABLE resolutions (id INTEGER PRIMARY KEY, market_type TEXT, target_date TEXT, winning_bin REAL, actual_temp_c REAL, resolved_at TEXT, best_forecast_snapshot_id INTEGER, best_forecast_error REAL, total_ticks INTEGER, total_observations INTEGER, edge_events_detected INTEGER)",
        ]:
            sqlite_conn.execute(ddl)

        ts = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc).isoformat().replace("+00:00", "")
        sqlite_conn.execute("INSERT INTO ticks VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (1, ts, "tok1", 15.0, "YES", 0.3, 0.32, 100, 100, "{}", "{}"))
        sqlite_conn.execute("INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (1, ts, ts, 20.0, 60.0, 10.0, 19.0, "api", 30.0, 200.0, 0.0, 1013.0))
        sqlite_conn.execute("INSERT INTO forecast_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (1, ts, "2024-01-02", 25.0, 26.0, 24.5, 14, 2, 24, 0, 0.0, "h1"))
        sqlite_conn.execute("INSERT INTO market_info VALUES (?,?,?,?,?)",
            ("cond_1", "HIGH", "2024-01-02", 24, ts))
        sqlite_conn.execute("INSERT INTO bin_tokens VALUES (?,?,?,?)",
            ("cond_1", 15.0, "tok1", "ntok1"))
        sqlite_conn.execute("INSERT INTO resolutions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (1, "HIGH", "2024-01-02", 15.0, 25.0, ts, 1, 0.2, 1, 1, 0))
        sqlite_conn.commit()
        sqlite_conn.close()

        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        ingestor.ingest_city()

        conn = duckdb.connect(str(duckdb_path))
        cols = conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'forecast_snapshots'"
        ).fetchall()
        conn.close()
        col_names = [c[0] for c in cols]
        assert "forecast_content_hash" in col_names, (
            f"forecast_content_hash not migrated. Columns: {col_names}"
        )

        engine = CityFeatureEngine(
            city="testcity",
            duckdb_path=duckdb_path,
            cache_dir=Path(tmpdir) / "features",
            registry_dir=Path(tmpdir) / "registry",
        )
        n = engine.run()
        assert n > 0, "Expected rows after migration"


def test_fc_lag_rowwise_coalesce():
    """MEDIUM-2 analog: rows with NULL forecast_content_hash fall back to fc_fetched_at."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        cache_dir = Path(tmpdir) / "features"
        registry_dir = Path(tmpdir) / "registry"

        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        for ddl in [
            """CREATE TABLE ticks (id INTEGER PRIMARY KEY, timestamp TEXT, token_id TEXT,
               bin REAL, side TEXT, best_bid REAL, best_ask REAL, bid_depth INTEGER,
               ask_depth INTEGER, bids_json TEXT, asks_json TEXT)""",
            """CREATE TABLE observations (id INTEGER PRIMARY KEY, timestamp TEXT,
               obs_valid_time TEXT, temp_c REAL, humidity REAL, wind_kph REAL,
               apparent_temp_c REAL, source TEXT, cloudcover_pct REAL,
               shortwave_radiation REAL, precipitation_mm REAL, pressure_msl REAL)""",
            """CREATE TABLE forecast_snapshots (
               id INTEGER PRIMARY KEY, fetched_at TEXT, target_date TEXT,
               ecmwf_peak REAL, gfs_peak REAL, icon_peak REAL, peak_hour INTEGER,
               low_peak_hour INTEGER, hourly_count INTEGER, run_hour INTEGER,
               age_hours REAL, forecast_content_hash TEXT)""",
            """CREATE TABLE forecast_hourly (
               snapshot_id INTEGER, hour INTEGER, ecmwf_temp REAL,
               gfs_temp REAL, icon_temp REAL, PRIMARY KEY (snapshot_id, hour))""",
            """CREATE TABLE market_info (
               condition_id TEXT PRIMARY KEY, market_type TEXT, target_date TEXT,
               total_bins INTEGER, discovered_at TEXT)""",
            """CREATE TABLE bin_tokens (
               condition_id TEXT, bin REAL, token_id_yes TEXT, token_id_no TEXT,
               PRIMARY KEY (condition_id, bin))""",
            """CREATE TABLE resolutions (
               id INTEGER PRIMARY KEY, market_type TEXT, target_date TEXT,
               winning_bin REAL, actual_temp_c REAL, resolved_at TEXT,
               best_forecast_snapshot_id INTEGER, best_forecast_error REAL,
               total_ticks INTEGER, total_observations INTEGER,
               edge_events_detected INTEGER)""",
        ]:
            cursor.execute(ddl)

        base = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        ts1 = base.isoformat().replace("+00:00", "")
        ts2 = (base + timedelta(hours=2)).isoformat().replace("+00:00", "")

        cursor.execute("INSERT INTO ticks VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (0, ts1, "tok1", 15.0, "YES", 0.3, 0.32, 100, 100, "{}", "{}"))
        cursor.execute("INSERT INTO ticks VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (1, ts2, "tok1", 15.0, "YES", 0.31, 0.33, 100, 100, "{}", "{}"))

        # Snapshot with hash
        cursor.execute("INSERT INTO forecast_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (0, ts1, "2024-01-02", 25.0, 26.0, 24.5, 14, 2, 24, 0, 0.0, "h1"))
        # Snapshot WITHOUT hash (historical/NULL)
        cursor.execute("INSERT INTO forecast_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (1, ts1, "2024-01-02", 25.0, 26.0, 24.5, 14, 2, 24, 0, 0.0, None))

        cursor.execute("INSERT INTO market_info VALUES (?,?,?,?,?)",
            ("cond_1", "HIGH", "2024-01-02", 24, ts1))
        cursor.execute("INSERT INTO bin_tokens VALUES (?,?,?,?)",
            ("cond_1", 15.0, "tok1", "ntok1"))
        cursor.execute("INSERT INTO resolutions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (1, "HIGH", "2024-01-02", 15.0, 25.0, ts1, 0, 0.0, 2, 2, 0))

        conn.commit()
        conn.close()

        ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
        ingestor.ingest_city()

        engine = CityFeatureEngine(
            city="testcity",
            duckdb_path=duckdb_dir / "testcity.duckdb",
            cache_dir=cache_dir,
            registry_dir=registry_dir,
        )
        n = engine.run()
        df = engine.get_cached_df()

        assert df["fc_lag_hours"].notna().all(), (
            f"fc_lag_hours contains NaN: {df['fc_lag_hours'].tolist()}"
        )
        # Tick at 00:00: lag 0 (hash path)
        # Tick at 02:00: lag 2 (NULL hash → fallback to fetched_at)
        lags = sorted(df["fc_lag_hours"].tolist())
        assert lags[0] == 0.0, f"Expected lag 0, got {lags}"
        assert lags[1] == 2.0, f"Expected lag 2, got {lags}"
