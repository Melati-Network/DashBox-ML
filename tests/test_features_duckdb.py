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
            age_hours REAL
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
        cursor.execute(
            "INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (i, ts, 20.0 + i * 0.1, 60.0, 10.0, 19.0, "api", 30.0, 200.0, 0.0, 1013.0),
        )

    # Insert forecast_snapshots: 3 snapshots over the period
    for i in range(3):
        ts = (base_ts + timedelta(hours=i)).isoformat().replace("+00:00", "")
        cursor.execute(
            "INSERT INTO forecast_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (i, ts, target_date, 25.0 + i * 0.5, 26.0 + i * 0.3, 24.5 + i * 0.2, 14, 2, 24, 0, float(i)),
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
    with tempfile.TemporaryDirectory() as tmpdir:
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
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        cache_dir = Path(tmpdir) / "features"
        registry_dir = Path(tmpdir) / "registry"

        _make_rich_city_db(db_path, n_ticks=100)

        # --- Old path: Aligner + FeatureFactory ---
        aligner = Aligner(raw_data_path=str(db_path.parent), observation_window_minutes=6)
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
            observation_window_minutes=6,
        )
        engine.run()
        new_features = engine.get_cached_df()

        # Row counts should match (both apply same filters)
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
    with tempfile.TemporaryDirectory() as tmpdir:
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
    with tempfile.TemporaryDirectory() as tmpdir:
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
