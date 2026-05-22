"""Tests for CityLabelGenerator (Phase 3: Labels Per-City)."""

import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.aligner.core import Aligner
from dashbox_ml.features.city_engine import CityFeatureEngine
from dashbox_ml.ingestion.duckdb_adapter import DuckDBIngestor
from dashbox_ml.labels.city_generator import CityLabelGenerator
from dashbox_ml.labels.generator import LabelGenerator

# Reuse helper from test_features_duckdb
# Import helper via sys.path trick to avoid package import issues
import sys as _sys
_sys.path.insert(0, str(Path(__file__).parent))
from test_features_duckdb import _make_rich_city_db
_sys.path.pop(0)


def test_city_label_schema_and_smoke():
    """CityLabelGenerator should produce all expected label columns."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        feature_dir = Path(tmpdir) / "features"
        label_dir = Path(tmpdir) / "labels"
        registry_dir = Path(tmpdir) / "registry"

        _make_rich_city_db(db_path, n_ticks=100)
        DuckDBIngestor("testcity", db_path, duckdb_dir).ingest_city()
        CityFeatureEngine(
            "testcity", duckdb_dir / "testcity.duckdb", feature_dir, registry_dir
        ).run()

        gen = CityLabelGenerator(
            "testcity",
            duckdb_dir / "testcity.duckdb",
            feature_dir,
            label_dir,
            registry_dir,
        )
        n = gen.run()
        assert n > 0

        df = gen.get_cached_df()
        assert not df.empty

        expected_labels = [
            "label_is_winning",
            "label_actual_temp_c",
            "label_realized_return_1h",
            "label_realized_return_2h",
            "label_realized_return_4h",
            "label_prob_positive",
            "label_return_2h_sign",
            "label_max_drawdown_2h",
            "label_is_impossible",
            "label_regime",
        ]
        for col in expected_labels:
            assert col in df.columns, f"Missing label column: {col}"

        # Regime should have expected categories
        assert set(df["label_regime"].dropna().unique()).issubset(
            {"fast_reprice", "slow_reprice", "no_reprice", "reverse", "unknown"}
        )


def test_city_label_vs_old_oracle():
    """CityLabelGenerator output should match LabelGenerator on same single-city input."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        feature_dir = Path(tmpdir) / "features"
        label_dir = Path(tmpdir) / "labels"
        registry_dir = Path(tmpdir) / "registry"

        _make_rich_city_db(db_path, n_ticks=100)

        # --- Old path: Aligner + LabelGenerator ---
        aligner = Aligner(raw_data_path=str(db_path.parent))
        aligned = aligner.process_city(db_path)
        assert aligned is not None and not aligned.empty
        old_labels = LabelGenerator().generate(aligned)

        # --- New path: Ingest → Features → Labels ---
        DuckDBIngestor("testcity", db_path, duckdb_dir).ingest_city()
        CityFeatureEngine(
            "testcity",
            duckdb_dir / "testcity.duckdb",
            feature_dir,
            registry_dir,
        ).run()
        gen = CityLabelGenerator(
            "testcity",
            duckdb_dir / "testcity.duckdb",
            feature_dir,
            label_dir,
            registry_dir,
        )
        gen.run()
        new_labels = gen.get_cached_df()

        # Row counts should match
        assert len(old_labels) == len(new_labels), (
            f"Row count mismatch: old={len(old_labels)}, new={len(new_labels)}"
        )

        # Compare label columns
        label_cols = [
            c for c in old_labels.columns if c.startswith("label_")
        ]

        old_sorted = old_labels.sort_values(["timestamp", "bin"]).reset_index(drop=True)
        new_sorted = new_labels.sort_values(["timestamp", "bin"]).reset_index(drop=True)

        for col in label_cols:
            if col not in new_sorted.columns:
                continue
            old_vals = old_sorted[col]
            new_vals = new_sorted[col]

            if pd.api.types.is_numeric_dtype(old_vals):
                diff = (old_vals.fillna(0) - new_vals.fillna(0)).abs()
                max_diff = diff.max()
                assert max_diff < 1e-9, (
                    f"Label {col} mismatch: max_diff={max_diff}"
                )
            else:
                assert (
                    old_vals.astype(str).fillna("NULL")
                    == new_vals.astype(str).fillna("NULL")
                ).all(), f"Label {col} mismatch (non-numeric)"


def test_city_label_cross_bin_no_leakage():
    """Labels for bin A must use bin A's future prices, never bin B's."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        feature_dir = Path(tmpdir) / "features"
        label_dir = Path(tmpdir) / "labels"
        registry_dir = Path(tmpdir) / "registry"

        _make_rich_city_db(db_path, n_ticks=50)
        DuckDBIngestor("testcity", db_path, duckdb_dir).ingest_city()
        CityFeatureEngine(
            "testcity", duckdb_dir / "testcity.duckdb", feature_dir, registry_dir
        ).run()

        gen = CityLabelGenerator(
            "testcity",
            duckdb_dir / "testcity.duckdb",
            feature_dir,
            label_dir,
            registry_dir,
        )
        gen.run()
        df = gen.get_cached_df()

        # Find a bin with enough rows to have a valid 2h return
        for bin_val, group in df.groupby("bin"):
            valid_returns = group["label_realized_return_2h"].dropna()
            if len(valid_returns) >= 3:
                break
        else:
            pytest.skip("No bin with enough valid returns")

        # The returns should be computed from this bin's own prices, not
        # another bin's. We verify by checking that the return formula
        # (future_bid - current_ask) / current_ask matches for a few rows.
        group = group.sort_values("timestamp").reset_index(drop=True)
        for i in range(min(5, len(group) - 1)):
            row = group.iloc[i]
            # Find the future row ~2h later
            future_ts = row["timestamp"] + pd.Timedelta(hours=2)
            future_candidates = group[
                group["timestamp"] <= future_ts
            ].iloc[-1:]
            if future_candidates.empty:
                continue
            future_row = future_candidates.iloc[0]
            expected_ret = (
                future_row["best_bid"] - row["best_ask"]
            ) / row["best_ask"]
            actual_ret = row["label_realized_return_2h"]
            if pd.isna(actual_ret):
                continue
            assert abs(expected_ret - actual_ret) < 1e-9, (
                f"Return mismatch for bin={bin_val}: expected={expected_ret}, actual={actual_ret}"
            )


def test_city_label_incremental_correctness():
    """Incremental label recompute should match full recompute."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        feature_dir = Path(tmpdir) / "features"
        label_dir = Path(tmpdir) / "labels"
        registry_dir = Path(tmpdir) / "registry"

        # 500 ticks = ~16.7h > 5h overlap
        _make_rich_city_db(db_path, n_ticks=500)
        DuckDBIngestor("testcity", db_path, duckdb_dir).ingest_city()
        CityFeatureEngine(
            "testcity", duckdb_dir / "testcity.duckdb", feature_dir, registry_dir
        ).run()

        # Full compute
        gen = CityLabelGenerator(
            "testcity",
            duckdb_dir / "testcity.duckdb",
            feature_dir,
            label_dir,
            registry_dir,
        )
        n_full = gen.run()
        assert n_full > 0
        full_df = gen.get_cached_df().copy()

        # Add 50 more ticks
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

        # Re-ingest
        DuckDBIngestor("testcity", db_path, duckdb_dir).ingest_city()
        CityFeatureEngine(
            "testcity", duckdb_dir / "testcity.duckdb", feature_dir, registry_dir
        ).run()

        # Incremental labels
        n_incr = gen.run()
        assert n_incr > 0
        incremental_df = gen.get_cached_df().copy()

        # Full recompute for comparison
        gen_full = CityLabelGenerator(
            "testcity",
            duckdb_dir / "testcity.duckdb",
            feature_dir,
            Path(tmpdir) / "labels_full",
            Path(tmpdir) / "registry_full",
        )
        gen_full.run(force_full=True)
        full_recompute_df = gen_full.get_cached_df().copy()

        assert len(incremental_df) == len(full_recompute_df), (
            f"Row count mismatch: {len(incremental_df)} vs {len(full_recompute_df)}"
        )

        # Compare all label columns
        label_cols = [c for c in incremental_df.columns if c.startswith("label_")]
        incr_sorted = incremental_df.sort_values(["timestamp", "bin"]).reset_index(drop=True)
        full_sorted = full_recompute_df.sort_values(["timestamp", "bin"]).reset_index(drop=True)

        for col in label_cols:
            if pd.api.types.is_numeric_dtype(incr_sorted[col]):
                diff = (
                    incr_sorted[col].fillna(0) - full_sorted[col].fillna(0)
                ).abs()
                max_diff = diff.max()
                assert max_diff < 1e-9, (
                    f"Incremental mismatch in {col}: max_diff={max_diff}"
                )


def test_city_label_idempotent():
    """Running twice with no new data should produce identical cache."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        feature_dir = Path(tmpdir) / "features"
        label_dir = Path(tmpdir) / "labels"
        registry_dir = Path(tmpdir) / "registry"

        _make_rich_city_db(db_path, n_ticks=50)
        DuckDBIngestor("testcity", db_path, duckdb_dir).ingest_city()
        CityFeatureEngine(
            "testcity", duckdb_dir / "testcity.duckdb", feature_dir, registry_dir
        ).run()

        gen = CityLabelGenerator(
            "testcity",
            duckdb_dir / "testcity.duckdb",
            feature_dir,
            label_dir,
            registry_dir,
        )
        n1 = gen.run()
        assert n1 > 0

        n2 = gen.run()
        assert n2 == 0, f"Expected 0 new rows on re-run, got {n2}"

        df1 = pd.read_parquet(gen.label_cache_path)
        n3 = gen.run()
        assert n3 == 0
        df2 = pd.read_parquet(gen.label_cache_path)
        pd.testing.assert_frame_equal(df1, df2)


def test_city_label_resolutions_are_non_null():
    """Ensure resolutions merge correctly and produce non-null label_actual_temp_c values."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "testcity.db"
        duckdb_dir = Path(tmpdir) / "duckdb"
        feature_dir = Path(tmpdir) / "features"
        label_dir = Path(tmpdir) / "labels"
        registry_dir = Path(tmpdir) / "registry"

        _make_rich_city_db(db_path, n_ticks=100)
        
        # Verify raw db has resolutions
        conn = sqlite3.connect(str(db_path))
        resolutions = conn.execute("SELECT * FROM resolutions").fetchall()
        assert len(resolutions) > 0, "No resolutions in source DB"
        conn.close()

        DuckDBIngestor("testcity", db_path, duckdb_dir).ingest_city()
        CityFeatureEngine(
            "testcity", duckdb_dir / "testcity.duckdb", feature_dir, registry_dir
        ).run()

        gen = CityLabelGenerator(
            "testcity",
            duckdb_dir / "testcity.duckdb",
            feature_dir,
            label_dir,
            registry_dir,
        )
        gen.run()

        df = gen.get_cached_df()
        assert not df.empty
        
        # Verify that resolutions actually merged and produced non-null actual temperatures
        non_null_temps = df["label_actual_temp_c"].notna().sum()
        assert non_null_temps > 0, "Resolutions failed to merge (D24 Case Mismatch)"
