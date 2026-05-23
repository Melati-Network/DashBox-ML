import unittest
import sqlite3
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
import duckdb

from dashbox_ml.features.factory import FeatureFactory
from dashbox_ml.ingestion.duckdb_adapter import DuckDBIngestor
from dashbox_ml.features.city_engine import CityFeatureEngine


class TestD25ManipulationMitigation(unittest.TestCase):
    """Unit tests for D25: Polymarket Market Manipulation and Anomaly Mitigation."""

    def setUp(self):
        self.factory = FeatureFactory()

    def _get_base_df(self, bid_depth: float, ask_depth: float) -> pd.DataFrame:
        """Helper to build a robust dummy DataFrame that satisfies all FeatureFactory requirements."""
        return pd.DataFrame({
            "city": ["london"],
            "bin": [14.0],
            "timestamp": [pd.Timestamp("2026-05-23 10:00:00+00:00")],
            "best_bid": [0.50],
            "best_ask": [0.52],
            "bid_depth": [bid_depth],
            "ask_depth": [ask_depth],
            # Required for _bin_specific_features
            "total_bins": [10],
            # Required for _temporal_features / _price_microstructure
            "hours_to_resolve": [24.0],
            "days_to_resolve": [1.0],
            "market_type": ["high"],
            "target_date": [pd.Timestamp("2026-05-23 17:00:00+00:00")],
            # Required for _weather_features
            "obs_temp": [15.0],
            "obs_apparent_temp_c": [14.5],
            "obs_cloudcover": [50.0],
            "obs_radiation": [400.0],
            "obs_wind_kph": [10.0],
            "obs_lag_minutes": [15.0],
            # Required for _forecast_features
            "fc_ecmwf_peak": [15.5],
            "fc_gfs_peak": [15.0],
            "fc_icon_peak": [15.2],
            "fc_age_hours": [6.0]
        })

    def test_depth_imbalance_capping(self):
        """Verify that depth imbalance ratio (bid_ask_ratio) is capped to a maximum 10x ratio (0.1 to 10.0)."""
        # Test Case 1: Extreme bid spoofing (massive buy wall, e.g. 15,000 bids vs 1 ask)
        df_spoof_bid = self._get_base_df(bid_depth=15000.0, ask_depth=1.0)
        featured_bid = self.factory.transform(df_spoof_bid)
        # Ratio should be capped at 10.0 instead of 15000.0
        self.assertEqual(featured_bid["bid_ask_ratio"].iloc[0], 10.0)

        # Test Case 2: Extreme ask spoofing (massive sell wall, e.g. 1 bid vs 5,000 asks)
        df_spoof_ask = self._get_base_df(bid_depth=1.0, ask_depth=5000.0)
        featured_ask = self.factory.transform(df_spoof_ask)
        # Ratio should be capped at 0.1 instead of 0.0002
        self.assertEqual(featured_ask["bid_ask_ratio"].iloc[0], 0.1)

        # Test Case 3: Normal/Healthy orderbook (e.g. 200 bids vs 100 asks, ratio 2x)
        df_normal = self._get_base_df(bid_depth=200.0, ask_depth=100.0)
        featured_normal = self.factory.transform(df_normal)
        # Ratio should remain uncapped at 2.0
        self.assertEqual(featured_normal["bid_ask_ratio"].iloc[0], 2.0)

    def test_duckdb_spread_filtering_and_resampling(self):
        """Verify that spread anomalies (spread=0 or spread>0.80) are filtered out, and ticks resampled hourly in DuckDB."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "testcity.db"
            duckdb_dir = Path(tmpdir) / "duckdb"
            
            # Setup dummy SQLite database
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
            
            # Insert ticks
            # Tick 1: Healthy spread (0.30 - 0.32 -> 0.02)
            cursor.execute(
                "INSERT INTO ticks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (0, "2026-05-23T10:05:00", "tok15", 15.0, "YES", 0.30, 0.32, 100, 100, "{}", "{}")
            )
            # Tick 2: Spread == 0 (anomalous wash trading)
            cursor.execute(
                "INSERT INTO ticks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (1, "2026-05-23T10:10:00", "tok15", 15.0, "YES", 0.30, 0.30, 100, 100, "{}", "{}")
            )
            # Tick 3: Spread > 0.80 (0.10 - 0.95 -> 0.85, anomalous illiquid)
            cursor.execute(
                "INSERT INTO ticks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (2, "2026-05-23T10:15:00", "tok15", 15.0, "YES", 0.10, 0.95, 100, 100, "{}", "{}")
            )
            # Tick 4: Healthy spread in next hour (11:00)
            cursor.execute(
                "INSERT INTO ticks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (3, "2026-05-23T11:05:00", "tok15", 15.0, "YES", 0.31, 0.33, 100, 100, "{}", "{}")
            )
            
            conn.commit()
            conn.close()
            
            # Run Ingestor
            ingestor = DuckDBIngestor("testcity", db_path, duckdb_dir)
            ingestor.ingest_city()
            
            # Connect to DuckDB and query view
            duck_db_file = duckdb_dir / "testcity.duckdb"
            with duckdb.connect(str(duck_db_file)) as dconn:
                resampled = dconn.execute("SELECT * FROM ticks_hourly_resampled ORDER BY timestamp").fetchdf()
                
                # Should have exactly 2 rows (one for 10:00 hour containing Tick 1, one for 11:00 hour containing Tick 4)
                # Ticks 2 and 3 must be filtered out!
                self.assertEqual(len(resampled), 2)
                
                # Verify that Tick 1 mid-price was resampled correctly
                min_hour = resampled["timestamp"].dt.hour.min()
                row_min = resampled[resampled["timestamp"].dt.hour == min_hour].iloc[0]
                self.assertAlmostEqual(row_min["mid_price"], 0.31)


if __name__ == "__main__":
    unittest.main()
