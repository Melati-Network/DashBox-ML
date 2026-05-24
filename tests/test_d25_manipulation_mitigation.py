"""D25 — Polymarket market manipulation and anomaly mitigation.

Original D25 (2026-05-23) added hard SQL filters dropping every tick with
`spread == 0` OR `spread > 0.80` on the theory those were bot wash trading
and artificial illiquidity boundaries. A 2026-05-24 raw-data audit on the
same databases (shenzhen, tokyo, paris, jakarta, ...) showed:

* Zero-spread: 66% are real mid-range consensus prices (0.30, 0.65, 0.95...);
  only ~15% have <1s inter-arrival that would look bot-like.
* Wide-spread: flat ~75-80% across every hour of day, ~71-76% at every bin
  distance from the eventual winner — pattern is structural illiquidity of
  Polymarket weather markets (11 bins × low retail volume), NOT manipulation.
* Extreme price jumps: 76% are transitions INTO dead-book sentinel state
  (mid-price artifact when one side has no real quote), not 1-second
  volatility from manipulation.
* Depth imbalance >1000×: only ~0.6% of ticks (NOT "thousands per city").
  The cap to [0.1, 10.0] in FeatureFactory IS still a valid mitigation.

Net effect of the original hard filter: 99.7% of YES ticks dropped → 13/13
training cities below the 50-row trainer threshold → training collapsed.
Rolling the spread filter back and adding `is_dead_quote / is_zero_spread /
is_wide_spread / is_floor_bid / is_ceiling_ask` flags restores ~1430× more
data while still letting return_microstructure models discount sentinel rows.

These tests lock in the new contract:
* depth ratio cap (the one valid D25 mitigation) stays;
* spread filter is gone — every well-formed YES tick survives to features;
* the orderbook-state flags are computed correctly on representative cases;
* a synthetic conservation test guards against re-introduction of a strict
  filter that would silently kill training again.
"""

import sqlite3
import tempfile
import unittest
from pathlib import Path

import duckdb
import pandas as pd

from dashbox_ml.features.city_engine import CityFeatureEngine
from dashbox_ml.features.factory import FeatureFactory
from dashbox_ml.ingestion.duckdb_adapter import DuckDBIngestor


class TestD25DepthRatioCap(unittest.TestCase):
    """Depth imbalance cap is the one D25 mitigation the audit confirmed."""

    def setUp(self):
        self.factory = FeatureFactory()

    def _base_df(self, bid_depth: float, ask_depth: float) -> pd.DataFrame:
        return pd.DataFrame({
            "city": ["london"],
            "bin": [14.0],
            "timestamp": [pd.Timestamp("2026-05-23 10:00:00+00:00")],
            "best_bid": [0.50],
            "best_ask": [0.52],
            "bid_depth": [bid_depth],
            "ask_depth": [ask_depth],
            "total_bins": [10],
            "hours_to_resolve": [24.0],
            "days_to_resolve": [1.0],
            "market_type": ["high"],
            "target_date": [pd.Timestamp("2026-05-23 17:00:00+00:00")],
            "obs_temp": [15.0],
            "obs_apparent_temp_c": [14.5],
            "obs_cloudcover": [50.0],
            "obs_radiation": [400.0],
            "obs_wind_kph": [10.0],
            "obs_lag_minutes": [15.0],
            "fc_ecmwf_peak": [15.5],
            "fc_gfs_peak": [15.0],
            "fc_icon_peak": [15.2],
            "fc_age_hours": [6.0],
        })

    def test_bid_wall_capped_to_10x(self):
        df = self._base_df(bid_depth=15000.0, ask_depth=1.0)
        out = self.factory.transform(df)
        self.assertEqual(out["bid_ask_ratio"].iloc[0], 10.0)

    def test_ask_wall_capped_to_one_tenth(self):
        df = self._base_df(bid_depth=1.0, ask_depth=5000.0)
        out = self.factory.transform(df)
        self.assertEqual(out["bid_ask_ratio"].iloc[0], 0.1)

    def test_normal_ratio_uncapped(self):
        df = self._base_df(bid_depth=200.0, ask_depth=100.0)
        out = self.factory.transform(df)
        self.assertEqual(out["bid_ask_ratio"].iloc[0], 2.0)


class TestD25OrderbookStateFlags(unittest.TestCase):
    """Orderbook-state flags replace D25's hard spread filter."""

    def setUp(self):
        self.factory = FeatureFactory()

    def _row(self, best_bid: float, best_ask: float) -> pd.DataFrame:
        return pd.DataFrame({
            "city": ["london"],
            "bin": [14.0],
            "timestamp": [pd.Timestamp("2026-05-23 10:00:00+00:00")],
            "best_bid": [best_bid],
            "best_ask": [best_ask],
            "bid_depth": [100.0],
            "ask_depth": [100.0],
            "total_bins": [10],
            "hours_to_resolve": [24.0],
            "days_to_resolve": [1.0],
            "market_type": ["high"],
            "target_date": [pd.Timestamp("2026-05-23 17:00:00+00:00")],
            "obs_temp": [15.0],
            "obs_apparent_temp_c": [14.5],
            "obs_cloudcover": [50.0],
            "obs_radiation": [400.0],
            "obs_wind_kph": [10.0],
            "obs_lag_minutes": [15.0],
            "fc_ecmwf_peak": [15.5],
            "fc_gfs_peak": [15.0],
            "fc_icon_peak": [15.2],
            "fc_age_hours": [6.0],
        })

    def test_dead_quote_flagged(self):
        # bid=0.001 ask=0.999 = the dominant sentinel pattern (29% of shenzhen)
        out = self.factory.transform(self._row(0.001, 0.999))
        self.assertEqual(out["is_dead_quote"].iloc[0], 1)
        self.assertEqual(out["is_floor_bid"].iloc[0], 1)
        self.assertEqual(out["is_ceiling_ask"].iloc[0], 1)
        self.assertEqual(out["is_wide_spread"].iloc[0], 1)
        self.assertEqual(out["is_zero_spread"].iloc[0], 0)

    def test_zero_spread_consensus_flagged(self):
        # bid=ask=0.65 = real mid-range consensus print (66% of zero-spread are
        # in this regime per the audit, NOT wash trading)
        out = self.factory.transform(self._row(0.65, 0.65))
        self.assertEqual(out["is_zero_spread"].iloc[0], 1)
        self.assertEqual(out["is_dead_quote"].iloc[0], 0)
        self.assertEqual(out["is_floor_bid"].iloc[0], 0)
        self.assertEqual(out["is_ceiling_ask"].iloc[0], 0)
        self.assertEqual(out["is_wide_spread"].iloc[0], 0)

    def test_wide_but_not_dead_flagged(self):
        # bid=0.05 ask=0.95 = wide but real quotes on both sides
        out = self.factory.transform(self._row(0.05, 0.95))
        self.assertEqual(out["is_wide_spread"].iloc[0], 1)
        self.assertEqual(out["is_dead_quote"].iloc[0], 0)
        self.assertEqual(out["is_floor_bid"].iloc[0], 0)
        self.assertEqual(out["is_ceiling_ask"].iloc[0], 0)

    def test_healthy_tick_clean(self):
        # bid=0.30 ask=0.32 = tight liquid quote — no flags set
        out = self.factory.transform(self._row(0.30, 0.32))
        self.assertEqual(out["is_dead_quote"].iloc[0], 0)
        self.assertEqual(out["is_zero_spread"].iloc[0], 0)
        self.assertEqual(out["is_wide_spread"].iloc[0], 0)
        self.assertEqual(out["is_floor_bid"].iloc[0], 0)
        self.assertEqual(out["is_ceiling_ask"].iloc[0], 0)


class TestD25SpreadFilterRollback(unittest.TestCase):
    """The DuckDB view must NOT drop wide- or zero-spread ticks anymore."""

    def test_view_keeps_wide_and_zero_spread(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "testcity.db"
            duckdb_dir = Path(tmpdir) / "duckdb"

            conn = sqlite3.connect(str(db_path))
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE ticks (
                    id INTEGER PRIMARY KEY, timestamp TEXT, token_id TEXT, bin REAL,
                    side TEXT, best_bid REAL, best_ask REAL, bid_depth INTEGER,
                    ask_depth INTEGER, bids_json TEXT, asks_json TEXT
                )
            """)
            for table_ddl in [
                """CREATE TABLE observations (
                    id INTEGER PRIMARY KEY, timestamp TEXT, obs_valid_time TEXT,
                    temp_c REAL, humidity REAL, wind_kph REAL, apparent_temp_c REAL,
                    source TEXT, cloudcover_pct REAL, shortwave_radiation REAL,
                    precipitation_mm REAL, pressure_msl REAL)""",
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
                cur.execute(table_ddl)

            # Healthy, zero-spread (consensus print), and wide-spread ticks —
            # all should now survive the view filter.
            rows = [
                (0, "2026-05-23T10:05:00", "tok15", 15.0, "YES", 0.30, 0.32, 100, 100, "{}", "{}"),
                (1, "2026-05-23T10:10:00", "tok15", 15.0, "YES", 0.30, 0.30, 100, 100, "{}", "{}"),
                (2, "2026-05-23T10:15:00", "tok15", 15.0, "YES", 0.10, 0.95, 100, 100, "{}", "{}"),
                (3, "2026-05-23T11:05:00", "tok15", 15.0, "YES", 0.31, 0.33, 100, 100, "{}", "{}"),
            ]
            cur.executemany(
                "INSERT INTO ticks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
            )
            conn.commit()
            conn.close()

            DuckDBIngestor("testcity", db_path, duckdb_dir).ingest_city()

            with duckdb.connect(str(duckdb_dir / "testcity.duckdb")) as dconn:
                view_rows = dconn.execute(
                    "SELECT COUNT(*) FROM ticks_hourly_resampled"
                ).fetchone()[0]
            # 4 ticks → 2 distinct (hour, token, bin, side) groups (10:00 & 11:00).
            # 10:00 group contains all three of: healthy, zero-spread, wide-spread.
            # Pre-rollback the view returned 2 rows but the 10:00 group only
            # carried tick 0 (ticks 1 & 2 were dropped). After rollback the
            # 10:00 group must aggregate all three.
            self.assertEqual(view_rows, 2)

            # Inspect the underlying base table — the strict spread filter
            # would have left it with just 2 rows. Without it, all 4 are here.
            with duckdb.connect(str(duckdb_dir / "testcity.duckdb")) as dconn:
                base_rows = dconn.execute(
                    "SELECT COUNT(*) FROM ticks WHERE city='testcity'"
                ).fetchone()[0]
            self.assertEqual(base_rows, 4)


class TestD25DataConservation(unittest.TestCase):
    """Guard against re-introduction of an aggressive YES-tick filter.

    The pre-D25 baseline kept every well-formed YES tick (non-null,
    non-crossed, floors > 0.001). The post-rollback `CityFeatureEngine`
    query MUST keep the same population. If a future change reduces the
    survival rate below 80% on realistic Polymarket-shape data, this
    test fails — the same way training collapsed unannounced under D25.
    """

    def test_at_least_80_percent_yes_ticks_survive_engine_filter(self):
        # Build a synthetic city DB whose tick distribution mirrors the
        # 2026-05-24 audit of shenzhen: dominant sentinel patterns plus a
        # tail of real mid-range quotes. The TARGET is that the engine's
        # WHERE clause keeps the bulk of these.
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "city.db"
            duckdb_dir = Path(tmpdir) / "duckdb"

            conn = sqlite3.connect(str(db_path))
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE ticks (
                    id INTEGER PRIMARY KEY, timestamp TEXT, token_id TEXT, bin REAL,
                    side TEXT, best_bid REAL, best_ask REAL, bid_depth INTEGER,
                    ask_depth INTEGER, bids_json TEXT, asks_json TEXT
                )
            """)
            for ddl in [
                """CREATE TABLE observations (
                    id INTEGER PRIMARY KEY, timestamp TEXT, obs_valid_time TEXT,
                    temp_c REAL, humidity REAL, wind_kph REAL, apparent_temp_c REAL,
                    source TEXT, cloudcover_pct REAL, shortwave_radiation REAL,
                    precipitation_mm REAL, pressure_msl REAL)""",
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
                cur.execute(ddl)

            # Populate market_info + bin_tokens so the engine's JOINs can resolve.
            cur.execute(
                "INSERT INTO market_info VALUES (?, ?, ?, ?, ?)",
                ("cond1", "high", "2026-05-23", 11, "2026-05-22T00:00:00"),
            )
            cur.execute(
                "INSERT INTO bin_tokens VALUES (?, ?, ?, ?)",
                ("cond1", 15.0, "tok15_yes", "tok15_no"),
            )
            cur.execute(
                "INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (0, "2026-05-23T09:00:00", "2026-05-23T09:00:00",
                 15.0, 60.0, 10.0, 14.5, "openmeteo", 50.0, 400.0, 0.0, 1013.0),
            )
            cur.execute(
                "INSERT INTO forecast_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (0, "2026-05-23T08:00:00", "2026-05-23", 15.5, 15.0, 15.2,
                 14, 6, 24, 6, 1.0, "hash1"),
            )

            # Audit-shape tick mix: ~73% dead-book sentinel (was dropped by D25),
            # ~20% zero-spread consensus (was dropped by D25), 7% healthy.
            ticks_to_insert = []
            tid = 0
            ts_base = pd.Timestamp("2026-05-23T10:00:00+00:00")

            # 73 dead-book sentinel ticks
            for i in range(73):
                ts = (ts_base + pd.Timedelta(seconds=i)).isoformat()
                ticks_to_insert.append(
                    (tid, ts, "tok15_yes", 15.0, "YES", 0.010, 0.990, 100, 100, "{}", "{}")
                )
                tid += 1
            # 20 zero-spread real-consensus ticks (price across mid range)
            for i, p in enumerate([0.30, 0.35, 0.50, 0.65, 0.70, 0.75, 0.80, 0.85,
                                    0.30, 0.65, 0.70, 0.85, 0.30, 0.65, 0.70, 0.85,
                                    0.50, 0.65, 0.70, 0.85]):
                ts = (ts_base + pd.Timedelta(seconds=100 + i)).isoformat()
                ticks_to_insert.append(
                    (tid, ts, "tok15_yes", 15.0, "YES", p, p, 100, 100, "{}", "{}")
                )
                tid += 1
            # 7 healthy tight-spread ticks
            for i, (b, a) in enumerate([(0.30, 0.32), (0.40, 0.42), (0.50, 0.52),
                                          (0.60, 0.62), (0.70, 0.72), (0.45, 0.47),
                                          (0.55, 0.57)]):
                ts = (ts_base + pd.Timedelta(seconds=200 + i)).isoformat()
                ticks_to_insert.append(
                    (tid, ts, "tok15_yes", 15.0, "YES", b, a, 100, 100, "{}", "{}")
                )
                tid += 1

            cur.executemany(
                "INSERT INTO ticks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ticks_to_insert,
            )
            conn.commit()
            conn.close()

            DuckDBIngestor("city", db_path, duckdb_dir).ingest_city()

            cache_dir = Path(tmpdir) / "features"
            registry_dir = Path(tmpdir) / "registry"
            engine = CityFeatureEngine(
                city="city",
                duckdb_path=duckdb_dir / "city.duckdb",
                cache_dir=cache_dir,
                registry_dir=registry_dir,
            )
            df = engine._query_aligned(since=None)

            n_in = len(ticks_to_insert)
            n_out = len(df)
            survival = n_out / n_in

            # Under the D25 strict filter, survival was 7/100 = 7% on this
            # distribution. The new contract demands ≥80%. (Floor sentinels
            # at exactly 0.001 / 0.999 remain filtered by the >0.001 gate,
            # which catches *only* hard floor — the 0.010/0.990 quotes used
            # above are above that gate and survive.)
            self.assertGreaterEqual(
                survival, 0.80,
                f"YES-tick survival dropped to {survival:.1%} ({n_out}/{n_in}) — "
                f"the CityFeatureEngine filter is too aggressive again. "
                f"See dashbox_ml/features/city_engine.py:_query_aligned.",
            )


if __name__ == "__main__":
    unittest.main()
