"""DuckDB ingestion adapter: SQLite per-city → DuckDB per-city, incremental."""

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)

# Tables to ingest from each city SQLite DB
CITY_TABLES = [
    "ticks",
    "observations",
    "forecast_snapshots",
    "forecast_hourly",
    "market_info",
    "bin_tokens",
    "resolutions",
    "midday_resolutions",
]

# Timestamp columns per table (for incremental detection)
TIMESTAMP_COLUMNS = {
    "ticks": "timestamp",
    "observations": "timestamp",
    "forecast_snapshots": "fetched_at",
    "forecast_hourly": None,  # no timestamp; always full re-ingest
    "market_info": None,      # static-ish; always full re-ingest
    "bin_tokens": None,       # static-ish
    "resolutions": "resolved_at",
    "midday_resolutions": "resolved_at",
}

# Columns to drop (blobs that waste space and are not used by ML)
DROP_COLUMNS = {
    "ticks": ["bids_json", "asks_json"],
}


class DuckDBIngestor:
    """Ingest per-city SQLite data into DuckDB, incrementally."""

    def __init__(
        self,
        city: str,
        sqlite_path: Path,
        duckdb_dir: Path,
    ):
        self.city = city
        self.sqlite_path = Path(sqlite_path)
        self.duckdb_dir = Path(duckdb_dir)
        self.duckdb_dir.mkdir(parents=True, exist_ok=True)
        self.duckdb_path = self.duckdb_dir / f"{city}.duckdb"

    def _get_sqlite_connection(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.sqlite_path))

    def _get_duckdb_connection(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.duckdb_path))

    def _ensure_schema(self, conn: duckdb.DuckDBPyConnection) -> None:
        """Create tables in DuckDB if they don't exist."""
        # ticks
        conn.execute("""
            CREATE TABLE IF NOT EXISTS ticks (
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
                source VARCHAR,
                PRIMARY KEY (city, timestamp, token_id)
            )
        """)
        # D33 (2026-05-26): mirror the upstream C42 schema migration. Existing
        # DuckDB ticks tables created before this date are missing `source`;
        # add it idempotently. Without the column, BY-NAME inserts from SQLite
        # (which has source after C42 / backfill) would error out.
        try:
            conn.execute("ALTER TABLE ticks ADD COLUMN source VARCHAR")
        except Exception:
            pass  # Column already exists

        # 1-hour resampled ticks view in DuckDB. Aggregates to one row per
        # (hour, token, bin, side) with depth-weighted mid-price.
        #
        # Filter rationale: drop only structurally invalid quotes
        # (null / floor=0.001 sentinel / crossed book). Wide-spread (> 0.80)
        # and zero-spread quotes are KEPT — D25 had filtered them as
        # "manipulation" but a 2026-05-24 audit of the same raw data found
        # those patterns are structural illiquidity / consensus prints, not
        # manipulation, and the strict filter dropped >99% of legitimate
        # ticks. The model now consumes `is_dead_quote` / `is_zero_spread`
        # / `is_wide_spread` flags emitted by FeatureFactory instead of
        # losing the rows here.
        #
        # D33 (2026-05-26): drop last_trade_price ghost rows (bid==ask in
        # normal range) and price_change partial rows (one side NULL). Uses
        # the C42 `source` column when present; structural test catches the
        # legacy NULL case.
        conn.execute("""
            CREATE OR REPLACE VIEW ticks_hourly_resampled AS
            SELECT
                city,
                date_trunc('hour', timestamp) AS timestamp,
                token_id,
                bin,
                side,
                avg(best_bid) AS best_bid,
                avg(best_ask) AS best_ask,
                avg(bid_depth) AS bid_depth,
                avg(ask_depth) AS ask_depth,
                avg((best_bid + best_ask) / 2.0) AS mid_price
            FROM ticks
            WHERE best_bid IS NOT NULL
              AND best_ask IS NOT NULL
              AND NOT (best_bid = best_ask
                       AND best_bid > 0.001 AND best_bid < 0.999)
              AND (source IS NULL OR source = 'book')
              AND best_bid > 0.001
              AND best_ask > 0.001
              AND best_ask >= best_bid
            GROUP BY city, date_trunc('hour', timestamp), token_id, bin, side
        """)
        # observations
        conn.execute("""
            CREATE TABLE IF NOT EXISTS observations (
                city VARCHAR,
                id BIGINT,
                timestamp TIMESTAMPTZ,
                obs_valid_time TIMESTAMPTZ,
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
        # Migration: add obs_valid_time to existing DuckDB tables (C-2 fix)
        try:
            conn.execute("ALTER TABLE observations ADD COLUMN obs_valid_time TIMESTAMPTZ")
        except Exception:
            pass  # Column already exists
        # forecast_snapshots
        conn.execute("""
            CREATE TABLE IF NOT EXISTS forecast_snapshots (
                city VARCHAR,
                id BIGINT,
                fetched_at TIMESTAMPTZ,
                target_date DATE,
                ecmwf_peak DOUBLE,
                gfs_peak DOUBLE,
                icon_peak DOUBLE,
                peak_hour BIGINT,
                low_peak_hour BIGINT,
                hourly_count BIGINT,
                run_hour BIGINT,
                age_hours DOUBLE,
                forecast_content_hash VARCHAR,
                PRIMARY KEY (city, id)
            )
        """)
        # Migration: add forecast_content_hash to existing DuckDB tables
        try:
            conn.execute("ALTER TABLE forecast_snapshots ADD COLUMN forecast_content_hash VARCHAR")
        except Exception:
            pass  # Column already exists
        # forecast_hourly
        conn.execute("""
            CREATE TABLE IF NOT EXISTS forecast_hourly (
                city VARCHAR,
                snapshot_id BIGINT,
                hour BIGINT,
                ecmwf_temp DOUBLE,
                gfs_temp DOUBLE,
                icon_temp DOUBLE,
                PRIMARY KEY (city, snapshot_id, hour)
            )
        """)
        # market_info
        conn.execute("""
            CREATE TABLE IF NOT EXISTS market_info (
                city VARCHAR,
                condition_id VARCHAR,
                market_type VARCHAR,
                target_date DATE,
                total_bins BIGINT,
                discovered_at TIMESTAMPTZ,
                PRIMARY KEY (city, condition_id)
            )
        """)
        # bin_tokens
        conn.execute("""
            CREATE TABLE IF NOT EXISTS bin_tokens (
                city VARCHAR,
                condition_id VARCHAR,
                bin DOUBLE,
                token_id_yes VARCHAR,
                token_id_no VARCHAR,
                PRIMARY KEY (city, condition_id, bin)
            )
        """)
        # resolutions
        conn.execute("""
            CREATE TABLE IF NOT EXISTS resolutions (
                city VARCHAR,
                id BIGINT,
                market_type VARCHAR,
                target_date DATE,
                winning_bin DOUBLE,
                actual_temp_c DOUBLE,
                resolved_at TIMESTAMPTZ,
                best_forecast_snapshot_id BIGINT,
                best_forecast_error DOUBLE,
                total_ticks BIGINT,
                total_observations BIGINT,
                edge_events_detected BIGINT,
                PRIMARY KEY (city, id)
            )
        """)
        # midday_resolutions
        conn.execute("""
            CREATE TABLE IF NOT EXISTS midday_resolutions (
                city VARCHAR,
                id BIGINT,
                market_type VARCHAR,
                target_date DATE,
                bin DOUBLE,
                outcome DOUBLE,
                resolved_at TIMESTAMPTZ,
                PRIMARY KEY (city, id)
            )
        """)

    def _get_max_timestamp(
        self,
        conn: duckdb.DuckDBPyConnection,
        table: str,
        ts_col: str,
    ) -> Optional[datetime]:
        """Query the maximum timestamp from a DuckDB table."""
        try:
            result = conn.execute(
                f"SELECT MAX({ts_col}) FROM {table} WHERE city = ?",
                [self.city],
            ).fetchone()
            if result and result[0]:
                # DuckDB returns naive datetime or string depending on version
                ts = result[0]
                if isinstance(ts, str):
                    ts = pd.to_datetime(ts, utc=True)
                elif isinstance(ts, datetime) and ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                return ts
        except Exception as e:
            logger.warning(f"Could not get max timestamp for {table}: {e}")
        return None

    def _read_sqlite_table(
        self,
        table: str,
        since: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Read a table from SQLite, optionally filtered by timestamp."""
        conn = self._get_sqlite_connection()
        ts_col = TIMESTAMP_COLUMNS.get(table)

        try:
            if since is not None and ts_col is not None:
                # CRITICAL: since MUST be ISO8601 (YYYY-MM-DDTHH:MM:SS...) for
                # SQLite TEXT comparison.  Any other format (e.g. space separator
                # "%Y-%m-%d %H:%M:%S") breaks lexicographic ordering because
                # 'T' (ASCII 84) > ' ' (ASCII 32), causing ALL rows to match.
                # Convert to UTC and emit full ISO8601 so we match the precision
                # stored by the collector.
                since_utc = since.astimezone(timezone.utc)
                since_str = since_utc.isoformat()
                query = f"SELECT * FROM {table} WHERE {ts_col} > ?"
                df = pd.read_sql_query(query, conn, params=(since_str,))
            else:
                df = pd.read_sql_query(f"SELECT * FROM {table}", conn)
        finally:
            conn.close()

        # Drop blob columns (save space)
        drop_cols = DROP_COLUMNS.get(table, [])
        for col in drop_cols:
            if col in df.columns:
                df = df.drop(columns=[col])

        # Add city column
        df["city"] = self.city

        # Reorder: city first
        cols = ["city"] + [c for c in df.columns if c != "city"]
        df = df[cols]

        # Parse timestamp columns. format="ISO8601" handles MIXED precision
        # (with/without seconds, with/without tz) — the collector writes
        # obs_valid_time at minute precision sometimes ("2026-05-16T17:15")
        # and full precision other times; without an explicit format pandas
        # 2.x infers ONE format from the first row and then hard-fails on
        # any row that differs, aborting the whole table for that city.
        if ts_col and ts_col in df.columns:
            # Incremental-cursor column: ISO8601, but NO coerce — a genuine
            # parse problem here must fail loudly, never silently corrupt
            # the MAX(timestamp) delta cursor.
            df[ts_col] = pd.to_datetime(df[ts_col], utc=True, format="ISO8601")

        # Additional known timestamp columns (NOT used for the incremental
        # filter). Here errors="coerce": one bad cell becomes NaT instead of
        # dropping the entire table's delta for the city.
        extra_ts_cols = {
            "observations": ["obs_valid_time"],
        }
        for col in extra_ts_cols.get(table, []):
            if col in df.columns:
                parsed = pd.to_datetime(
                    df[col], utc=True, format="ISO8601", errors="coerce")
                n_bad = int(parsed.isna().sum() - df[col].isna().sum())
                if n_bad > 0:
                    logger.warning(
                        f"{self.city}/{table}.{col}: {n_bad} unparseable "
                        f"value(s) coerced to NaT")
                df[col] = parsed

        return df

    def ingest_table(self, table: str) -> int:
        """Ingest one table incrementally. Returns rows appended."""
        conn = self._get_duckdb_connection()
        self._ensure_schema(conn)

        ts_col = TIMESTAMP_COLUMNS.get(table)
        since = None
        if ts_col:
            since = self._get_max_timestamp(conn, table, ts_col)

        df = self._read_sqlite_table(table, since=since)
        n_rows = len(df)

        if n_rows == 0:
            conn.close()
            return 0

        # Register DataFrame as temporary view and insert
        conn.register("df_temp", df)

        # Use INSERT OR REPLACE BY NAME for idempotency (PRIMARY KEY handles dedup).
        # BY NAME prevents silent corruption when column order differs (fresh DBs).
        conn.execute(f"INSERT OR REPLACE INTO {table} BY NAME SELECT * FROM df_temp")
        conn.unregister("df_temp")
        conn.close()

        return n_rows

    def ingest_city(self) -> Dict[str, int]:
        """Ingest all tables for this city. Returns row counts per table."""
        results = {}
        for table in CITY_TABLES:
            try:
                n = self.ingest_table(table)
                results[table] = n
            except Exception as e:
                logger.error(f"Failed to ingest {table} for {self.city}: {e}")
                results[table] = -1  # error indicator
        return results

    def get_table_count(self, table: str) -> int:
        """Get total row count for a table in DuckDB."""
        conn = self._get_duckdb_connection()
        try:
            result = conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE city = ?",
                [self.city],
            ).fetchone()
            return result[0] if result else 0
        except Exception:
            return 0
        finally:
            conn.close()

    def get_connection(self) -> duckdb.DuckDBPyConnection:
        """Return a DuckDB connection for querying."""
        return self._get_duckdb_connection()
