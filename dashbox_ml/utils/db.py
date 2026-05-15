"""Database utilities for reading per-city SQLite DBs."""

import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


def get_city_dbs(raw_data_path: str) -> List[Path]:
    """Return sorted list of city DB file paths."""
    path = Path(raw_data_path)
    return sorted(path.glob("*.db"))


def read_table(db_path: Path, table_name: str) -> pd.DataFrame:
    """Read an entire table from a SQLite DB into a DataFrame."""
    conn = sqlite3.connect(str(db_path))
    try:
        df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
    finally:
        conn.close()
    return df


def read_tables(db_path: Path, tables: List[str]) -> Dict[str, pd.DataFrame]:
    """Read multiple tables from a single DB."""
    result = {}
    conn = sqlite3.connect(str(db_path))
    try:
        for table in tables:
            result[table] = pd.read_sql_query(f"SELECT * FROM {table}", conn)
    finally:
        conn.close()
    return result


def get_db_schema(db_path: Path) -> Dict[str, List[Tuple]]:
    """Return schema info for all tables in a DB."""
    conn = sqlite3.connect(str(db_path))
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall()]
        schema = {}
        for table in tables:
            cursor.execute(f"PRAGMA table_info({table})")
            schema[table] = cursor.fetchall()
    finally:
        conn.close()
    return schema
