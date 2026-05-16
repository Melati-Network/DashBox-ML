#!/usr/bin/env python
"""Run DuckDB ingestion for all cities or a single city.

Usage:
    python scripts/run_ingestion.py --config config/config.yaml
    python scripts/run_ingestion.py --config config/config.yaml --city amsterdam
    python scripts/run_ingestion.py --config config/config.yaml --city amsterdam --full
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dashbox_ml.ingestion.duckdb_adapter import DuckDBIngestor
from dashbox_ml.utils.config import load_config

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Ingest SQLite city DBs into DuckDB")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--city", help="Ingest only this city")
    parser.add_argument("--full", action="store_true", help="Force full re-ingestion")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config(args.config)
    raw_data = Path(config.paths["raw_data"])
    duckdb_dir = Path("pipeline/db")
    registry_dir = Path("pipeline/registry")
    registry_dir.mkdir(parents=True, exist_ok=True)
    registry_path = registry_dir / "last_ingested.json"

    # Determine which cities to ingest
    if args.city:
        db_files = [raw_data / f"{args.city}.db"]
    else:
        db_files = sorted(raw_data.glob("*.db"))

    logger.info(f"Ingesting {len(db_files)} city DB(s) into {duckdb_dir}")

    total_appended = {}
    registry = {}
    if registry_path.exists():
        try:
            registry = json.loads(registry_path.read_text())
        except Exception:
            registry = {}

    for db_path in db_files:
        if not db_path.exists():
            logger.warning(f"DB not found: {db_path}")
            continue

        city = db_path.stem
        logger.info(f"{'='*40} {city} {'='*40}")

        ingestor = DuckDBIngestor(
            city=city,
            sqlite_path=db_path,
            duckdb_dir=duckdb_dir,
        )

        # Handle --full: delete existing DuckDB and re-ingest
        if args.full and ingestor.duckdb_path.exists():
            logger.info(f"  --full: removing existing {ingestor.duckdb_path}")
            ingestor.duckdb_path.unlink()

        results = ingestor.ingest_city()

        # Log results
        for table, n in results.items():
            if n == -1:
                logger.warning(f"  {table}: ERROR")
            elif n == 0:
                logger.info(f"  {table}: no new rows")
            else:
                total = ingestor.get_table_count(table)
                logger.info(f"  {table}: +{n:,} rows (total: {total:,})")

        total_appended[city] = sum(v for v in results.values() if v > 0)
        registry[city] = datetime.now(timezone.utc).isoformat()

    # Save registry
    with open(registry_path, "w") as f:
        json.dump(registry, f, indent=2)

    # Summary
    total_rows = sum(total_appended.values())
    logger.info(f"{'='*60}")
    logger.info(f"Ingestion complete: {total_rows:,} total rows appended")
    logger.info(f"Registry saved to {registry_path}")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    main()
