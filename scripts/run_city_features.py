#!/usr/bin/env python
"""Run per-city feature computation with incremental caching.

Usage:
    python scripts/run_city_features.py --config config/config.yaml
    python scripts/run_city_features.py --config config/config.yaml --city amsterdam
    python scripts/run_city_features.py --config config/config.yaml --city amsterdam --full
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dashbox_ml.features.city_engine import CityFeatureEngine
from dashbox_ml.utils.config import load_config

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Compute per-city features")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--city", help="Process only this city")
    parser.add_argument("--full", action="store_true", help="Force full recompute")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config(args.config)
    duckdb_dir = Path("pipeline/db")
    cache_dir = Path("pipeline/features")
    registry_dir = Path("pipeline/registry")

    cache_dir.mkdir(parents=True, exist_ok=True)
    registry_dir.mkdir(parents=True, exist_ok=True)

    # Determine cities to process
    if args.city:
        cities = [args.city]
    else:
        # Find all cities with DuckDB files
        db_files = sorted(duckdb_dir.glob("*.duckdb"))
        cities = [p.stem for p in db_files]

    if not cities:
        logger.error(f"No DuckDB files found in {duckdb_dir}")
        sys.exit(1)

    logger.info(f"Processing features for {len(cities)} city(ies)")

    total_rows = 0
    for city in cities:
        duckdb_path = duckdb_dir / f"{city}.duckdb"
        if not duckdb_path.exists():
            logger.warning(f"[{city}] DuckDB not found: {duckdb_path}")
            continue

        engine = CityFeatureEngine(
            city=city,
            duckdb_path=duckdb_path,
            cache_dir=cache_dir,
            registry_dir=registry_dir,
            observation_window_minutes=config.to_dict().get("data", {}).get(
                "observation_window_minutes", 6
            ),
        )
        n = engine.run(force_full=args.full)
        total_rows += n

    logger.info(f"{'='*60}")
    logger.info(f"Feature computation complete: {total_rows:,} total rows written")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    main()
