#!/usr/bin/env python
"""Run per-city label computation with incremental caching.

Usage:
    python scripts/run_city_labels.py --config config/config.yaml
    python scripts/run_city_labels.py --config config/config.yaml --city amsterdam
    python scripts/run_city_labels.py --config config/config.yaml --city amsterdam --full
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dashbox_ml.labels.city_generator import CityLabelGenerator
from dashbox_ml.utils.config import load_config

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Compute per-city labels")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--city", help="Process only this city")
    parser.add_argument("--full", action="store_true", help="Force full recompute")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    duckdb_dir = Path("pipeline/db")
    feature_dir = Path("pipeline/features")
    label_dir = Path("pipeline/labels")
    registry_dir = Path("pipeline/registry")

    label_dir.mkdir(parents=True, exist_ok=True)
    registry_dir.mkdir(parents=True, exist_ok=True)

    # Determine cities to process
    if args.city:
        cities = [args.city]
    else:
        feature_files = sorted(feature_dir.glob("*_features.parquet"))
        cities = [p.stem.replace("_features", "") for p in feature_files]

    if not cities:
        logger.error(f"No feature caches found in {feature_dir}")
        sys.exit(1)

    logger.info(f"Processing labels for {len(cities)} city(ies)")

    total_rows = 0
    for city in cities:
        duckdb_path = duckdb_dir / f"{city}.duckdb"
        if not duckdb_path.exists():
            logger.warning(f"[{city}] DuckDB not found: {duckdb_path}")
            continue

        engine = CityLabelGenerator(
            city=city,
            duckdb_path=duckdb_path,
            feature_cache_dir=feature_dir,
            label_cache_dir=label_dir,
            registry_dir=registry_dir,
        )
        n = engine.run(force_full=args.full)
        total_rows += n

    logger.info(f"{'='*60}")
    logger.info(f"Label computation complete: {total_rows:,} total rows written")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    main()
