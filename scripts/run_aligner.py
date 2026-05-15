#!/usr/bin/env python
"""Run the aligner stage: read 51 city DBs -> aligned_snapshots.parquet."""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dashbox_ml.aligner import Aligner
from dashbox_ml.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Run the aligner stage")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config(args.config)
    raw_data = config.paths["raw_data"]
    output_dir = config.paths["aligned"]
    output_name = config.get("aligner", {}).get("output_name", "aligned_snapshots.parquet")
    output_path = Path(output_dir) / output_name

    aligner = Aligner(
        raw_data_path=raw_data,
        observation_window_minutes=config.get("data", {}).get("observation_window_minutes", 2),
    )

    df = aligner.process_all(chunk_size=config.get("aligner", {}).get("chunk_size_cities", 10))
    aligner.save(df, str(output_path))

    print(f"\n[OK] Aligner complete: {len(df):,} rows -> {output_path}")


if __name__ == "__main__":
    main()
