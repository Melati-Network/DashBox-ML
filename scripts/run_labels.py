#!/usr/bin/env python
"""Run the label generator stage."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dashbox_ml.labels.generator import LabelGenerator
from dashbox_ml.utils.config import load_config
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Run the label generator stage")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config(args.config)
    aligned_path = Path(config.paths["aligned"]) / config.get("aligner", {}).get("output_name", "aligned_snapshots.parquet")
    output_dir = config.paths["labels"]
    output_name = config.get("labels", {}).get("output_name", "labels.parquet")
    output_path = Path(output_dir) / output_name

    logger = logging.getLogger(__name__)
    logger.info(f"Loading aligned data from {aligned_path}")
    aligned_df = pd.read_parquet(aligned_path)

    gen = LabelGenerator(
        return_horizons=config.get("labels", {}).get("return_horizons", ["1h", "2h", "4h"]),
        drawdown_window=config.get("labels", {}).get("drawdown_window", "2h"),
        regime_thresholds=config.get("labels", {}).get("regime"),
    )

    labeled_df = gen.generate(aligned_df)
    gen.save(labeled_df, str(output_path))

    print(f"\n[OK] Labels complete: {len(labeled_df):,} rows -> {output_path}")


if __name__ == "__main__":
    main()
