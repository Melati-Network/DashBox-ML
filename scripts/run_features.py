#!/usr/bin/env python
"""Run the feature factory stage."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dashbox_ml.features.factory import FeatureFactory
from dashbox_ml.utils.config import load_config
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Run the feature factory stage")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config(args.config)
    labels_path = Path(config.paths["labels"]) / config.get("labels", {}).get("output_name", "labels.parquet")
    output_dir = config.paths["featured"]
    output_name = config.get("features", {}).get("output_name", "featured_v1.parquet")
    output_path = Path(output_dir) / output_name

    logger = logging.getLogger(__name__)
    logger.info(f"Loading labeled data from {labels_path}")
    labeled_df = pd.read_parquet(labels_path)

    factory = FeatureFactory(
        enabled_groups=config.get("features", {}).get("enabled_groups"),
    )

    featured_df = factory.transform(labeled_df)
    factory.save(featured_df, str(output_path))

    print(f"\n[OK] Features complete: {len(featured_df):,} rows x {len(featured_df.columns)} cols -> {output_path}")


if __name__ == "__main__":
    main()
