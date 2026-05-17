#!/usr/bin/env python
"""Run the training stage for all enabled models."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from dashbox_ml.training import MultiTrainer, ModelRegistry
from dashbox_ml.training.model_guard import snapshot_models
from dashbox_ml.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Run the training stage")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config(args.config)
    featured_path = Path(config.paths["featured"]) / config.get("features", {}).get("output_name", "featured_v1.parquet")
    models_dir = Path(config.paths["models"]) / config.get("models", {}).get("baseline_dir", "baseline_v1")
    registry_path = models_dir / "registry.json"

    logger = logging.getLogger(__name__)
    logger.info(f"Loading featured data from {featured_path}")
    df = pd.read_parquet(featured_path)

    # Calculate data span for guard logic
    n_days = (df["timestamp"].max() - df["timestamp"].min()).days
    logger.info(f"Data span: {n_days} days")

    # D8: snapshot existing models BEFORE training overwrites them, so a
    # failed/partial run is revertible (atomic — taken before any mutation).
    retain = config.get("training", {}).get("snapshot_retain", 5)
    snapshot_models(models_dir, retain=retain)

    multi = MultiTrainer(config.to_dict())
    manifest = multi.train_all(df)

    # Register all trained models
    registry = ModelRegistry(str(registry_path))
    metric_map = {
        "regression": ("test_rmse", False),
        "binary": ("test_auc", True),
        "multiclass": ("test_accuracy", True),
    }
    for item in manifest:
        registry.register(
            model_name=item["model_name"],
            model_version="v1",
            target_label=item["target_col"],
            metrics=item["metrics"],
            file_path=str(Path(item["artifact_dir"]) / f"{item['model_name']}.pkl"),
            feature_count=item.get("num_features", 0),
            model_type=item.get("model_type"),
        )
        # Auto-promote using correct metric for model type
        model_type = item.get("model_type", "regression")
        metric_key, higher_is_better = metric_map.get(model_type, ("test_rmse", False))
        registry.auto_promote(item["model_name"], metric_key=metric_key, higher_is_better=higher_is_better)

    print(f"\n[OK] Training complete. {len(manifest)} models trained.")
    print(f"Registry: {registry_path}")
    for item in manifest:
        print(f"  - {item['model_name']} ({item['model_type']}) -> {item['artifact_dir']}")


if __name__ == "__main__":
    main()
