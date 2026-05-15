#!/usr/bin/env python
"""Run the training stage."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from dashbox_ml.training.trainer import Trainer
from dashbox_ml.utils.config import load_config


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config("config/config.yaml")
    featured_path = Path(config.paths["featured"]) / config.get("features", {}).get("output_name", "featured_v1.parquet")
    models_dir = Path(config.paths["models"]) / config.get("models", {}).get("baseline_dir", "baseline_v1")

    logger = logging.getLogger(__name__)
    logger.info(f"Loading featured data from {featured_path}")
    df = pd.read_parquet(featured_path)

    # Time split
    split_ratio = config.get("training", {}).get("time_split_ratio", 0.7)
    train_df, test_df = None, None

    # Train M1: Temperature Regression
    if config.get("models", {}).get("enabled", {}).get("m1_temp_regression", True):
        logger.info("=" * 60)
        logger.info("Training M1: Temperature Regression")
        logger.info("=" * 60)

        m1_config = config.get("models", {}).get("m1_temp_regression", {})
        trainer = Trainer(
            model_name=m1_config.get("model_name", "m1_temp_regression"),
            target_col="label_actual_temp_c",
            model_type="regression",
            params={k: v for k, v in m1_config.items() if k != "model_name"},
            seed=config.get("training", {}).get("seed", 42),
        )

        train_df, test_df = trainer.time_split(df, split_ratio=split_ratio)
        metrics = trainer.train(train_df, test_df)

        print(f"\n[M1] Temperature Regression Results:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

        print(f"\n  Top 10 features:")
        for _, row in trainer.feature_importance.head(10).iterrows():
            print(f"    {row['feature']}: {row['importance']:.1f}")

        trainer.save(str(models_dir))

    # Train M2: Winning Bin Classification
    if config.get("models", {}).get("enabled", {}).get("m2_winning_bin", True):
        logger.info("=" * 60)
        logger.info("Training M2: Winning Bin Classification")
        logger.info("=" * 60)

        m2_config = config.get("models", {}).get("m2_winning_bin", {})
        trainer2 = Trainer(
            model_name=m2_config.get("model_name", "m2_winning_bin"),
            target_col="winning_bin",
            model_type="multiclass",
            params={k: v for k, v in m2_config.items() if k != "model_name"},
            seed=config.get("training", {}).get("seed", 42),
        )

        if train_df is None:
            train_df, test_df = trainer2.time_split(df, split_ratio=split_ratio)

        metrics2 = trainer2.train(train_df, test_df)

        print(f"\n[M2] Winning Bin Classification Results:")
        for k, v in metrics2.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

        trainer2.save(str(models_dir))

    print(f"\n[OK] Training complete. Models saved to {models_dir}")


if __name__ == "__main__":
    main()
