#!/usr/bin/env python
"""Train per-city models.

Usage:
    python scripts/train_cities.py --config config/config.yaml
    python scripts/train_cities.py --config config/config.yaml --city amsterdam
    python scripts/train_cities.py --config config/config.yaml --city amsterdam --force
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dashbox_ml.training.orchestrator import MultiCityOrchestrator
from dashbox_ml.training.city_trainer import CityTrainer
from dashbox_ml.utils.config import load_config

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train per-city models")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--city", help="Train only this city")
    parser.add_argument("--force", action="store_true", help="Force retrain")
    parser.add_argument("--workers", type=int, default=None, help="Max parallel workers")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config(args.config)
    models_config = config.to_dict().get("models", {})
    training_config = config.to_dict().get("training", {})

    label_dir = Path("pipeline/labels")
    model_dir = Path("models")

    if args.city:
        # Single city (serial, no process pool overhead)
        label_path = label_dir / f"{args.city}_labels.parquet"
        if not label_path.exists():
            logger.error(f"Label cache not found: {label_path}")
            sys.exit(1)

        trainer = CityTrainer(
            city=args.city,
            label_cache_dir=label_dir,
            model_dir=model_dir,
            models_config=models_config,
            training_config=training_config,
        )
        registry = trainer.train_all(force=args.force)
        logger.info(f"Trained {len(registry)} models for {args.city}")
    else:
        # All cities (parallel)
        orch = MultiCityOrchestrator(
            label_cache_dir=label_dir,
            model_dir=model_dir,
            models_config=models_config,
            training_config=training_config,
            max_workers=args.workers,
        )
        results = orch.train_all(force=args.force)
        total_models = sum(len(r) for r in results.values())
        logger.info(f"Trained {total_models} models across {len(results)} cities")


if __name__ == "__main__":
    main()
