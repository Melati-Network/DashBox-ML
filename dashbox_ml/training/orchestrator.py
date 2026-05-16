"""MultiCityOrchestrator: parallel per-city training with RAM guard.

Phase 4 of DuckDB + Per-City refactor.
"""

import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import psutil

from dashbox_ml.training.city_trainer import CityTrainer
from dashbox_ml.utils.config import load_config

logger = logging.getLogger(__name__)

# RAM thresholds — conservative for 1-year data span with lazy generators
RAM_PER_WORKER_GB = 3.5
RAM_MIN_AVAILABLE_GB = 2.0
MAX_WORKERS_CAP = 3


def _train_city_worker(
    city: str,
    label_cache_dir: Path,
    model_dir: Path,
    models_config: Dict,
    training_config: Dict,
    force: bool = False,
) -> Dict:
    """Worker function for process pool. Must be top-level for pickleability."""
    trainer = CityTrainer(
        city=city,
        label_cache_dir=label_cache_dir,
        model_dir=model_dir,
        models_config=models_config,
        training_config=training_config,
    )
    return trainer.train_all(force=force)


class MultiCityOrchestrator:
    """Orchestrate training for multiple cities in parallel."""

    def __init__(
        self,
        label_cache_dir: Path,
        model_dir: Path,
        models_config: Dict,
        training_config: Dict,
        max_workers: Optional[int] = None,
    ):
        self.label_cache_dir = Path(label_cache_dir)
        self.model_dir = Path(model_dir)
        self.models_config = models_config
        self.training_config = training_config

        # Auto-calculate max_workers from available RAM
        if max_workers is None:
            available_gb = psutil.virtual_memory().available / (1024 ** 3)
            max_workers = max(1, int(available_gb // RAM_PER_WORKER_GB))
            # Cap at CPU count for sanity, then at hard cap
            max_workers = min(max_workers, psutil.cpu_count(logical=False) or 4)
            max_workers = min(max_workers, MAX_WORKERS_CAP)
            logger.info(f"Auto-detected max_workers={max_workers} (available RAM={available_gb:.1f} GB)")
        self.max_workers = max_workers

    def train_all(
        self,
        cities: Optional[List[str]] = None,
        force: bool = False,
    ) -> Dict[str, Dict]:
        """Train all cities. Returns aggregated registry."""
        if cities is None:
            cities = self._discover_cities()

        if not cities:
            logger.warning("No cities found to train")
            return {}

        cities = sorted(cities)  # deterministic order
        logger.info(f"Training {len(cities)} cities with {self.max_workers} workers")

        results = {}
        failed = []

        # RAM guard: if available RAM < threshold, wait
        self._wait_for_ram()

        start = time.time()
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(
                    _train_city_worker,
                    city,
                    self.label_cache_dir,
                    self.model_dir,
                    self.models_config,
                    self.training_config,
                    force,
                ): city
                for city in cities
            }

            for future in as_completed(futures):
                city = futures[future]
                try:
                    registry = future.result()
                    if registry:
                        results[city] = registry
                        logger.info(f"[{city}] Training complete ({len(registry)} models)")
                    else:
                        logger.warning(f"[{city}] No models trained")
                except Exception as e:
                    logger.error(f"[{city}] Training failed: {e}")
                    failed.append(city)

        elapsed = time.time() - start
        logger.info(
            f"Training complete: {len(results)}/{len(cities)} cities succeeded "
            f"({len(failed)} failed) in {elapsed:.1f}s"
        )
        if failed:
            logger.warning(f"Failed cities: {failed}")

        return results

    def _discover_cities(self) -> List[str]:
        """Discover cities from label cache files."""
        files = sorted(self.label_cache_dir.glob("*_labels.parquet"))
        return [p.stem.replace("_labels", "") for p in files]

    def _wait_for_ram(self) -> None:
        """Pause until sufficient RAM is available."""
        while True:
            available_gb = psutil.virtual_memory().available / (1024 ** 3)
            if available_gb >= RAM_MIN_AVAILABLE_GB:
                break
            logger.warning(
                f"Low RAM: {available_gb:.1f} GB available (< {RAM_MIN_AVAILABLE_GB} GB). "
                f"Waiting 5s..."
            )
            time.sleep(5)
