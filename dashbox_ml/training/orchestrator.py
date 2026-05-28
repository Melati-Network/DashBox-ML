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
    """Worker function for process pool. Must be top-level for pickleability.

    Returns a structured outcome so the orchestrator can distinguish:
      * trained: dict of newly-trained model registry entries
      * skipped_existing: model files on disk (success no-op)
      * skipped_insufficient: not enough data to train
      * failed: training raised

    Also (re)configures logging at INFO level. On Windows ProcessPoolExecutor
    uses 'spawn', so workers start in a fresh interpreter and inherit no
    handlers from the parent — without this call, every `logger.info(...)`
    from CityTrainer (e.g. "already exists, skipping") was silently dropped.
    """
    import logging as _logging
    if not _logging.getLogger().handlers:
        _logging.basicConfig(
            level=_logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )

    trainer = CityTrainer(
        city=city,
        label_cache_dir=label_cache_dir,
        model_dir=model_dir,
        models_config=models_config,
        training_config=training_config,
    )
    trained = trainer.train_all(force=force)
    return {
        "trained": trained,
        "skipped_existing": list(trainer.skipped_existing),
        "skipped_insufficient": list(trainer.skipped_insufficient),
        "failed": list(trainer.failed),
    }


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
        """Train all cities. Returns NEWLY-TRAINED entries per city.

        Cities whose models were all up-to-date (force=False, all models on
        disk) are NOT in the returned dict — but they ARE counted in the
        terminal summary as `up_to_date`. This distinction matters because
        a no-op run (everything already trained) is success, not failure.
        """
        if cities is None:
            cities = self._discover_cities()

        if not cities:
            logger.warning("No cities found to train")
            return {}

        cities = sorted(cities)  # deterministic order
        logger.info(f"Training {len(cities)} cities with {self.max_workers} workers")

        results: Dict[str, Dict] = {}
        up_to_date: List[str] = []
        insufficient: List[str] = []
        partial_or_failed: List[str] = []
        crashed: List[str] = []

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
                    outcome = future.result()
                    trained = outcome.get("trained", {})
                    skipped_e = outcome.get("skipped_existing", [])
                    skipped_i = outcome.get("skipped_insufficient", [])
                    failed_m = outcome.get("failed", [])

                    if trained:
                        results[city] = trained
                        parts = [f"trained {len(trained)}"]
                        if skipped_e:
                            parts.append(f"{len(skipped_e)} already existed")
                        if skipped_i:
                            parts.append(f"{len(skipped_i)} insufficient")
                        if failed_m:
                            parts.append(f"{len(failed_m)} failed")
                            partial_or_failed.append(city)
                        logger.info(f"[{city}] Training complete: {', '.join(parts)}")
                    elif skipped_e and not skipped_i and not failed_m:
                        up_to_date.append(city)
                        logger.info(
                            f"[{city}] All {len(skipped_e)} models up to date "
                            f"(use --force to retrain)"
                        )
                    else:
                        # Genuine non-success: no new training and there's a
                        # data or training error to surface.
                        reasons = []
                        if skipped_i:
                            reasons.append(f"{len(skipped_i)} insufficient")
                        if failed_m:
                            reasons.append(f"{len(failed_m)} failed")
                        if not reasons:
                            reasons.append("unknown (no labels?)")
                        logger.warning(
                            f"[{city}] No models trained ({', '.join(reasons)})"
                        )
                        if skipped_i:
                            insufficient.append(city)
                        if failed_m:
                            partial_or_failed.append(city)
                except Exception as e:
                    logger.error(f"[{city}] Training crashed: {e}")
                    crashed.append(city)

        elapsed = time.time() - start
        logger.info(
            f"Training complete in {elapsed:.1f}s: "
            f"trained={len(results)}, up_to_date={len(up_to_date)}, "
            f"insufficient={len(insufficient)}, "
            f"failed={len(partial_or_failed)}, crashed={len(crashed)}"
        )
        if crashed:
            logger.warning(f"Crashed cities: {crashed}")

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
