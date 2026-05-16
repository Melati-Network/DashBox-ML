"""InferenceDispatcher: route rows to per-city inference engines.

Phase 5 of DuckDB + Per-City refactor.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from dashbox_ml.inference.city_engine import CityInferenceEngine

logger = logging.getLogger(__name__)


class InferenceDispatcher:
    """Dispatch inference requests to per-city engines.

    Maintains an in-memory cache of CityInferenceEngine instances.
    Missing city models → warning + neutral decision (NO_TRADE).

    Memory note:
        Each city loads its M1-M8 models into RAM. For ~60 cities this can
        exceed available memory. Use max_cached_cities to limit cache size,
        or call unload() / clear_cache() after batch processing.
    """

    def __init__(
        self,
        model_dir: Path,
        config: Optional[Dict] = None,
        max_cached_cities: Optional[int] = None,
    ):
        self.model_dir = Path(model_dir)
        self.config = config or {}
        self.max_cached_cities = max_cached_cities
        self._engines: Dict[str, CityInferenceEngine] = {}

    def _get_engine(self, city: str) -> Optional[CityInferenceEngine]:
        """Get or create a CityInferenceEngine for a city.

        If max_cached_cities is set and exceeded, evicts the oldest engine
        (simple FIFO) before loading the new one.
        """
        if city in self._engines:
            return self._engines[city]

        # Evict oldest engine if cache is full
        if self.max_cached_cities and len(self._engines) >= self.max_cached_cities:
            oldest = next(iter(self._engines))
            logger.info(
                f"Cache full ({self.max_cached_cities}), evicting {oldest} to load {city}"
            )
            self.unload(oldest)

        engine = CityInferenceEngine(city, self.model_dir, self.config)
        if not engine.is_ready():
            logger.warning(f"[{city}] No inference models available")
            return None

        self._engines[city] = engine
        return engine

    def unload(self, city: str) -> None:
        """Unload a city's models from memory."""
        if city in self._engines:
            del self._engines[city]
            logger.info(f"[{city}] Unloaded from inference cache")

    def clear_cache(self) -> None:
        """Unload all cities from memory."""
        count = len(self._engines)
        self._engines.clear()
        logger.info(f"Cleared {count} cities from inference cache")

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run predictions for all rows, grouped by city.

        Returns a DataFrame with prediction columns.
        Rows for missing cities are returned unchanged (no pred_* columns).
        """
        if df.empty:
            return df.copy()

        if "city" not in df.columns:
            logger.error("Input DataFrame missing 'city' column")
            return df.copy()

        # Group by city
        results = []
        for city, group in df.groupby("city"):
            engine = self._get_engine(city)
            if engine is None:
                logger.warning(f"[{city}] Skipping {len(group)} rows (no models)")
                results.append(group)
                continue
            try:
                pred = engine.predict(group)
                results.append(pred)
            except Exception as e:
                logger.error(f"[{city}] Prediction failed: {e}")
                results.append(group)

        return pd.concat(results, ignore_index=True)

    def fuse(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run fusion on predictions grouped by city.

        Uses each city's own FusionEngine config. For rows without predictions,
        they are dropped (fusion requires pred_* columns).
        """
        if df.empty:
            return df.copy()

        if "city" not in df.columns:
            return df.copy()

        results = []
        for city, group in df.groupby("city"):
            engine = self._get_engine(city)
            if engine is None:
                continue
            try:
                fused = engine.fuse(group)
                results.append(fused)
            except Exception as e:
                logger.error(f"[{city}] Fusion failed: {e}")

        if not results:
            return pd.DataFrame()

        return pd.concat(results, ignore_index=True)

    def generate_decisions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Full pipeline: predict + fuse per city. Returns BUY_YES decisions."""
        if df.empty:
            return df.copy()

        # Sprint 6 guard: filter to HIGH markets only
        non_high = df["market_type"].str.lower() != "high"
        n_non_high = non_high.sum()
        if n_non_high > 0:
            logger.warning(
                f"Filtering out {n_non_high:,} non-HIGH market rows"
            )
            df = df[~non_high].copy()

        if df.empty:
            return df

        # Group by city and run full pipeline
        results = []
        for city, group in df.groupby("city"):
            engine = self._get_engine(city)
            if engine is None:
                logger.warning(f"[{city}] No models, skipping {len(group)} rows")
                continue
            try:
                decisions = engine.generate_decisions(group)
                results.append(decisions)
            except Exception as e:
                logger.error(f"[{city}] Decision generation failed: {e}")

        if not results:
            return pd.DataFrame()

        combined = pd.concat(results, ignore_index=True)
        return combined

    def get_loaded_cities(self) -> List[str]:
        """Return list of cities with loaded models."""
        return list(self._engines.keys())

    def preload_all(self, cities: Optional[List[str]] = None) -> None:
        """Preload models for specified cities (or all discovered)."""
        if cities is None:
            cities = [p.name for p in self.model_dir.iterdir() if p.is_dir()]
        for city in cities:
            self._get_engine(city)
