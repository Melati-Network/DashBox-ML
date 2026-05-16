"""Model registry: track, version, and promote models."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Simple JSON-based model registry."""

    def __init__(self, registry_path: str):
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.entries: List[Dict] = self._load()

    def _load(self) -> List[Dict]:
        if self.registry_path.exists():
            with open(self.registry_path, "r") as f:
                return json.load(f)
        return []

    def _save(self) -> None:
        with open(self.registry_path, "w") as f:
            json.dump(self.entries, f, indent=2, default=str)

    def register(
        self,
        model_name: str,
        model_version: str,
        target_label: str,
        metrics: Dict,
        file_path: str,
        feature_count: int,
        params: Optional[Dict] = None,
        model_type: Optional[str] = None,
    ) -> Dict:
        """Register a new model entry."""
        entry = {
            "model_id": len(self.entries) + 1,
            "model_name": model_name,
            "model_version": model_version,
            "target_label": target_label,
            "model_type": model_type,
            "metrics": metrics,
            "file_path": file_path,
            "feature_count": feature_count,
            "params": params or {},
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "is_active": 0,
        }
        self.entries.append(entry)
        self._save()
        logger.info(f"Registered model {model_name} v{model_version} (id={entry['model_id']})")
        return entry

    def get_active(self, model_name: str) -> Optional[Dict]:
        """Get the active model entry for a given model name."""
        for entry in reversed(self.entries):
            if entry["model_name"] == model_name and entry["is_active"] == 1:
                return entry
        return None

    def promote(self, model_id: int) -> bool:
        """Promote a model to active. Deactivate previous active version."""
        entry = next((e for e in self.entries if e["model_id"] == model_id), None)
        if not entry:
            logger.warning(f"Model id {model_id} not found")
            return False

        # Deactivate previous
        for e in self.entries:
            if e["model_name"] == entry["model_name"]:
                e["is_active"] = 0

        entry["is_active"] = 1
        self._save()
        logger.info(f"Promoted {entry['model_name']} v{entry['model_version']} to active")
        return True

    def auto_promote(self, model_name: str, metric_key: str = "test_rmse", higher_is_better: bool = False) -> Optional[Dict]:
        """Auto-promote the best model for a given name based on a metric."""
        candidates = [e for e in self.entries if e["model_name"] == model_name]
        if not candidates:
            return None

        def score(e):
            val = e.get("metrics", {}).get(metric_key)
            return val if val is not None else (float("-inf") if higher_is_better else float("inf"))

        best = max(candidates, key=score) if higher_is_better else min(candidates, key=score)
        self.promote(best["model_id"])
        return best

    def list_models(self, model_name: Optional[str] = None) -> List[Dict]:
        """List all or filtered model entries."""
        if model_name:
            return [e for e in self.entries if e["model_name"] == model_name]
        return self.entries.copy()
