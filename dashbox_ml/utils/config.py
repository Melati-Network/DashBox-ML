"""Configuration loader for DashBox-ML."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


class Config:
    """Simple config container with dot-access."""

    def __init__(self, data: Dict[str, Any]):
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        return self._data

    @property
    def paths(self) -> Dict[str, str]:
        return self._data.get("paths", {})

    @property
    def models(self) -> Dict[str, Any]:
        return self._data.get("models", {})

    @property
    def training(self) -> Dict[str, Any]:
        return self._data.get("training", {})

    @property
    def inference(self) -> Dict[str, Any]:
        return self._data.get("inference", {})

    @property
    def backtest(self) -> Dict[str, Any]:
        return self._data.get("backtest", {})

    @property
    def features(self) -> Dict[str, Any]:
        return self._data.get("features", {})


def load_config(config_path: str = "config/config.yaml") -> Config:
    """Load main config from YAML."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return Config(data)


def load_cities(cities_path: str = "config/cities.yaml") -> Dict[str, Any]:
    """Load cities metadata from YAML."""
    path = Path(cities_path)
    if not path.exists():
        raise FileNotFoundError(f"Cities file not found: {cities_path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data


def resolve_path(path_str: str) -> Path:
    """Resolve a path string, expanding user and making absolute."""
    return Path(path_str).expanduser().resolve()
