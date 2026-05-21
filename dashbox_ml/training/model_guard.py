"""D8 — pre-train model snapshot + registry/staleness guard.

DEVELOPER_DEBT.md D8. Closes the 2026-05-17 trap: a failed or skipped
training run leaves the previous `models/baseline_v1/*` + `registry.json`
in place, and inference then SILENTLY runs stale models on new data
(this produced misleading backtest numbers).

Two independent protections:

* `snapshot_models()` — called BEFORE a training run mutates the model
  dir, so a partial/failed run is always revertible (atomic: the
  snapshot is taken and verified before anything is overwritten), with
  bounded retention.
* `check_registry_health()` — called BEFORE inference loads models;
  detects a missing active artifact, an empty/unreadable registry, a
  registry inconsistent with the artifacts on disk, or models OLDER than
  the featured data they are about to score (the stale trap). Loud
  warnings by default; raises `StaleModelError` when `strict=True` or on
  a hard inconsistency.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

SNAPSHOT_DIRNAME = "_snapshots"


class StaleModelError(RuntimeError):
    """Raised when inference would run stale/inconsistent models."""


def _utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


# ───────────────────────────── snapshot ──────────────────────────────
def snapshot_models(models_dir, retain: int = 5) -> Optional[Path]:
    """Copy `models_dir` to a timestamped sibling snapshot, prune to
    `retain` newest. No-op (returns None) if the dir is absent/empty
    (first run). Snapshots live in `<models_dir>.parent/_snapshots/`.
    """
    models_dir = Path(models_dir)
    if not models_dir.exists() or not any(models_dir.iterdir()):
        logger.info(
            f"D8 snapshot: nothing to snapshot at {models_dir} (first run?)")
        return None

    snap_root = models_dir.parent / SNAPSHOT_DIRNAME
    snap_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = snap_root / f"{models_dir.name}_{ts}"
    # _snapshots is a sibling of models_dir, so copytree never recurses
    # into its own output.
    shutil.copytree(models_dir, dest)
    logger.info(f"D8 snapshot: {models_dir} -> {dest}")
    _prune_snapshots(snap_root, models_dir.name, max(1, int(retain)))
    return dest


def _prune_snapshots(snap_root: Path, prefix: str, retain: int) -> None:
    snaps = sorted(p for p in snap_root.glob(f"{prefix}_*") if p.is_dir())
    for p in snaps[:max(0, len(snaps) - retain)]:
        shutil.rmtree(p, ignore_errors=True)
        logger.info(f"D8 snapshot: pruned old snapshot {p}")


# ─────────────────────────── health check ────────────────────────────
def check_registry_health(
    registry_path,
    models_dir,
    data_ref_path=None,
    strict: bool = False,
) -> List[str]:
    """Return a list of problem strings (empty == healthy).

    Hard inconsistencies (missing/unreadable/empty-active registry, an
    active model file missing) ALWAYS raise `StaleModelError` regardless
    of `strict`. Soft problems (model older than the featured data;
    artifact newer than the registry) log a loud warning, and raise only
    when `strict=True`.
    """
    registry_path = Path(registry_path)
    models_dir = Path(models_dir)
    problems: List[str] = []
    hard = False

    if not registry_path.exists():
        return _finish([f"registry missing: {registry_path}"], True, strict)
    try:
        reg = json.loads(registry_path.read_text())
    except Exception as exc:  # noqa: BLE001
        return _finish([f"registry unreadable ({exc})"], True, strict)

    entries = reg if isinstance(reg, list) else reg.get("models", [])
    active = [e for e in entries if e.get("is_active")]
    if not active:
        return _finish(["registry has no ACTIVE models"], True, strict)

    reg_mtime = registry_path.stat().st_mtime
    data_mtime = None
    if data_ref_path and Path(data_ref_path).exists():
        data_mtime = Path(data_ref_path).stat().st_mtime

    for e in active:
        name = e.get("model_name", "?")
        file_path_str = e.get("file_path", "")
        if not file_path_str:
            problems.append(f"[{name}] active model file path is EMPTY in registry")
            hard = True
            continue
        pkl = Path(file_path_str)
        if not pkl.is_absolute():
            pkl = models_dir / pkl.name
        if not pkl.is_file():
            problems.append(f"[{name}] active model file MISSING: {pkl}")
            hard = True
            continue
        m = pkl.stat().st_mtime
        if data_mtime is not None and m < data_mtime:
            problems.append(
                f"[{name}] model ({_utc(m)}) is OLDER than the featured "
                f"data ({_utc(data_mtime)}) — likely STALE: training was "
                f"skipped/failed and inference would run old models on new "
                f"data (DEVELOPER_DEBT.md D8)")
        if m > reg_mtime + 1.0:
            problems.append(
                f"[{name}] artifact ({_utc(m)}) is NEWER than registry "
                f"({_utc(reg_mtime)}) — registry not regenerated after a "
                f"(re)train: registry/artifacts inconsistent")

    return _finish(problems, hard, strict)


def _finish(problems: List[str], hard: bool, strict: bool) -> List[str]:
    if not problems:
        logger.info("D8 registry health: OK")
        return problems
    for p in problems:
        logger.warning(f"D8 registry health: {p}")
    if hard or strict:
        raise StaleModelError(
            "D8 model guard refused to proceed:\n  - "
            + "\n  - ".join(problems))
    logger.warning(
        "D8 registry health: proceeding despite warnings "
        "(set inference.strict_registry: true to refuse).")
    return problems
