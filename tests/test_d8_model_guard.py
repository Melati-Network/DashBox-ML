"""D8 — model snapshot + registry/staleness guard (fast unit tests).

DEVELOPER_DEBT.md D8. Pure filesystem logic, no training — runs in
well under a second. Complements D10 (which exercises the live
pipeline); this isolates the guard's decision logic.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from dashbox_ml.training.model_guard import (
    StaleModelError,
    check_registry_health,
    snapshot_models,
)


def _touch(p: Path, mtime: float | None = None) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return p


def _registry(path: Path, entries: list, mtime: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2))
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


# ───────────────────────────── snapshot ──────────────────────────────
def test_snapshot_noop_when_absent_or_empty(tmp_path: Path):
    md = tmp_path / "baseline_v1"
    assert snapshot_models(md, retain=3) is None          # absent
    md.mkdir()
    assert snapshot_models(md, retain=3) is None           # empty


def test_snapshot_copies_and_retains(tmp_path: Path):
    md = tmp_path / "baseline_v1"
    _touch(md / "m1.pkl")
    _touch(md / "registry.json")

    snaps = []
    for _ in range(5):
        dest = snapshot_models(md, retain=3)
        assert dest is not None and dest.exists()
        assert (dest / "m1.pkl").exists()                  # content copied
        snaps.append(dest)
        time.sleep(0.01)                                   # distinct stamps

    snap_root = md.parent / "_snapshots"
    kept = sorted(snap_root.glob("baseline_v1_*"))
    assert len(kept) == 3, f"retention should keep 3, kept {len(kept)}"
    # the 3 newest are kept
    assert {p.name for p in kept} == {p.name for p in snaps[-3:]}


# ─────────────────────────── health check ────────────────────────────
def test_health_missing_registry_raises(tmp_path: Path):
    with pytest.raises(StaleModelError):
        check_registry_health(tmp_path / "nope.json", tmp_path)


def test_health_no_active_raises(tmp_path: Path):
    reg = _registry(tmp_path / "registry.json",
                     [{"model_name": "m1", "is_active": 0,
                       "file_path": "m1.pkl"}])
    with pytest.raises(StaleModelError):
        check_registry_health(reg, tmp_path)


def test_health_missing_artifact_always_raises(tmp_path: Path):
    reg = _registry(tmp_path / "registry.json",
                     [{"model_name": "m1", "is_active": 1,
                       "file_path": str(tmp_path / "m1.pkl")}])  # no file
    with pytest.raises(StaleModelError):
        check_registry_health(reg, tmp_path, strict=False)


def test_health_ok_when_model_newer_than_data(tmp_path: Path):
    data = _touch(tmp_path / "featured.parquet", mtime=1000)
    pkl = _touch(tmp_path / "m1.pkl", mtime=2000)            # newer than data
    reg = _registry(tmp_path / "registry.json",
                    [{"model_name": "m1", "is_active": 1,
                      "file_path": str(pkl)}], mtime=3000)    # newer than pkl
    problems = check_registry_health(reg, tmp_path,
                                     data_ref_path=data, strict=True)
    assert problems == [], f"expected healthy, got {problems}"


def test_health_stale_vs_data_soft_then_strict(tmp_path: Path):
    pkl = _touch(tmp_path / "m1.pkl", mtime=1000)            # OLDER than data
    data = _touch(tmp_path / "featured.parquet", mtime=2000)
    reg = _registry(tmp_path / "registry.json",
                    [{"model_name": "m1", "is_active": 1,
                      "file_path": str(pkl)}], mtime=3000)

    # soft: warns, returns problems, does NOT raise
    problems = check_registry_health(reg, tmp_path,
                                     data_ref_path=data, strict=False)
    assert any("STALE" in p for p in problems)

    # strict: same condition now refuses
    with pytest.raises(StaleModelError):
        check_registry_health(reg, tmp_path,
                              data_ref_path=data, strict=True)


def test_health_artifact_newer_than_registry_is_flagged(tmp_path: Path):
    reg = _registry(tmp_path / "registry.json",
                    [{"model_name": "m1", "is_active": 1,
                      "file_path": str(tmp_path / "m1.pkl")}], mtime=1000)
    _touch(tmp_path / "m1.pkl", mtime=5000)                  # newer than reg
    problems = check_registry_health(reg, tmp_path, strict=False)
    assert any("inconsistent" in p for p in problems)


def test_health_empty_or_directory_path_raises(tmp_path: Path):
    # D21 empty file_path check
    reg1 = _registry(tmp_path / "registry1.json",
                     [{"model_name": "m1", "is_active": 1,
                       "file_path": ""}])
    with pytest.raises(StaleModelError):
        check_registry_health(reg1, tmp_path)

    # D21 directory path check
    reg2 = _registry(tmp_path / "registry2.json",
                     [{"model_name": "m2", "is_active": 1,
                       "file_path": str(tmp_path)}])  # directory exists
    with pytest.raises(StaleModelError):
        check_registry_health(reg2, tmp_path)

