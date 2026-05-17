"""D7 — corrupt-city-DB detector (fast, deterministic).

DEVELOPER_DEBT.md D7. Asserts `analyze_ingestion._integrity_problem`
flags a malformed SQLite image (the taipei failure mode: schema opens
fine, the `ticks` b-tree is broken) and passes a healthy DB. Pure
filesystem, well under a second.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import analyze_ingestion as ai  # noqa: E402


def _make_db(path: Path, rows: int = 600) -> None:
    c = sqlite3.connect(path)
    c.execute("PRAGMA page_size=512")            # many pages → corruptible
    c.execute("CREATE TABLE ticks (id INTEGER PRIMARY KEY, side TEXT, "
              "best_bid REAL, best_ask REAL, payload TEXT)")
    c.executemany(
        "INSERT INTO ticks (side,best_bid,best_ask,payload) VALUES "
        "('YES',0.1,0.2,?)", [(f"row-{i}-{'x'*40}",) for i in range(rows)])
    c.commit()
    c.close()


def test_healthy_db_is_not_flagged(tmp_path: Path):
    db = tmp_path / "good.db"
    _make_db(db)
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        assert ai._integrity_problem(conn) is None
    finally:
        conn.close()


def test_malformed_db_is_detected(tmp_path: Path):
    db = tmp_path / "bad.db"
    _make_db(db)
    size = db.stat().st_size
    # Preserve page 1 (schema root) so connect()/table-list still work —
    # exactly the taipei mode — but shred the data/index pages after it.
    with open(db, "r+b") as f:
        f.seek(512)
        f.write(b"\x00" * (size // 2))

    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        # schema must still be readable (mirrors taipei: connect OK)
        tabs = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")]
        assert "ticks" in tabs, "precondition: schema page must survive"
        prob = ai._integrity_problem(conn)
        assert prob is not None, "corruption not detected"
        assert ("quick_check" in prob or "unreadable" in prob
                or "malformed" in prob), prob
    finally:
        conn.close()


def test_analyze_city_status_corrupt(tmp_path: Path):
    """End-to-end: analyze_city must return status == 'CORRUPT'."""
    db = tmp_path / "taipei.db"
    _make_db(db)
    size = db.stat().st_size
    with open(db, "r+b") as f:
        f.seek(512)
        f.write(b"\x00" * (size // 2))

    d = ai.analyze_city(db)
    assert d["status"] == "CORRUPT", d
    assert d["issues"], "CORRUPT must carry a diagnostic message"
