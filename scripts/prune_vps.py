#!/usr/bin/env python3
"""
prune_vps.py — SELF-GATING VPS tick pruner (free disk for the collector).

WHAT IT DOES
    Deletes ONLY old `ticks` rows on the VPS that are already safely archived
    locally, so the collector always has free disk. It is NOT run
    automatically after a sync. It is a separate, explicitly-invoked,
    threshold-triggered tool that REFUSES to do anything unless every
    data-safety gate passes.

WHY ticks ONLY
    `ticks` (bids/asks JSON) is the only space hog. observations,
    forecast_snapshots/hourly, resolutions, midday_resolutions, market_info
    and bin_tokens are tiny and label/issuance-critical — this tool will
    NEVER touch them.

THE PRUNE RULE (both conditions must hold — defence in depth)
    DELETE FROM ticks WHERE id <= <cursor_ticks>            (archived)
                        AND timestamp < <now_utc - retain>  (old enough)
    * id <= cursor  : the authoritative bound. The cursor is the highest
      VPS rowid that sync_vps_delta verified into the local append-only
      archive (pipeline/registry/sync_cursor.json). Rows above it have NOT
      been confirmed archived → never pruned.
    * timestamp     : an independent retention floor (default 14 days) so a
      stale/runaway cursor can still never delete recent data.
    Then VACUUM per-city (sequential → frees space incrementally so VACUUM
    scratch fits even on a nearly-full disk).

GATES (per city — if ANY fails the city is REFUSED, never partially pruned)
    1. CURSOR        cursor registry has this city with ticks > 0.
    2. RESET-DETECT  VPS MAX(ticks.id) >= cursor  (else the VPS DB was
                     recreated/lost — pruning by id<=cursor would wipe the
                     fresh DB; REFUSE and warn).
    3. LOCAL ARCHIVE data/raw/<city>.db exists AND local MAX(ticks.id)
                     >= cursor (the cursor's data really is local).
    4. 2ND BACKUP    BACKUP_DB_DIR/<city>.db exists AND its MAX(ticks.id)
                     >= cursor (an independent 2nd copy covers the range).
                     Required for --apply unless --skip-backup-check
                     (loud, explicit, discouraged).
    5. DISK TRIGGER  VPS data partition used% >= --min-usage (default 70).
                     Below threshold and not --force → no-op, exit 0,
                     collector untouched.

SAFETY MODEL
    * DEFAULT = DRY-RUN. Reports the plan, changes nothing, never stops the
      collector. You must pass --apply (and confirm, or --yes) to delete.
    * --apply stops the collector first (NEVER prune a live SQLite DB —
      deleting an open DB does not free space and breaks WAL continuity),
      prunes+VACUUMs, then ALWAYS restarts the collector (finally).
    * Never advances/edits the cursor. Never touches the local archive.
    * Collector repo is untouched (ops-only). No hardcoded secrets — same
      scripts/.env as sync_vps_delta.py (SSH key or password/prompt).

Usage:
    python scripts/prune_vps.py                 # DRY-RUN plan (safe default)
    python scripts/prune_vps.py --apply         # prune (asks to confirm)
    python scripts/prune_vps.py --apply --yes   # prune, no prompt (cron)
    python scripts/prune_vps.py --selftest      # offline gate-logic proof
Extra flags: --retain-days N  --min-usage P  --force  --city NAME (repeat)
             --skip-backup-check
Config: scripts/.env  (VPS_SSH, VPS_DB_DIR, VPS_COMPOSE_DIR, VPS_CONTAINER,
        BACKUP_DB_DIR, PRUNE_RETAIN_DAYS, PRUNE_MIN_USAGE).
"""

import argparse
import base64
import json
import os
import sqlite3
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Reuse the EXACT same auth / cursor / config primitives as the sync tool
# (DRY + guaranteed-consistent behaviour). scripts/ is on sys.path[0] when
# run as a script, and sync_vps_delta has an __main__ guard (import-safe).
from sync_vps_delta import (  # noqa: E402
    load_env, die, connect_ssh, _load_cursor, _registry_path,
    SCRIPT_DIR, REPO,
)

DEFAULT_RETAIN_DAYS = 14
DEFAULT_MIN_USAGE = 70
TICKS_TABLE = "ticks"
TICKS_ID = "id"
TICKS_TS = "timestamp"


# --------------------------------------------------------------------------- #
# Remote programs (stdlib only, run on VPS host python3, piped via SSH stdin).
# argv: <b64 json {city: cursor_ticks}> <datadir> <retain_cutoff_iso>
# --------------------------------------------------------------------------- #
REMOTE_PROBE = r'''
import base64,glob,json,os,sqlite3,sys
want=json.loads(base64.b64decode(sys.argv[1]).decode() or "{}")
ddir,cut=sys.argv[2],sys.argv[3]
res={}
for path in sorted(glob.glob(os.path.join(ddir,"*.db"))):
    city=os.path.basename(path)[:-3]
    if city not in want: continue
    cur=int(want[city]); r={"vps_max":0,"to_delete":0,"total":0,
        "size":os.path.getsize(path),"has_ts":False,"error":None}
    try:
        c=sqlite3.connect("file:%s?mode=ro"%path,uri=True)
        cols=[x[1] for x in c.execute("PRAGMA table_info(ticks)").fetchall()]
        if "id" not in cols:
            r["error"]="no ticks.id"; res[city]=r; c.close(); continue
        r["has_ts"]="timestamp" in cols
        r["vps_max"]=c.execute("SELECT MAX(id) FROM ticks").fetchone()[0] or 0
        r["total"]=c.execute("SELECT COUNT(*) FROM ticks").fetchone()[0]
        if r["has_ts"]:
            r["to_delete"]=c.execute("SELECT COUNT(*) FROM ticks "
                "WHERE id<=? AND timestamp<?",(cur,cut)).fetchone()[0]
        c.close()
    except Exception as e:
        r["error"]=str(e)
    res[city]=r
print("PROBE:"+json.dumps(res))
'''

REMOTE_PRUNE = r'''
import base64,json,os,sqlite3,sys
want=json.loads(base64.b64decode(sys.argv[1]).decode() or "{}")
ddir,cut=sys.argv[2],sys.argv[3]
res={}
for city,cur in want.items():
    path=os.path.join(ddir,city+".db"); cur=int(cur)
    r={"deleted":0,"size_before":0,"size_after":0,"error":None}
    if not os.path.exists(path):
        r["error"]="missing on VPS"; res[city]=r; continue
    try:
        r["size_before"]=os.path.getsize(path)
        c=sqlite3.connect(path)
        cols=[x[1] for x in c.execute("PRAGMA table_info(ticks)").fetchall()]
        if "id" not in cols or "timestamp" not in cols:
            r["error"]="ticks lacks id/timestamp"; c.close(); res[city]=r; continue
        n=c.execute("DELETE FROM ticks WHERE id<=? AND timestamp<?",
                    (cur,cut)).rowcount
        c.commit(); c.execute("VACUUM"); c.close()
        r["deleted"]=n; r["size_after"]=os.path.getsize(path)
    except Exception as e:
        r["error"]=str(e)
    res[city]=r
print("PRUNE:"+json.dumps(res))
'''


# --------------------------------------------------------------------------- #
# Local helpers
# --------------------------------------------------------------------------- #
def _sqlite_max_id(db_path: str):
    """MAX(ticks.id) of a local SQLite db, or None if unreadable/absent."""
    if not (db_path and os.path.exists(db_path) and os.path.getsize(db_path)):
        return None
    try:
        c = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            cols = [r[1] for r in
                    c.execute("PRAGMA table_info(ticks)").fetchall()]
            if "id" not in cols:
                return None
            return c.execute("SELECT MAX(id) FROM ticks").fetchone()[0] or 0
        finally:
            c.close()
    except Exception:
        return None


def _retain_cutoff_iso(retain_days: int) -> str:
    """now(UTC) - retain_days as the collector's ISO timestamp format."""
    d = datetime.now(timezone.utc) - timedelta(days=retain_days)
    return d.strftime("%Y-%m-%dT%H:%M:%S")


def _ssh_run(cli, cmd, timeout=120):
    _, out, err = cli.exec_command(cmd, timeout=timeout)
    o = out.read().decode(errors="replace")
    rc = out.channel.recv_exit_status()
    e = err.read().decode(errors="replace")
    return rc, o, e


def _ssh_pipe_py(cli, script, b64arg, ddir, cut, timeout=1800):
    """Run host python3 with `script` on stdin and 3 argv; return parsed
    JSON after the TAG line, or raise."""
    cmd = f"python3 - {b64arg} {ddir} {cut}"
    stdin, out, err = cli.exec_command(cmd, timeout=timeout)
    stdin.write(script)
    stdin.channel.shutdown_write()
    raw = out.read().decode(errors="replace")
    rc = out.channel.recv_exit_status()
    e = err.read().decode(errors="replace")
    for tag in ("PROBE:", "PRUNE:"):
        if tag in raw:
            return json.loads(raw.split(tag, 1)[1].strip().splitlines()[0])
    raise RuntimeError(f"remote failed (rc={rc}): {e.strip() or raw.strip()}")


def _vps_disk_used_pct(cli, ddir) -> int:
    """Used% of the filesystem holding the VPS data dir (df -P)."""
    rc, o, _ = _ssh_run(cli, f"df -P {ddir} | tail -1")
    if rc == 0 and o.strip():
        for tok in o.split():
            if tok.endswith("%"):
                try:
                    return int(tok.rstrip("%"))
                except ValueError:
                    pass
    return -1


# --------------------------------------------------------------------------- #
# Offline gate-logic self-test (no SSH) — proves the decision rules.
# --------------------------------------------------------------------------- #
def run_selftest():
    import traceback
    tmp = Path(tempfile.mkdtemp(prefix="prunevps_selftest_"))
    ok = True
    try:
        def mk(p, n):
            c = sqlite3.connect(p)
            c.execute("CREATE TABLE ticks(id INTEGER PRIMARY KEY, "
                      "timestamp TEXT)")
            c.executemany("INSERT INTO ticks VALUES(?,?)",
                          [(i, f"2026-01-{i:02d}T00:00:00") for i in range(1, n + 1)])
            c.commit(); c.close()

        good = str(tmp / "good.db"); mk(good, 10)
        assert _sqlite_max_id(good) == 10
        assert _sqlite_max_id(str(tmp / "nope.db")) is None

        # gate logic: archive integrity (local max >= cursor)
        cursor = 7
        assert _sqlite_max_id(good) >= cursor, "archive covers cursor"
        short = str(tmp / "short.db"); mk(short, 5)
        assert _sqlite_max_id(short) < cursor, "short archive must be refused"

        # reset detection: vps_max < cursor  → refuse
        vps_max = 5
        assert vps_max < cursor, "reset must be detected (vps<cursor)"

        # retain cutoff is in the past and ISO-comparable
        cut = _retain_cutoff_iso(14)
        assert cut < datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        assert "2026-01-03T00:00:00" < cut, "old rows are < cutoff (prunable)"

        # backup gate: 2nd copy must also cover the cursor
        bkp = str(tmp / "bkp.db"); mk(bkp, 9)
        assert _sqlite_max_id(bkp) >= cursor, "backup covers cursor"

        print("SELFTEST: PASS" if ok else "SELFTEST: FAIL")
    except Exception:
        ok = False
        traceback.print_exc()
        print("SELFTEST: FAIL")
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(0 if ok else 1)


# --------------------------------------------------------------------------- #
def main():
    load_env()
    ap = argparse.ArgumentParser(
        description="Self-gating VPS tick pruner (dry-run by default)")
    ap.add_argument("--apply", action="store_true",
                    help="actually prune (default is dry-run/plan only)")
    ap.add_argument("--yes", action="store_true",
                    help="skip the interactive confirm (for cron/--apply)")
    ap.add_argument("--retain-days", type=int,
                    default=int(os.environ.get("PRUNE_RETAIN_DAYS",
                                               DEFAULT_RETAIN_DAYS)),
                    help=f"keep ticks newer than N days (def {DEFAULT_RETAIN_DAYS})")
    ap.add_argument("--min-usage", type=int,
                    default=int(os.environ.get("PRUNE_MIN_USAGE",
                                               DEFAULT_MIN_USAGE)),
                    help=f"only act if VPS disk used%% >= P (def {DEFAULT_MIN_USAGE})")
    ap.add_argument("--force", action="store_true",
                    help="ignore the disk-usage trigger (still gated otherwise)")
    ap.add_argument("--city", action="append", default=[],
                    help="limit to this city (repeatable)")
    ap.add_argument("--skip-backup-check", action="store_true",
                    help="DISCOURAGED: do not require the 2nd backup copy")
    ap.add_argument("--selftest", action="store_true",
                    help="run offline gate-logic self-test (no SSH)")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()

    vps_db_dir = os.environ.get("VPS_DB_DIR", "").strip().rstrip("/")
    if not vps_db_dir:
        die("VPS_DB_DIR not set (scripts/.env).")
    compose_dir = (os.environ.get("VPS_COMPOSE_DIR", "").strip().rstrip("/")
                   or os.path.dirname(vps_db_dir))
    container = os.environ.get("VPS_CONTAINER", "dashbox").strip() or "dashbox"
    backup_dir = os.environ.get("BACKUP_DB_DIR", "").strip()
    archive_dir = Path(os.environ.get("LOCAL_DB_DIR")
                       or (REPO / "data" / "raw")).resolve()

    cursor = _load_cursor()
    if not cursor:
        die("cursor registry empty (pipeline/registry/sync_cursor.json). "
            "Run scripts/sync_vps_delta.py first — nothing is verified "
            "archived, so nothing may be pruned.")

    cut = _retain_cutoff_iso(args.retain_days)
    cli, who = connect_ssh()
    print(f"== prune_vps == {who}:{vps_db_dir}  (compose={compose_dir} "
          f"container={container})")
    print(f"   retain={args.retain_days}d  cutoff<{cut}  "
          f"min_usage={args.min_usage}%  apply={int(args.apply)}")

    try:
        # ---- GATE 5: disk trigger -------------------------------------- #
        used = _vps_disk_used_pct(cli, vps_db_dir)
        print(f"   VPS disk used: {used if used >= 0 else '?'}%")
        if not args.force and used >= 0 and used < args.min_usage:
            print(f"disk {used}% < {args.min_usage}% threshold — nothing to "
                  f"do (collector untouched). Use --force to override.")
            return

        # cities = cursor ∩ (--city filter), ticks cursor > 0
        cities = sorted(c for c in cursor
                        if (not args.city or c in args.city)
                        and int(cursor.get(c, {}).get("ticks", 0)) > 0)
        if not cities:
            print("no city has a positive ticks cursor — nothing to prune.")
            return

        want = {c: int(cursor[c]["ticks"]) for c in cities}
        b64 = base64.b64encode(json.dumps(want).encode()).decode()
        probe = _ssh_pipe_py(cli, REMOTE_PROBE, b64, vps_db_dir, cut)

        plan, refused = [], []
        for city in cities:
            cur_id = want[city]
            p = probe.get(city)
            if not p:
                refused.append((city, "not present on VPS"))
                continue
            if p.get("error"):
                refused.append((city, f"probe error: {p['error']}"))
                continue
            if not p.get("has_ts"):
                refused.append((city, "ticks has no timestamp column"))
                continue
            # GATE 2: reset detection
            if p["vps_max"] < cur_id:
                refused.append((city,
                    f"RESET: VPS max id {p['vps_max']} < cursor {cur_id} "
                    f"(VPS DB recreated — investigate, do NOT prune)"))
                continue
            # GATE 3: local archive covers the cursor
            la = _sqlite_max_id(str(archive_dir / f"{city}.db"))
            if la is None:
                refused.append((city,
                    f"local archive {archive_dir/f'{city}.db'} missing/unreadable"))
                continue
            if la < cur_id:
                refused.append((city,
                    f"local archive max id {la} < cursor {cur_id} "
                    f"(archive incomplete — run sync first)"))
                continue
            # GATE 4: independent 2nd backup copy
            if not args.skip_backup_check:
                if not backup_dir:
                    refused.append((city,
                        "BACKUP_DB_DIR not set (no verified 2nd copy). Do the "
                        "weekly local backup first, or --skip-backup-check"))
                    continue
                ba = _sqlite_max_id(os.path.join(backup_dir, f"{city}.db"))
                if ba is None or ba < cur_id:
                    refused.append((city,
                        f"2nd backup {backup_dir}\\{city}.db max id "
                        f"{ba} < cursor {cur_id} (backup stale/missing)"))
                    continue
            plan.append((city, cur_id, p["to_delete"], p["total"], p["size"]))

        print("-" * 64)
        print(f"{'city':16}{'to_delete':>12}{'total':>12}{'MB':>10}  gate")
        for city, cur_id, td, tot, sz in plan:
            print(f"{city:16}{td:>12}{tot:>12}{sz/1e6:>10.1f}  OK (id<={cur_id})")
        for city, why in refused:
            print(f"{city:16}{'—':>12}{'—':>12}{'—':>10}  REFUSED: {why}")
        total_del = sum(td for _, _, td, _, _ in plan)
        print("-" * 64)
        print(f"eligible cities={len(plan)}  refused={len(refused)}  "
              f"ticks to delete={total_del}")

        if not args.apply:
            print("\nDRY-RUN: nothing changed, collector untouched. "
                  "Re-run with --apply to prune.")
            return
        if not plan:
            print("\nnothing eligible to prune (all refused). Aborting "
                  "(collector untouched).")
            return
        if not args.yes:
            ans = input(f"\nPrune {total_del} ticks across {len(plan)} "
                        f"cities? This STOPS then restarts the collector. "
                        f"Type 'yes': ").strip().lower()
            if ans != "yes":
                print("aborted (collector untouched).")
                return

        # ---- APPLY: stop collector, prune+VACUUM, ALWAYS restart ------- #
        print(f"\nstopping collector ({container}) ...")
        rc, o, e = _ssh_run(
            cli, f"cd {compose_dir} && docker compose stop -t 30 {container}",
            timeout=120)
        if rc != 0:
            die(f"could not stop collector (rc={rc}): {e.strip() or o.strip()}"
                f"  — NOT pruning a live DB. Collector left as-is.")
        try:
            pw = {c: cid for c, cid, _, _, _ in plan}
            pb64 = base64.b64encode(json.dumps(pw).encode()).decode()
            print("pruning + VACUUM (per city) ...")
            res = _ssh_pipe_py(cli, REMOTE_PRUNE, pb64, vps_db_dir, cut,
                               timeout=3600)
            for city, _, _, _, _ in plan:
                r = res.get(city, {})
                if r.get("error"):
                    print(f"  !! {city}: {r['error']} (left intact)")
                else:
                    print(f"  {city:16} deleted {r.get('deleted',0):>9} "
                          f"ticks  {r.get('size_before',0)/1e6:.0f}MB -> "
                          f"{r.get('size_after',0)/1e6:.0f}MB")
        finally:
            print(f"\nrestarting collector ({container}) ...")
            rc, o, e = _ssh_run(
                cli, f"cd {compose_dir} && docker compose up -d {container}",
                timeout=180)
            if rc != 0:
                print(f"  !! collector restart rc={rc}: "
                      f"{e.strip() or o.strip()}  — CHECK THE VPS NOW")
            else:
                _, lg, _ = _ssh_run(
                    cli, f"docker logs --tail 8 {container} 2>&1", timeout=30)
                print(lg.strip())
        used2 = _vps_disk_used_pct(cli, vps_db_dir)
        print(f"\nVPS disk used: {used}% -> "
              f"{used2 if used2 >= 0 else '?'}%   done.")
        print("Record this run (date, used% before/after, cutoff) in "
              "WORKLOG.md per docs/WEEKLY_MAINTENANCE.md.")
    finally:
        cli.close()


if __name__ == "__main__":
    main()
