#!/usr/bin/env python3
"""
sync_vps_delta.py — INCREMENTAL delta-append sync (VPS collector -> local archive).

WHY: the old whole-file sync re-downloads each *.db in full every week, so
transfer grows forever as history accumulates. This script transfers ONLY
the rows added since the last successful sync. Transfer size ∝ the weekly
increment, independent of total history. Full fidelity is preserved
(including bids_json/asks_json) because the LOCAL archive is append-only and
is never overwritten or pruned — it is the single source of truth.

KEY GUARANTEES (data-safety):
  * Local data/raw/<city>.db is APPEND-ONLY. Never overwritten, never pruned.
  * Per (city, table) CURSOR = highest VPS rowid already archived locally,
    stored in pipeline/registry/sync_cursor.json.
  * Cursor advances ONLY after the delta is durably merged AND verified
    (local MAX(id) == reported max AND exact row count matches). A failed /
    partial transfer leaves the cursor untouched → safe idempotent retry.
  * RESET DETECTION: if the VPS MAX(id) < our cursor, the VPS DB was
    recreated/lost — the script REFUSES that city (no export, cursor frozen,
    loud warning) instead of silently skipping new data.
  * Disjoint id ranges + INSERT OR IGNORE (big append-only tables) make
    re-runs idempotent even if a previous run crashed mid-way.
  * Small mutable tables (resolutions, midday_resolutions, market_info,
    bin_tokens) are full-copied with INSERT OR REPLACE so backfilled
    resolutions are captured.
  * Routine sync does NOT stop the collector (read-only WAL snapshot).
  * Collector repo (D:\\dashbox) is never touched. No hardcoded secrets.

SEED: first run (no cursor / no local archive) → cursor 0 → the "delta" is
the whole DB → the merge is effectively a full copy. After that, deltas.

SELF-HEAL (D32, 2026-05-24): if the cursor file is MISSING but the local
archive already has data (e.g. earlier sync ran but the cursor file was
deleted, never saved, or otherwise lost), the script auto-seeds the cursor
from the archive's own MAX(id) per (city, big-table) before contacting the
VPS — degrading the otherwise-silent full-history transfer back into a true
delta. Safe because the archive is append-only and merges use INSERT OR
IGNORE on PK, so a slightly-stale seed self-corrects on the next sync. Emits
loud stderr warnings when self-heal triggers. The cursor is also persisted
unconditionally at the end of every non-dry-run pass (defensive safety net).

Usage:
    python scripts/sync_vps_delta.py --dry-run     # plan only, change nothing
    python scripts/sync_vps_delta.py               # delta sync
Config: scripts/.env  (see scripts/sync_vps_db.env.example) — same file.
"""

import argparse
import base64
import getpass
import gzip
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent

# Append-only big tables and the column used as the monotonic cursor.
# forecast_hourly has no own id; it is keyed by forecast_snapshots.id, so its
# delta is bounded by the forecast_snapshots cursor (column snapshot_id).
BIG_TABLES = {
    "ticks": "id",
    "observations": "id",
    "forecast_snapshots": "id",
}
HOURLY_TABLE = "forecast_hourly"          # delta by snapshot_id vs fc cursor
SMALL_TABLES = ["resolutions", "midday_resolutions", "market_info", "bin_tokens"]


# --------------------------------------------------------------------------- #
# Config (no hardcoded secrets — env or scripts/.env, same as sync_vps_db.py)
# --------------------------------------------------------------------------- #
def load_env():
    f = SCRIPT_DIR / ".env"
    if f.exists():
        for raw in f.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if s and not s.startswith("#") and "=" in s:
                k, _, v = s.partition("=")
                k = k.strip()
                if k and k not in os.environ:
                    os.environ[k] = v.strip().strip('"').strip("'")


def die(msg, code=1):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(code)


# --------------------------------------------------------------------------- #
# Remote export program — runs on the VPS host python3 (stdlib only),
# reads the live *.db READ-ONLY (WAL → consistent), writes gzipped per-city
# delta DBs to an out dir, prints a JSON manifest to stdout.
# Sent over SSH via stdin to `python3 - <b64cursor> <datadir> <outdir>`.
# --------------------------------------------------------------------------- #
REMOTE_EXPORT = r'''
import base64,glob,gzip,json,os,shutil,sqlite3,sys
cur=json.loads(base64.b64decode(sys.argv[1]).decode() or "{}")
ddir,odir=sys.argv[2],sys.argv[3]
BIG={"ticks":"id","observations":"id","forecast_snapshots":"id"}
SMALL=["resolutions","midday_resolutions","market_info","bin_tokens"]
os.makedirs(odir,exist_ok=True)
man={}
for path in sorted(glob.glob(os.path.join(ddir,"*.db"))):
    city=os.path.basename(path)[:-3]
    info={"reset":False,"error":None,"new_max":{},"counts":{}}
    try:
        src=sqlite3.connect("file:%s?mode=ro"%path,uri=True)
    except Exception as e:
        info["error"]="open: %s"%e; man[city]=info; continue
    try:
        tabs={r[0]:r[1] for r in src.execute(
            "SELECT name,sql FROM sqlite_master WHERE type='table'")}
        ccur=cur.get(city,{})
        # reset detection on each big table
        reset=False
        mx={}
        for t,idc in BIG.items():
            if t not in tabs: continue
            m=src.execute("SELECT MAX(%s) FROM %s"%(idc,t)).fetchone()[0] or 0
            mx[t]=m
            if ccur.get(t,0)>0 and m<ccur.get(t,0):
                reset=True
        if reset:
            info["reset"]=True; man[city]=info; src.close(); continue
        out=os.path.join(odir,city+".db")
        if os.path.exists(out): os.remove(out)
        dst=sqlite3.connect(out)
        for t,createsql in tabs.items():
            if t=="sqlite_sequence" or createsql is None: continue
            dst.execute(createsql)
            if t in BIG:
                lo=ccur.get(t,0); hi=mx.get(t,0)
                rows=src.execute("SELECT * FROM %s WHERE %s>? AND %s<=?"
                                 %(t,BIG[t],BIG[t]),(lo,hi)).fetchall()
            elif t=="forecast_hourly":
                lo=ccur.get("forecast_snapshots",0)
                hi=mx.get("forecast_snapshots",0)
                rows=src.execute("SELECT * FROM forecast_hourly "
                                 "WHERE snapshot_id>? AND snapshot_id<=?",
                                 (lo,hi)).fetchall()
            elif t in SMALL:
                rows=src.execute("SELECT * FROM %s"%t).fetchall()
            else:
                rows=src.execute("SELECT * FROM %s"%t).fetchall()
            if rows:
                ph=",".join("?"*len(rows[0]))
                dst.executemany("INSERT INTO %s VALUES(%s)"%(t,ph),rows)
            info["counts"][t]=len(rows)
        dst.commit(); dst.close(); src.close()
        info["new_max"]=mx
        with open(out,"rb") as fi, gzip.open(out+".gz","wb") as fo:
            shutil.copyfileobj(fi,fo)
        os.remove(out)
    except Exception as e:
        info["error"]=str(e)
    man[city]=info
print("MANIFEST:"+json.dumps(man))
'''


def connect_ssh():
    try:
        import paramiko
    except ImportError:
        die("paramiko not installed. Run:  pip install paramiko")
    vps = os.environ.get("VPS_SSH", "").strip()
    if not vps:
        die("VPS_SSH not set (scripts/.env). See sync_vps_db.env.example.")
    user, host = (vps.split("@", 1) if "@" in vps
                  else (os.environ.get("VPS_USER", "").strip(), vps))
    if not user:
        die("No SSH user (VPS_SSH=user@host or VPS_USER).")
    port = int(os.environ.get("VPS_PORT", "22") or "22")
    key = os.environ.get("VPS_SSH_KEY", "").strip() or None
    if key:
        key = os.path.expanduser(key)
    pwd = os.environ.get("VPS_PASSWORD", "").strip() or None
    kw = dict(hostname=host, port=port, username=user,
              timeout=20, auth_timeout=20, banner_timeout=20)
    if key:
        kw.update(key_filename=key, allow_agent=True, look_for_keys=True)
        desc = "key"
    else:
        if not pwd:
            try:
                pwd = getpass.getpass(
                    f"VPS password for {user}@{host} (hidden, not stored): ")
            except (EOFError, KeyboardInterrupt):
                die("No password provided.")
        kw.update(password=pwd, allow_agent=False, look_for_keys=False)
        desc = "password"
    import paramiko
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        cli.connect(**kw)
    except paramiko.AuthenticationException:
        die(f"Auth failed for {user}@{host} via {desc}.")
    except Exception as e:  # noqa
        die(f"SSH connect failed ({type(e).__name__}: {e}).")
    return cli, f"{user}@{host}"


# --------------------------------------------------------------------------- #
# Local merge — UNIT-TESTABLE in isolation (no SSH). This is the data-safety
# critical path; covered by scripts/_selftest in __main__ --selftest.
# --------------------------------------------------------------------------- #
def _table_cols(conn, table):
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]


def _align_schema(arc, delta_path, table):
    """Add columns present in the delta but missing in the archive
    (handles collector schema additions like obs_valid_time). Idempotent."""
    a = set(_table_cols(arc, table))
    dcon = sqlite3.connect(delta_path)
    try:
        dcols = [(r[1], r[2]) for r in
                 dcon.execute(f"PRAGMA table_info({table})").fetchall()]
    finally:
        dcon.close()
    for name, typ in dcols:
        if name not in a:
            arc.execute(f'ALTER TABLE {table} ADD COLUMN "{name}" {typ or ""}')


def merge_delta_into_archive(archive_path: str, delta_path: str,
                             city_manifest: dict, prev_cursor: dict) -> dict:
    """Append a city's delta DB into the append-only local archive.

    Returns the NEW verified cursor dict for this city. Raises on any
    verification failure (caller must then NOT advance the cursor).
    """
    arc_exists = os.path.exists(archive_path) and os.path.getsize(archive_path) > 0
    if not arc_exists:
        # Seed: cursor was 0 so the delta == whole DB. Just adopt it.
        Path(archive_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(delta_path, archive_path)
    else:
        arc = sqlite3.connect(archive_path)
        try:
            arc.execute("BEGIN")
            dcon = sqlite3.connect(delta_path)
            dtabs = [r[0] for r in dcon.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")]
            dcon.close()
            arc.execute(f"ATTACH DATABASE '{delta_path}' AS d")
            atabs = [r[0] for r in arc.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")]
            for t in dtabs:
                if t == "sqlite_sequence":
                    continue
                if t not in atabs:
                    # New table in delta not in old archive → create it.
                    sql = arc.execute(
                        "SELECT sql FROM d.sqlite_master WHERE name=?",
                        (t,)).fetchone()
                    if sql and sql[0]:
                        arc.execute(sql[0])
                else:
                    _align_schema(arc, delta_path, t)
                verb = ("INSERT OR REPLACE" if t in SMALL_TABLES
                        else "INSERT OR IGNORE")
                cols = _table_cols(arc, t)
                dcols = set(
                    r[1] for r in arc.execute(
                        f"PRAGMA d.table_info({t})").fetchall())
                use = [c for c in cols if c in dcols]
                collist = ",".join(f'"{c}"' for c in use)
                arc.execute(
                    f"{verb} INTO main.{t} ({collist}) "
                    f"SELECT {collist} FROM d.{t}")
            arc.execute("COMMIT")
            arc.execute("DETACH DATABASE d")
        except Exception:
            arc.execute("ROLLBACK")
            arc.close()
            raise
        arc.close()

    # ---- Verify (the safety gate before the cursor may advance) ----
    arc = sqlite3.connect(archive_path)
    try:
        newcur = dict(prev_cursor)
        nm = city_manifest.get("new_max", {})
        cnts = city_manifest.get("counts", {})
        for t, idc in BIG_TABLES.items():
            if t not in nm:
                continue
            lo = prev_cursor.get(t, 0)
            hi = nm[t]
            local_max = arc.execute(
                f"SELECT MAX({idc}) FROM {t}").fetchone()[0] or 0
            if local_max < hi:
                raise RuntimeError(
                    f"{t}: archive MAX={local_max} < expected {hi} "
                    f"(delta not fully applied)")
            got = arc.execute(
                f"SELECT COUNT(*) FROM {t} WHERE {idc}>? AND {idc}<=?",
                (lo, hi)).fetchone()[0]
            exp = cnts.get(t, 0)
            if got != exp:
                raise RuntimeError(
                    f"{t}: archived {got} rows in ({lo},{hi}] but delta "
                    f"reported {exp} (count mismatch)")
            newcur[t] = hi
    finally:
        arc.close()
    return newcur


def _registry_path():
    return REPO / "pipeline" / "registry" / "sync_cursor.json"


def _load_cursor():
    p = _registry_path()
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return {}
    return {}


def _save_cursor(cur: dict):
    p = _registry_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cur, indent=2, sort_keys=True))
    os.replace(tmp, p)  # atomic


def _seed_cursor_from_archive(archive_dir: Path) -> dict:
    """Compute a starting cursor from the local archive's own MAX(id) per
    (city, big-table). Used when the cursor file is missing but the archive
    is non-empty — degrades the otherwise-silent full-history transfer back
    into a true delta. Safe because the archive is append-only and merges
    use INSERT OR IGNORE on PK, so a slightly-stale seed self-corrects on
    the next sync (idempotent)."""
    seeded: dict = {}
    for db_path in sorted(archive_dir.glob("*.db")):
        city = db_path.stem
        try:
            conn = sqlite3.connect(
                f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=5)
        except sqlite3.OperationalError:
            continue
        c: dict = {}
        try:
            for table in BIG_TABLES:
                try:
                    m = conn.execute(
                        f"SELECT MAX(id) FROM {table}").fetchone()[0]
                    c[table] = m or 0
                except sqlite3.OperationalError:
                    pass
        finally:
            conn.close()
        seeded[city] = c
    return seeded


def _load_or_seed_cursor(archive_dir: Path) -> dict:
    """Load the cursor file; if missing AND the archive has content, seed
    the cursor from the archive's own MAX(id) and persist it. Emits a loud
    warning when self-heal triggers so the operator notices the recovery."""
    p = _registry_path()
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception as e:
            print(f"  !! cursor file unreadable ({e}); ignoring", file=sys.stderr)
            return {}
    archive_dbs = list(archive_dir.glob("*.db")) if archive_dir.exists() else []
    if not archive_dbs:
        return {}
    print(f"  !! sync_cursor.json missing but archive has {len(archive_dbs)} "
          f"DBs -- self-healing from archive MAX(id) (D32)", file=sys.stderr)
    seeded = _seed_cursor_from_archive(archive_dir)
    try:
        _save_cursor(seeded)
        print(f"  !! self-heal persisted: {len(seeded)} cities seeded "
              f"into {p}", file=sys.stderr)
    except Exception as e:
        print(f"  !! self-heal save FAILED ({e}); proceeding with in-memory "
              f"cursor (next run will retry)", file=sys.stderr)
    return seeded


def run_selftest():
    """Offline proof of the data-safety logic (no SSH)."""
    import traceback
    tmp = Path(tempfile.mkdtemp(prefix="syncdelta_selftest_"))
    ok = True
    try:
        # Build a "source" then a delta(0..3) and delta(3..5)
        def mk(path, ticks, res):
            c = sqlite3.connect(path)
            c.execute("CREATE TABLE ticks(id INTEGER PRIMARY KEY, v TEXT)")
            c.execute("CREATE TABLE resolutions(market_type TEXT, "
                      "target_date TEXT, winning_bin INT, "
                      "PRIMARY KEY(market_type,target_date))")
            c.executemany("INSERT INTO ticks VALUES(?,?)", ticks)
            c.executemany("INSERT OR REPLACE INTO resolutions VALUES(?,?,?)", res)
            c.commit(); c.close()

        arc = str(tmp / "amsterdam.db")
        d1 = str(tmp / "d1.db")
        mk(d1, [(1, "a"), (2, "b"), (3, "c")], [("HIGH", "2026-01-01", None)])
        # seed (no archive yet)
        c1 = merge_delta_into_archive(
            arc, d1, {"new_max": {"ticks": 3}, "counts": {"ticks": 3}},
            {"ticks": 0})
        assert c1["ticks"] == 3
        # delta 2: rows 4,5 + resolution backfilled (winning_bin now set)
        d2 = str(tmp / "d2.db")
        mk(d2, [(4, "d"), (5, "e")], [("HIGH", "2026-01-01", 33)])
        c2 = merge_delta_into_archive(
            arc, d2, {"new_max": {"ticks": 5}, "counts": {"ticks": 2}}, c1)
        assert c2["ticks"] == 5
        con = sqlite3.connect(arc)
        assert con.execute("SELECT COUNT(*) FROM ticks").fetchone()[0] == 5
        wb = con.execute("SELECT winning_bin FROM resolutions").fetchone()[0]
        assert wb == 33, "small-table backfill must REPLACE"
        # idempotent re-run of d2 (cursor NOT advanced scenario)
        c2b = merge_delta_into_archive(
            arc, d2, {"new_max": {"ticks": 5}, "counts": {"ticks": 2}}, c1)
        assert con.execute("SELECT COUNT(*) FROM ticks").fetchone()[0] == 5, \
            "re-merge must not duplicate (INSERT OR IGNORE)"
        assert c2b["ticks"] == 5
        con.close()
        # verification failure → raises (count mismatch)
        d3 = str(tmp / "d3.db")
        mk(d3, [(6, "f")], [])
        try:
            merge_delta_into_archive(
                arc, d3, {"new_max": {"ticks": 6}, "counts": {"ticks": 99}},
                c2)
            ok = False
            print("FAIL: count-mismatch did not raise")
        except RuntimeError:
            pass
        # D32 self-heal: archive exists, cursor file missing -> seed from
        # archive MAX(id). After d3's failed-verify (which still committed
        # the row before verify raised — by design, since re-runs with
        # INSERT OR IGNORE are idempotent), the archive holds ids 1..6, so
        # MAX(id) = 6. Other big tables (observations, forecast_snapshots)
        # are absent in the fixture archive -> their seed key is absent (not
        # 0), which is the correct behaviour: `_seed_cursor_from_archive`
        # only sets keys for tables that exist.
        seeded = _seed_cursor_from_archive(tmp)
        assert "amsterdam" in seeded, "self-heal must enumerate archive cities"
        assert seeded["amsterdam"].get("ticks") == 6, \
            f"self-heal MAX(id) mismatch: got {seeded['amsterdam']}"
        # Self-heal must produce no entries for tables that don't exist in
        # the archive (rather than fabricating 0, which would conflict with
        # a real cursor-was-0 seed scenario).
        assert "observations" not in seeded["amsterdam"], \
            "self-heal must not fabricate keys for missing tables"
        # Empty archive dir -> empty seed (no crash).
        empty_seed = _seed_cursor_from_archive(Path(tempfile.mkdtemp(
            prefix="syncdelta_emptyseed_")))
        assert empty_seed == {}, \
            "self-heal on empty archive must return empty dict"
        print("SELFTEST: PASS" if ok else "SELFTEST: FAIL")
    except Exception:
        ok = False
        traceback.print_exc()
        print("SELFTEST: FAIL")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(0 if ok else 1)


def main():
    load_env()
    ap = argparse.ArgumentParser(description="Incremental delta-append sync")
    ap.add_argument("--dry-run", action="store_true",
                    help="export+report only; do NOT merge or advance cursor")
    ap.add_argument("--selftest", action="store_true",
                    help="run offline data-safety self-test (no SSH)")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()

    vps_db_dir = os.environ.get("VPS_DB_DIR", "").strip().rstrip("/")
    if not vps_db_dir:
        die("VPS_DB_DIR not set (scripts/.env).")
    archive_dir = Path(os.environ.get("LOCAL_DB_DIR")
                        or (REPO / "data" / "raw")).resolve()
    archive_dir.mkdir(parents=True, exist_ok=True)

    cursor = _load_or_seed_cursor(archive_dir)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    cli, who = connect_ssh()
    print(f"== sync_vps_delta == {who}:{vps_db_dir} -> {archive_dir}")
    print(f"   cursor: {len(cursor)} city/ies tracked | dry_run={int(args.dry_run)}")

    rstage = f"/tmp/dbx_delta_{ts}"
    local_tmp = Path(tempfile.mkdtemp(prefix="dbx_delta_"))
    try:
        cli.exec_command(f"mkdir -p {rstage}")[1].channel.recv_exit_status()
        b64 = base64.b64encode(json.dumps(cursor).encode()).decode()
        cmd = f"python3 - {b64} {vps_db_dir} {rstage}"
        stdin, out, err = cli.exec_command(cmd, timeout=1800)
        stdin.write(REMOTE_EXPORT)
        stdin.channel.shutdown_write()
        raw = out.read().decode(errors="replace")
        rc = out.channel.recv_exit_status()
        e = err.read().decode(errors="replace")
        if "MANIFEST:" not in raw:
            die(f"remote export failed (rc={rc}): {e.strip() or raw.strip()}")
        manifest = json.loads(raw.split("MANIFEST:", 1)[1].strip().splitlines()[0])

        sftp = cli.open_sftp()
        verified, failed, reset = [], [], []
        try:
            for city, info in sorted(manifest.items()):
                if info.get("reset"):
                    reset.append(city)
                    continue
                if info.get("error"):
                    failed.append((city, info["error"]))
                    continue
                counts = info.get("counts", {})
                newrows = sum(counts.get(t, 0) for t in BIG_TABLES)
                if args.dry_run:
                    print(f"  {city:16} +{newrows} new big-table rows "
                          f"(ticks={counts.get('ticks',0)})")
                    continue
                gz = f"{rstage}/{city}.db.gz"
                lgz = local_tmp / f"{city}.db.gz"
                ldb = local_tmp / f"{city}.db"
                try:
                    sftp.get(gz, str(lgz))
                except IOError:
                    failed.append((city, "no delta file (empty?)"))
                    continue
                with gzip.open(lgz, "rb") as fi, open(ldb, "wb") as fo:
                    shutil.copyfileobj(fi, fo)
                arc = archive_dir / f"{city}.db"
                try:
                    newcur = merge_delta_into_archive(
                        str(arc), str(ldb), info, cursor.get(city, {}))
                    cursor[city] = newcur
                    verified.append(city)
                    print(f"  {city:16} merged +{newrows} rows  cursor={newcur}")
                except Exception as me:  # noqa
                    failed.append((city, f"merge/verify: {me}"))
        finally:
            sftp.close()

        if not args.dry_run:
            # Defensive persist: save the cursor unconditionally on every
            # non-dry-run pass. `cursor` is updated only for verified cities
            # (failed/reset cities keep their prior entry), so this never
            # advances the cursor for an unverified city — it only ensures
            # the file exists and reflects current in-memory state, so a
            # future run cannot silently fall back to "cursor missing -> full
            # history transfer" (D32 root cause: file vanished/never written
            # because the prior all-or-nothing gate skipped save on
            # verified=[]). Self-heal at startup is the primary defense; this
            # is the safety net.
            try:
                _save_cursor(cursor)
            except Exception as e:
                print(f"  !! cursor save FAILED ({e}); next run will "
                      f"self-heal from archive", file=sys.stderr)

        print("-" * 60)
        print(f"verified={len(verified)} reset={len(reset)} failed={len(failed)}")
        if reset:
            print(f"  !! RESET (VPS DB recreated — cursor FROZEN, NOT synced): "
                  f"{reset}  -> investigate before trusting these cities")
        for c, msg in failed:
            print(f"  !! FAIL {c}: {msg}  (cursor NOT advanced — safe retry)")
        if args.dry_run:
            print("dry-run: nothing merged, cursor unchanged.")
    finally:
        cli.exec_command(f"rm -rf {rstage}")
        shutil.rmtree(local_tmp, ignore_errors=True)
        cli.close()


if __name__ == "__main__":
    main()
