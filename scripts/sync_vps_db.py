#!/usr/bin/env python3
"""
sync_vps_db.py — Pull collector SQLite DBs from the VPS into DashBox-ML.

Windows-friendly (pure Python via paramiko/SFTP — no rsync, no Git Bash).

Direction : VPS (collector, READ-ONLY source) -> local data/raw (consumer).
Never writes to / deletes anything on the VPS. Never deletes local data
unless you explicitly pass --mirror (and it backs up local first anyway).

No personal info is hardcoded. Configure via scripts/.env (gitignored) or
environment variables. See scripts/sync_vps_db.env.example.

Auth: SSH key if VPS_SSH_KEY is set; else password from VPS_PASSWORD
(scripts/.env, gitignored) ; else a hidden interactive prompt (not stored).

Setup (one time):
    pip install paramiko
    copy scripts\\sync_vps_db.env.example  ->  scripts\\.env   and fill it.

Usage:
    python scripts/sync_vps_db.py --dry-run        # preview, change nothing
    python scripts/sync_vps_db.py                  # pull *.db + -wal/-shm
    python scripts/sync_vps_db.py --checkpoint     # force VPS WAL checkpoint first
    python scripts/sync_vps_db.py --consistent     # SQLite .backup in container, then pull
    python scripts/sync_vps_db.py --mirror         # also delete local DBs absent on VPS (asks)
    python scripts/sync_vps_db.py --no-backup      # skip backing up existing local data/raw
"""

import argparse
import getpass
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from glob import glob
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent


def load_env() -> None:
    """Load scripts/.env (KEY=VALUE). Environment variables take precedence."""
    env_file = SCRIPT_DIR / ".env"
    if not env_file.exists():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:  # env overrides file
            os.environ[key] = val


def cfg(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def die(msg: str, code: int = 1):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(code)


def main() -> None:
    load_env()

    ap = argparse.ArgumentParser(description="Sync VPS collector DBs -> local data/raw")
    ap.add_argument("--consistent", action="store_true",
                    help="per-DB SQLite online .backup inside the container, then pull")
    ap.add_argument("--checkpoint", action="store_true",
                    help="force WAL checkpoint(TRUNCATE) on the VPS first")
    ap.add_argument("--mirror", action="store_true",
                    help="delete local DBs not present on VPS (asks confirmation)")
    ap.add_argument("--no-backup", action="store_true",
                    help="skip backing up existing local data/raw")
    ap.add_argument("--dry-run", action="store_true",
                    help="list what would be transferred; change nothing")
    args = ap.parse_args()

    try:
        import paramiko  # noqa
    except ImportError:
        die("paramiko not installed. Run:  pip install paramiko")

    vps_ssh = cfg("VPS_SSH")
    vps_db_dir = cfg("VPS_DB_DIR")
    if not vps_ssh:
        die("VPS_SSH not set. Copy scripts/sync_vps_db.env.example -> scripts/.env and fill it.")
    if not vps_db_dir:
        die("VPS_DB_DIR not set (remote collector data dir, e.g. /root/DashBox/data).")

    user = cfg("VPS_USER")
    host = vps_ssh
    if "@" in vps_ssh:
        user, host = vps_ssh.split("@", 1)
    if not user:
        die("No SSH user. Use VPS_SSH=user@host or set VPS_USER.")

    port = int(cfg("VPS_PORT", "22") or "22")
    key_path = cfg("VPS_SSH_KEY") or None
    if key_path:
        key_path = os.path.expanduser(key_path)
        if not os.path.isfile(key_path):
            die(f"VPS_SSH_KEY points to a missing file: {key_path}")
    password = cfg("VPS_PASSWORD") or None
    container = cfg("VPS_CONTAINER", "dashbox") or "dashbox"
    local_dir = Path(cfg("LOCAL_DB_DIR") or (REPO_DIR / "data" / "raw")).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)

    vps_db_dir = vps_db_dir.rstrip("/")
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    print("== sync_vps_db.py ==")
    print(f"  from   : {user}@{host}:{vps_db_dir}  (read-only)")
    print(f"  into   : {local_dir}")
    print(f"  mode   : {'consistent' if args.consistent else 'raw'} "
          f"| checkpoint={int(args.checkpoint)} mirror={int(args.mirror)} "
          f"dry_run={int(args.dry_run)}")

    # --- Auth selection (priority: SSH key > VPS_PASSWORD > interactive prompt).
    #     Password is NEVER hardcoded: it comes from scripts/.env (gitignored),
    #     the VPS_PASSWORD env var, or a hidden interactive prompt (not stored). ---
    conn_kwargs = dict(
        hostname=host, port=port, username=user,
        timeout=20, auth_timeout=20, banner_timeout=20,
    )
    if key_path:
        auth_desc = f"key {key_path}"
        conn_kwargs.update(key_filename=key_path, allow_agent=True,
                           look_for_keys=True)
    else:
        if not password:
            try:
                password = getpass.getpass(
                    f"VPS password for {user}@{host} (input hidden, not stored): "
                )
            except (EOFError, KeyboardInterrupt):
                die("No password provided.")
        if not password:
            die("No SSH key and no password. Set VPS_SSH_KEY or VPS_PASSWORD, "
                "or enter the password when prompted.")
        auth_desc = "password"
        # Disable key/agent attempts so we go straight to password (avoids
        # 'too many auth failures' on servers with low MaxAuthTries).
        conn_kwargs.update(password=password, allow_agent=False,
                           look_for_keys=False)

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(**conn_kwargs)
    except paramiko.AuthenticationException:
        die(f"Authentication failed for {user}@{host} via {auth_desc}. "
            f"Check VPS_SSH/VPS_USER and the password/key.")
    except Exception as e:  # noqa
        die(f"SSH connect failed ({type(e).__name__}: {e}). "
            f"Test manually: ssh -p {port} {user}@{host}")

    def run(cmd: str, ignore_err: bool = False) -> str:
        _in, out, err = client.exec_command(cmd, timeout=120)
        rc = out.channel.recv_exit_status()
        o = out.read().decode(errors="replace")
        e = err.read().decode(errors="replace")
        if rc != 0 and not ignore_err:
            die(f"Remote command failed (rc={rc}): {cmd}\n{e.strip()}")
        return o.strip()

    remote_stage = None
    try:
        # --- Optional: force WAL checkpoint so .db is current & -wal small ---
        if args.checkpoint:
            print("-- checkpoint: wal_checkpoint(TRUNCATE) on VPS container "
                  f"'{container}' (best-effort)")
            run(
                f"docker exec {container} python3 -c \""
                "import glob,sqlite3;"
                "[ (lambda c: (c.execute('PRAGMA wal_checkpoint(TRUNCATE)'), c.close()))"
                "(sqlite3.connect(f)) for f in glob.glob('data/*.db')]\"",
                ignore_err=True,
            )

        src_dir = vps_db_dir
        if args.consistent:
            remote_stage = f"/tmp/dashbox_sync_{ts}"
            print(f"-- consistent: SQLite .backup via container '{container}' "
                  f"-> {remote_stage}")
            run(f"mkdir -p {remote_stage}")
            run(
                f"docker exec {container} python3 -c \""
                "import glob,os,sqlite3;os.makedirs('/tmp/_dbsync',exist_ok=True);"
                "[ (lambda s,d:(s.backup(d),d.close(),s.close()))"
                "(sqlite3.connect(f),sqlite3.connect('/tmp/_dbsync/'+os.path.basename(f)))"
                " for f in glob.glob('data/*.db')]\""
            )
            run(f"docker cp {container}:/tmp/_dbsync/. {remote_stage}/")
            run(f"docker exec {container} rm -rf /tmp/_dbsync", ignore_err=True)
            src_dir = remote_stage

        # --- SFTP: list remote DB files ---
        sftp = client.open_sftp()
        try:
            try:
                entries = sftp.listdir_attr(src_dir)
            except IOError as e:
                die(f"Cannot list remote dir {src_dir}: {e}")

            suffixes = (".db", ".db-wal", ".db-shm")
            remote_files = sorted(
                (a for a in entries if a.filename.endswith(suffixes)),
                key=lambda a: a.filename,
            )
            if not remote_files:
                die(f"No *.db files found in {src_dir}")

            # --- Backup existing local DBs before overwrite (safety) ---
            existing = glob(str(local_dir / "*.db"))
            if existing and not args.dry_run:
                print(
                    "\n  !! NOTE: this REPLACES local .db files (NOT a row-merge).\n"
                    "     If the VPS DBs don't contain your older local-only dates,\n"
                    "     run `python scripts/run_ingestion.py` on the CURRENT local\n"
                    "     DBs FIRST, then sync, then ingest again. DuckDB (incremental,\n"
                    "     idempotent) is the accumulator — it keeps old dates even after\n"
                    "     the .db is overwritten. Local backup is saved below regardless.\n"
                )
            if existing and not args.no_backup and not args.dry_run:
                bak = Path(f"{str(local_dir).rstrip(os.sep)}_backup_{ts}")
                bak.mkdir(parents=True, exist_ok=True)
                import shutil
                for f in existing:
                    shutil.copy2(f, bak / os.path.basename(f))
                print(f"-- backed up {len(existing)} local DBs -> {bak}")

            # --- Incremental pull: skip files whose size already matches ---
            n_get = n_skip = total = 0
            for a in remote_files:
                rpath = f"{src_dir}/{a.filename}"
                lpath = local_dir / a.filename
                if lpath.exists() and lpath.stat().st_size == a.st_size:
                    n_skip += 1
                    continue
                total += a.st_size
                if args.dry_run:
                    print(f"  WOULD GET {a.filename} ({a.st_size/1e6:.1f} MB)")
                    n_get += 1
                    continue
                tmp = local_dir / (a.filename + ".part")
                sftp.get(rpath, str(tmp))
                os.replace(tmp, lpath)  # atomic on same filesystem
                n_get += 1
                print(f"  got {a.filename} ({a.st_size/1e6:.1f} MB)")

            # --- Mirror: optionally delete local DBs absent on VPS ---
            if args.mirror and not args.dry_run:
                rnames = {a.filename for a in remote_files}
                orphans = [f for f in glob(str(local_dir / "*.db"))
                           if os.path.basename(f) not in rnames]
                if orphans:
                    print("MIRROR will DELETE local files absent on VPS:")
                    for f in orphans:
                        print("   ", os.path.basename(f))
                    if input("Type 'yes' to delete: ").strip() == "yes":
                        for f in orphans:
                            os.remove(f)
                        print(f"-- deleted {len(orphans)} orphan local DBs")
                    else:
                        print("-- mirror delete aborted")
        finally:
            sftp.close()

        if remote_stage:
            run(f"rm -rf {remote_stage}", ignore_err=True)
            remote_stage = None
    finally:
        if remote_stage:
            try:
                run(f"rm -rf {remote_stage}", ignore_err=True)
            except Exception:  # noqa
                pass
        client.close()

    # --- Summary + quick sanity ---
    if args.dry_run:
        print(f"== dry-run: {n_get} file(s) would transfer "
              f"(~{total/1e6:.1f} MB), {n_skip} unchanged ==")
        return
    dbs = sorted(glob(str(local_dir / "*.db")))
    tot_sz = sum(os.path.getsize(f) for f in dbs) / 1e9
    print(f"== done: {len(dbs)} city DBs in {local_dir} "
          f"({tot_sz:.2f} GB) | transferred {n_get}, skipped {n_skip} ==")
    for f in dbs[:5]:
        try:
            c = sqlite3.connect(f)
            tk = c.execute("SELECT COUNT(*) FROM ticks").fetchone()[0]
            cols = [r[1] for r in c.execute("PRAGMA table_info(observations)")]
            c.close()
            ovt = "YES" if "obs_valid_time" in cols else "no"
            print(f"  {os.path.basename(f):20} ticks={tk:>8}  obs_valid_time={ovt}")
        except Exception as e:  # noqa
            print(f"  {os.path.basename(f)}: INTEGRITY ERROR {e}")
    if len(dbs) > 5:
        print(f"  ... (+{len(dbs)-5} more; sample of 5)")


if __name__ == "__main__":
    main()
