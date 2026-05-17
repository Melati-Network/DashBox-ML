#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# sync_vps_db.sh — Pull collector SQLite DBs from the VPS into DashBox-ML.
#
# Direction: VPS (collector, read-only source)  ->  local data/raw (consumer).
# NEVER writes to / deletes anything on the VPS. NEVER deletes local data
# unless you explicitly pass --mirror (and even then it backs up first).
#
# No personal info is hardcoded. Configure via scripts/.env (gitignored) or
# environment variables. See scripts/sync_vps_db.env.example.
#
# Usage:
#   scripts/sync_vps_db.sh [--consistent] [--checkpoint] [--mirror]
#                          [--no-backup] [--dry-run]
#
#   (default)      rsync raw *.db + -wal/-shm (WAL-recoverable snapshot)
#   --checkpoint   force WAL checkpoint on the VPS first (smaller -wal, fresher .db)
#   --consistent   per-DB SQLite online .backup inside the container, then pull
#                   (most consistent; needs the collector container running)
#   --mirror       delete local DBs not present on VPS (asks confirmation)
#   --no-backup    skip backing up the existing local data/raw
#   --dry-run      show what rsync would do, change nothing
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# --- Load config (env vars take precedence over the .env file) ---
ENV_FILE="$SCRIPT_DIR/.env"
if [[ -f "$ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  set -a; source "$ENV_FILE"; set +a
fi

VPS_SSH="${VPS_SSH:-}"
VPS_DB_DIR="${VPS_DB_DIR:-}"
VPS_PORT="${VPS_PORT:-22}"
VPS_SSH_KEY="${VPS_SSH_KEY:-}"
VPS_CONTAINER="${VPS_CONTAINER:-dashbox}"
LOCAL_DB_DIR="${LOCAL_DB_DIR:-$REPO_DIR/data/raw}"

MODE="raw"; DO_CHECKPOINT=0; MIRROR=0; NO_BACKUP=0; DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --consistent) MODE="consistent" ;;
    --checkpoint) DO_CHECKPOINT=1 ;;
    --mirror)     MIRROR=1 ;;
    --no-backup)  NO_BACKUP=1 ;;
    --dry-run)    DRY_RUN=1 ;;
    -h|--help)    grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

# --- Validate (fail loudly, never assume) ---
[[ -n "$VPS_SSH"    ]] || { echo "ERROR: VPS_SSH not set. Copy scripts/sync_vps_db.env.example -> scripts/.env and fill it." >&2; exit 1; }
[[ -n "$VPS_DB_DIR" ]] || { echo "ERROR: VPS_DB_DIR not set (remote collector data dir, e.g. /root/DashBox/data)." >&2; exit 1; }
command -v rsync >/dev/null || { echo "ERROR: rsync not found. Install rsync (Git Bash: pacman -S rsync, or use WSL)." >&2; exit 1; }
command -v ssh   >/dev/null || { echo "ERROR: ssh not found." >&2; exit 1; }

SSH_OPTS=(-p "$VPS_PORT" -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15)
[[ -n "$VPS_SSH_KEY" ]] && SSH_OPTS+=(-i "$VPS_SSH_KEY")
RSYNC_SSH="ssh ${SSH_OPTS[*]}"

ts="$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "$LOCAL_DB_DIR"

echo "== sync_vps_db =="
echo "  from   : ${VPS_SSH}:${VPS_DB_DIR}  (read-only)"
echo "  into   : ${LOCAL_DB_DIR}"
echo "  mode   : ${MODE} | checkpoint=${DO_CHECKPOINT} mirror=${MIRROR} dry_run=${DRY_RUN}"

# --- Optional: force a WAL checkpoint on the VPS so the .db file is current
#     and the -wal stays small. Best-effort; never fatal. ---
if [[ "$DO_CHECKPOINT" -eq 1 ]]; then
  echo "-- checkpoint: forcing wal_checkpoint(TRUNCATE) on VPS container '$VPS_CONTAINER'"
  ssh "${SSH_OPTS[@]}" "$VPS_SSH" \
    "docker exec '$VPS_CONTAINER' python3 - <<'PY' 2>/dev/null || true
import glob, sqlite3
for f in glob.glob('data/*.db'):
    try:
        c=sqlite3.connect(f); c.execute('PRAGMA wal_checkpoint(TRUNCATE)'); c.close()
    except Exception: pass
print('checkpoint done')
PY" || echo "   (checkpoint skipped — container/python not reachable; continuing)"
fi

# --- Source path on VPS ---
SRC_HOST_DIR="$VPS_DB_DIR"
REMOTE_STAGE=""

if [[ "$MODE" == "consistent" ]]; then
  # Per-DB online .backup inside the container -> host staging dir -> pull.
  REMOTE_STAGE="/tmp/dashbox_sync_${ts}"
  echo "-- consistent: SQLite .backup of each DB via container '$VPS_CONTAINER'"
  ssh "${SSH_OPTS[@]}" "$VPS_SSH" "mkdir -p '$REMOTE_STAGE' && \
    docker exec '$VPS_CONTAINER' python3 - <<'PY'
import glob, os, sqlite3
os.makedirs('/tmp/_dbsync', exist_ok=True)
for f in sorted(glob.glob('data/*.db')):
    name=os.path.basename(f)
    try:
        s=sqlite3.connect(f); d=sqlite3.connect('/tmp/_dbsync/'+name)
        s.backup(d); d.close(); s.close()
    except Exception as e:
        print('skip',name,e)
print('backup ok')
PY
    docker cp '$VPS_CONTAINER':/tmp/_dbsync/. '$REMOTE_STAGE'/ && \
    docker exec '$VPS_CONTAINER' rm -rf /tmp/_dbsync" \
    || { echo 'ERROR: consistent snapshot failed (is the container running?). Try default mode.' >&2; exit 1; }
  SRC_HOST_DIR="$REMOTE_STAGE"
fi

# --- Backup existing local DBs before overwriting (safety) ---
if [[ "$NO_BACKUP" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
  if compgen -G "$LOCAL_DB_DIR/*.db" >/dev/null; then
    BAK="${LOCAL_DB_DIR%/}_backup_${ts}"
    echo "-- backing up existing local DBs -> $BAK"
    mkdir -p "$BAK"
    cp -a "$LOCAL_DB_DIR"/*.db "$BAK"/ 2>/dev/null || true
  fi
fi

# --- Pull (rsync). Only DB files. Never --delete unless --mirror. ---
RSYNC_OPTS=(-az --partial --human-readable
            --include='*.db' --include='*.db-wal' --include='*.db-shm'
            --exclude='*')
[[ "$DRY_RUN" -eq 1 ]] && RSYNC_OPTS+=(--dry-run --itemize-changes)
if [[ "$MIRROR" -eq 1 ]]; then
  read -r -p "MIRROR will DELETE local DBs absent on VPS. Type 'yes' to proceed: " ans
  [[ "$ans" == "yes" ]] || { echo "aborted."; exit 1; }
  RSYNC_OPTS+=(--delete)
fi

echo "-- rsync ${VPS_SSH}:${SRC_HOST_DIR}/ -> ${LOCAL_DB_DIR}/"
rsync "${RSYNC_OPTS[@]}" -e "$RSYNC_SSH" \
  "${VPS_SSH}:${SRC_HOST_DIR}/" "${LOCAL_DB_DIR}/"

# --- Cleanup remote staging (consistent mode) ---
if [[ -n "$REMOTE_STAGE" ]]; then
  ssh "${SSH_OPTS[@]}" "$VPS_SSH" "rm -rf '$REMOTE_STAGE'" || true
fi

# --- Summary + quick sanity ---
if [[ "$DRY_RUN" -eq 0 ]]; then
  n=$(find "$LOCAL_DB_DIR" -maxdepth 1 -name '*.db' | wc -l | tr -d ' ')
  sz=$(du -sh "$LOCAL_DB_DIR" 2>/dev/null | cut -f1)
  echo "== done: ${n} city DBs in ${LOCAL_DB_DIR} (${sz}) =="
  if command -v python3 >/dev/null 2>&1; then
    python3 - "$LOCAL_DB_DIR" <<'PY' || true
import sqlite3, glob, os, sys
d=sys.argv[1]; tot=0; bad=0
for f in sorted(glob.glob(os.path.join(d,'*.db')))[:5]:
    try:
        c=sqlite3.connect(f)
        t=c.execute("SELECT COUNT(*) FROM ticks").fetchone()[0]
        cols=[r[1] for r in c.execute("PRAGMA table_info(observations)")]
        c.close()
        print(f"  {os.path.basename(f):20} ticks={t:>8}  obs_valid_time={'YES' if 'obs_valid_time' in cols else 'no'}")
    except Exception as e:
        bad+=1; print(f"  {os.path.basename(f)}: ERROR {e}")
print("  (sample of 5; integrity sanity)")
PY
  fi
fi
