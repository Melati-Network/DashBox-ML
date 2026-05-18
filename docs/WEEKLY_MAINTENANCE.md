# Weekly Maintenance Runbook — Delta Sync · Backup · VPS Disk Control

**Goal:** every week, with zero data loss and without ever disturbing the
collector: (a) pull only the new rows from the VPS into the local
append-only archive, (b) keep a verified 2nd backup, (c) keep the DuckDB
training store accumulating, and (d) only when the VPS disk is genuinely
filling up, prune old already-archived ticks so the collector always has
free disk.

**Cadence:** once a week (e.g. every Sunday), ~20–40 min, mostly waiting.
Steps 0–4 are routine and always run. Step 5 (VPS prune) is self-gating —
it does nothing unless the VPS disk is high *and* every safety gate passes.

---

## Mental model (read once — this is the whole design)

1. **Local `data/raw/<city>.db` = the append-only ARCHIVE and the single
   source of truth.** It holds the full history at full fidelity
   (including `bids_json`/`asks_json`, needed for future slippage/depth
   features). It is **never overwritten and never pruned.**
2. **The cursor = `pipeline/registry/sync_cursor.json`.** Per
   (city, table) it records the highest VPS rowid already *verified* into
   the archive. It only advances after a delta is durably merged **and**
   row-count-verified. A failed/partial sync leaves it untouched → the
   next run safely retries the same delta (idempotent).
3. **The VPS = a disposable rolling window.** Old ticks there are safe to
   delete *only after* they are in the archive (id ≤ cursor) **and** in an
   independent 2nd backup.
4. **DuckDB `pipeline/db/*.duckdb` = the training accumulator.** Ingestion
   reads the archive incrementally/idempotently and drops the heavy JSON
   for training. DuckDB is *derived* from the archive — the archive, not
   DuckDB, is what must be backed up to be safe.
5. **Sync is non-disruptive.** `sync_vps_delta.py` reads the live SQLite
   over a consistent WAL snapshot — the collector is **never stopped for a
   sync**. The only step that ever stops the collector is an *approved*
   prune, which always restarts it.
6. **Only `ticks` is ever pruned, only on the VPS.** observations,
   forecast_snapshots/hourly, resolutions, midday_resolutions,
   market_info, bin_tokens are tiny and label/issuance-critical — never
   pruned anywhere, ever.

---

## Prerequisites (one-time)

1. `pip install paramiko`
2. `copy scripts\sync_vps_db.env.example scripts\.env` and fill it in
   (`scripts/.env` is gitignored — never commit it):
   - **Sync:** `VPS_SSH`, `VPS_DB_DIR` (auth = `VPS_SSH_KEY`, or
     `VPS_PASSWORD`, or leave both unset for a hidden prompt).
   - **Prune:** `VPS_CONTAINER` (collector container, default `dashbox`),
     optionally `VPS_COMPOSE_DIR` (default = parent of `VPS_DB_DIR`),
     `BACKUP_DB_DIR` (**required** for prune — see Step 4),
     `PRUNE_RETAIN_DAYS` (default 14), `PRUNE_MIN_USAGE` (default 70).
3. **Seed run (first time only).** With no cursor yet, the first delta is
   the *whole* DB, so this first pull is a full copy that creates the
   archive and the cursor:
   ```powershell
   python scripts\sync_vps_delta.py --dry-run   # sanity: lists cities + row counts
   python scripts\sync_vps_delta.py             # creates data\raw\*.db + sync_cursor.json
   ```
   After the seed, every later run transfers only the weekly increment.
4. Local disk has plenty of free space (the archive grows forever; a few
   hundred GB lasts years — 3 TB lasts effectively forever).

---

## Weekly steps

### Step 0 — Pre-flight (1 min)
```powershell
Get-PSDrive D | Select-Object Used,Free        # local free space
```
That's enough — the VPS disk number is reported automatically by Step 1
and Step 5, so no manual SSH is needed.

### Step 1 — Delta sync (non-disruptive; 1–10 min)
```powershell
python scripts\sync_vps_delta.py --dry-run     # plan: per-city new-row counts, no changes
python scripts\sync_vps_delta.py               # append-only merge + verify + advance cursor
```
What it guarantees: transfers only rows above the cursor, gzipped;
merges into the archive in one transaction; **verifies** local
`MAX(id)` and the exact `(prev,new]` row count match what the VPS
reported; only then advances the cursor for that city. The collector is
**not** touched.

Read the summary line: `verified=N reset=R failed=F`.

- **`failed`** cities: the cursor was *not* advanced — safe to just re-run
  Step 1 (idempotent). If it keeps failing, investigate before Step 5.
- **`reset`** cities: the VPS DB was recreated/lost (VPS `MAX(id)` fell
  below the cursor). The script **refused** it and froze the cursor.
  **STOP** — do not prune; see *Reset / failure handling* below.

### Step 2 — ★ GATE: verify the pulled data (2 min, MANDATORY)
```powershell
python scripts\analyze_ingestion.py            # reads the local archive
```
GATE **PASSES** only if **all** hold:
- `oVT` / `fcHash` are **not ABSENT** for recent data (collector is the
  post-fix version with `obs_valid_time` + `forecast_content_hash`).
- `join%` is in its normal band (not collapsed near 0).
- span / date range **advanced** vs last week (new data really arrived).
- per-city row counts look sane (no city silently empty).
- **no city is `CORRUPT`** (nor `OPEN_ERROR`) — see *Corrupt city DB*
  below; a malformed DB must never be ingested.
- **no city is `STALE_COLLECTOR`** — the `[FAIL] STALE_COLLECTOR`
  footer is a real dead/stalled weather collector (had recent ticks ⇒
  a market was active, yet weather stalled). A `MARKET_GAP` `[INFO]`
  footer is **benign and PASSES** (stale weather but no market ⇒ the
  collector correctly didn't collect; auto-recovers — D19).

> ⚠️ **Diurnal-cycle caveat (D17, data-proven 2026-05-18).** Polymarket
> weather markets resolve ≈ 02:00–04:00 UTC and the next day's markets
> are discovered ≈ 16:00–23:00 UTC, so **every day there is a normal
> ~02:00→16:00 UTC window with NO active market / no new ticks** while
> obs+forecast keep flowing. Do **not** read "ticks/span didn't advance"
> or low join% during that window as a failure. Judge **collector
> health by obs/forecast freshness, not by ticks**. A genuine dead
> collector shows obs **and** forecast frozen / far below the
> cross-city baseline. **This is now automated:** `analyze_ingestion`
> emits `STALE_COLLECTOR` (real fault, `[FAIL]`, GATE fails) vs
> `MARKET_GAP` (benign no-market, `[INFO]`, GATE passes) via the D19
> conjunction guard — you no longer apply this caveat by hand, just
> read the footer.
- Step 1 reported `reset=0` and `failed=0` (or failures understood).

❌ **If the GATE fails: STOP. Do NOT run Step 5. Do NOT delete any
backup.** Investigate (collector not redeployed? sync incomplete? a
reset?) before trusting this week's data.

### Corrupt city DB (detect / repair) — D7

A malformed SQLite image usually **opens fine and only fails on READ**,
so without an explicit check a corrupt city silently looks like
`NO_TICKS` ("no data yet") and gets dropped. Step 2 now classifies it
distinctly:

```
taipei          CORRUPT ['quick_check: *** in database main *** ...']
status breakdown: {'OK': 49, 'NO_RESOLUTION': 1, 'CORRUPT': 1}
[FAIL] CORRUPT database(s): ['taipei'] -- the GATE MUST FAIL. ...
```

**Detect.** `python scripts\analyze_ingestion.py` → any city with
status **`CORRUPT`** (or the `[FAIL] CORRUPT database(s)` footer) fails
the GATE. (`analyze_ingestion._integrity_problem` runs
`PRAGMA quick_check` + a `ticks` read probe per city.)

**Repair (in order):**
1. **Quarantine** the bad file so it stops poisoning runs (reversible,
   `data/raw` is gitignored — no git impact):
   ```powershell
   mkdir data\raw\_corrupt 2>$null
   move data\raw\<city>.db data\raw\_corrupt\<city>.db.corrupt-<date>
   ```
   The pipeline then cleanly skips that city until it is restored.
2. **Re-pull the authoritative copy from the VPS** — the collector's
   live DB is the source of truth. Either pull just that one file
   (preferred, minimal) with `scp`/`rsync` of `data/raw/<city>.db` using
   the host/path from your `scripts/sync_vps_db.env` (see
   *Prerequisites*), **or** run the full mirror sync
   `python scripts\sync_vps_db.py` (refreshes all of `data/raw`).
   ⚠️ The **delta** sync (`sync_vps_delta.py`) does NOT fix corruption —
   it appends onto the broken local base; you need a **full** re-pull
   of that file.
3. `.recover` is **only** viable if a `sqlite3` CLI is on PATH AND the
   corruption is not in a primary table. Note: `taipei.db` (2026-05-17)
   was malformed at the **`ticks` b-tree root** — 0 rows recoverable in
   pure Python, no `sqlite3` CLI present → **re-pull was mandatory**.
   Do not trust a partially-`.recover`-ed price table (silent-edge
   risk, same class as the leakage audit).
4. Re-run Step 2; confirm the city is no longer `CORRUPT` and its
   span/rows look sane before Step 3.

> 📌 **Open item (D7):** `data/raw/_corrupt/taipei.db.corrupt-2026-05-17`
> is quarantined; restoring taipei (51/51 cities) requires the VPS
> re-pull above — a maintainer action with VPS credentials, tracked in
> `docs/DEVELOPER_DEBT.md` D7 until done.

### Step 3 — Ingest into the DuckDB training store (2–10 min)
```powershell
python scripts\run_ingestion.py
python scripts\analyze_ingestion.py --source duckdb   # confirm DuckDB advanced
```
Incremental + idempotent (dedup by PK + `MAX(timestamp)` delta); heavy
JSON is dropped here for training only — the archive keeps full fidelity.

### Step 4 — Backup snapshot (the 2nd copy that gates the prune; 3–15 min)
A prune is only allowed if an **independent** copy of the archive covers
the cursor. This step *is* that copy. Back up the archive **and** the
cursor registry (DR needs both), plus the DuckDB store:
```powershell
# 4a. The mirror that prune_vps.py checks (point BACKUP_DB_DIR at this):
robocopy D:\DashBox-ML\data\raw  D:\dashbox_backups\latest\data_raw  /MIR /R:1 /W:1

# 4b. DuckDB store + the cursor registry (for disaster recovery):
robocopy D:\DashBox-ML\pipeline  D:\dashbox_backups\latest\pipeline  /MIR /R:1 /W:1

# 4c. A dated weekly snapshot for retention:
$wk = Get-Date -UFormat "%Y-W%V"
robocopy D:\dashbox_backups\latest  "D:\dashbox_backups\$wk"  /MIR /R:1 /W:1
```
Set `BACKUP_DB_DIR=D:/dashbox_backups/latest/data_raw` in `scripts/.env`.

**Retention:** keep weekly folders 8 weeks; on the 1st of the month copy
that week into `D:\dashbox_backups\monthly\<YYYY-MM>` and keep monthly
forever. *(Ideal: also mirror `monthly\` to a 2nd physical drive.)*

### Step 5 — VPS disk control (self-gating; only acts if disk is high)
Always run the dry-run — it is read-only, never stops the collector, and
tells you the exact plan and the disk %:
```powershell
python scripts\prune_vps.py                    # DRY-RUN: gates + plan, changes nothing
```
- If it prints *"disk NN% < 70% threshold — nothing to do"* → you're
  done. The collector has plenty of disk; nothing to prune this week.
- If it lists eligible cities and a `ticks to delete` total, and **Step 2
  GATE passed and Step 4 backup is done**, apply it:
  ```powershell
  python scripts\prune_vps.py --apply          # asks you to type 'yes'
  ```

`--apply` will, **per city, only if every gate passes** (cursor present;
VPS `MAX(id)` ≥ cursor i.e. no reset; local archive covers the cursor;
the `BACKUP_DB_DIR` copy covers the cursor): stop the collector, delete
only `ticks` with `id ≤ cursor AND timestamp older than retain-days`,
`VACUUM` per city (incremental so VACUUM scratch fits even on a near-full
disk), then **always restart the collector** and show its logs + the new
disk %. Any refused city is reported and left fully intact. The cursor
and the local archive are never modified by prune.

> Tune cutoff/threshold via `--retain-days` / `--min-usage` (or the env
> defaults). `--force` ignores only the disk-% trigger (all data-safety
> gates still apply). `--city <name>` limits scope. `--skip-backup-check`
> exists but is **discouraged** — it removes the 2nd-copy gate.

### Step 6 — Post-checks + log (2 min)
- If you pruned: `prune_vps.py` already showed `docker logs` and the
  before/after disk %. Confirm the collector is `Up` and logs show
  ticks/observations resuming with no `DB_LOCKED`.
- Record the run in **`WORKLOG.md`**: date, `verified/reset/failed`
  counts, GATE pass/fail, whether you pruned, and VPS used% before/after.

---

## Retention policy (summary)

| Table | VPS | Local archive |
|-------|-----|---------------|
| `ticks` | keep last **14 days**; prune older **after** archived (id ≤ cursor) **and** in the 2nd backup | keep **ALL**, full fidelity (incl. `bids_json`/`asks_json`) |
| observations, forecast_snapshots, forecast_hourly | **keep ALL** (tiny, label/issuance-critical) | keep ALL |
| resolutions, midday_resolutions, market_info, bin_tokens | **keep ALL** (tiny, join/label keys; sync re-copies them so backfills land) | keep ALL |

Prune trigger: VPS data-disk `used% ≥ 70` (`PRUNE_MIN_USAGE`). Cutoff:
14 days (`PRUNE_RETAIN_DAYS`) — raise it if you ever miss >1 weekly sync.

---

## Reset / failure handling

- **`failed=` in Step 1:** cursor frozen for those cities. Re-run Step 1
  (idempotent). Persistent failure → check VPS reachability / disk /
  `paramiko` before doing anything else. Do **not** prune failed cities.
- **`reset=` in Step 1 (VPS DB recreated/lost):** the script refused to
  sync it and froze the cursor so it can't silently lose the gap. Decide:
  the local archive still holds everything up to the old cursor. If the
  VPS genuinely restarted from empty, the gap is unrecoverable (it was
  never collected) — only then, after confirming, manually reconcile the
  cursor for that city. **Never** prune a `reset` city (its VPS `MAX(id)`
  is below the cursor; pruning by `id ≤ cursor` would wipe the new DB —
  the prune tool refuses this automatically as an extra guard).

---

## Hard DO-NOT list

- ❌ Don't run Step 5 `--apply` unless the Step 2 GATE passed **and** the
  Step 4 backup completed and covers the cursor.
- ❌ Don't `rm`/`VACUUM`/prune a `.db` while the collector is running —
  always go through `prune_vps.py` (it stops/restarts the collector).
- ❌ Don't prune anything except old `ticks`, and only on the VPS.
- ❌ Don't ever overwrite, prune, or "clean" the local `data/raw/*.db`
  archive — it is the source of truth.
- ❌ Don't `git add scripts/.env` (secrets). Don't `docker compose
  down -v` / `docker volume prune` / `rm -rf data` on the VPS.
- ❌ Don't hand-edit `pipeline/registry/sync_cursor.json` except the
  documented reset-reconciliation case.

---

## Disaster recovery

- **A VPS DB is lost/corrupt:** the full history is in the local archive.
  Stop the collector → copy a known-good `data/raw/<city>.db` (or a
  backup) up to `VPS_DB_DIR` → `docker compose up -d`. The collector
  resumes appending. (The cursor still matches what's archived; the next
  sync continues cleanly.)
- **The local archive is lost:** restore `data/raw` **and**
  `pipeline/registry/sync_cursor.json` together from
  `D:\dashbox_backups\latest` (or a dated/monthly snapshot). The cursor
  must match the restored archive — restoring the archive without its
  cursor (or vice-versa) breaks the delta contract; always restore both
  from the *same* snapshot.
- **The cursor is lost but the archive is intact:** delete
  `sync_cursor.json` and re-run Step 1 — it re-seeds (full pull); the
  append-only `INSERT OR IGNORE` merge dedups, so no duplication. (Slower
  for one run, but always safe.)

---

## Known watch-item (track, not weekly)

`analyze_ingestion.py` reports `join%` — historically ~50% of YES ticks
fail the `bin_tokens`/`market_info` join (token/condition linkage) and
never reach features. This is a data-quality issue worth a separate
investigation; if `join%` trends **down** week over week, escalate.

---

*Owner: ops. Linked from README. Tools: `scripts/sync_vps_delta.py`
(append-only delta sync), `scripts/prune_vps.py` (self-gating VPS prune),
`scripts/analyze_ingestion.py` (the GATE). Each has `--selftest` /
`--dry-run`. Update thresholds here if the collection rate or VPS disk
size changes.*
