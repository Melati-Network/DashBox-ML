# DashBox-ML Phase 1

Baseline ML pipeline for the Edge Extraction Engine (EEE).

## 📚 Documentation site

Full documentation (architecture, debt, edge investigation, ops, roles)
is available as a **MkDocs Material site** featuring navigation, search,
dark mode, and Mermaid diagrams + charts generated from real data.

```bash
pip install -r requirements-docs.txt
mkdocs serve   # preview di http://127.0.0.1:8000
mkdocs build   # output statis ke site/  (di-.gitignore)
```

Source files remain in plain-text Markdown (`.md`) under [`docs/`](docs/) — the HTML site is purely for rendering;
git diff & audit remain in plain-text Markdown.

## Architecture

```
Raw DBs (51 cities) → Aligner → Labels → Features → Training → Inference → Backtest
```

> Complete diagram (Mermaid, classifying source/store/proc/output) →
> [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#1-pipeline-data--decision).

## Quick Start

```bash
python run_pipeline.py --stage all     # aligner → labels → features → training → inference → backtest
```

For a correct, reproducible, leakage-aware run, follow the procedure below
— do not just run the line above and trust the numbers.

## Training — Correct End-to-End Procedure

> Read this whole section before training. Near-perfect metrics here are
> almost always **leakage or overfitting**, not edge. The pipeline has had
> confirmed label-leakage bugs (see
> `docs/archive/AUDIT_LABEL_LEAKAGE_2026-05-17.md`).

### Step 0 — Fresh data + GATE (prerequisite)

Training is only as honest as its data. First get current data and pass
the data GATE — follow **[`docs/WEEKLY_MAINTENANCE.md`](docs/WEEKLY_MAINTENANCE.md)**
(delta sync → `analyze_ingestion.py` GATE → DuckDB ingest). Do not train
on data that failed the GATE.

### Step 1 — Model snapshot is now automatic (D8)

`run_training.py` snapshots `models/<baseline_dir>/` to
`models/_snapshots/<dir>_<utc>/` **before** it overwrites anything
(atomic — a failed/partial run is revertible), keeping
`training.snapshot_retain` newest. Inference refuses or loudly warns on
a stale/inconsistent registry (`check_registry_health`;
`inference.strict_registry`). No manual `robocopy` needed. See
`docs/DEVELOPER_DEBT.md` D8. (Reverting artifacts does not undo a code
change — use git for that.)

### Step 2 — Run the pipeline

```powershell
python run_pipeline.py --stage all
# or stage-by-stage (same order):
#   run_aligner → run_labels → run_features → run_training → run_inference → run_backtest
```

Watch the training log: it must end with `Trained N/N models
successfully` where N = the count of **enabled** models (m2 is retired
by default — D9; m3 trains only at ≥15 days data). Each
price-exogenous model logs that it dropped the leak/price columns —
the single-source policy is `dashbox_ml/training/feature_policy.py`
(D4). If a `Banned (leak/price) columns reached feature set`
`RuntimeError` appears, stop and investigate — never ship that model.

### Step 3 — Sanity-read the metrics (the real GATE)

For every model compare **train vs test**, and judge by the **test**
metric only:

| Symptom | Verdict |
|---|---|
| `train_auc ≈ 0.999` (any model) | ⚠️ Normal GBDT memorisation by itself — **judge only by the group-disjoint test metric**, never train. |
| Each model logs `Group split: K/N markets train / rest test (disjoint by ['city','target_date'])` | ✅ Group-disjoint split is active (default). If this line is **absent**, grouping is off → market leakage risk. |
| Huge train↔test gap (e.g. m1 train_rmse 0.13 vs test 1.94; m7 test_auc ≈ 0.6) on **< ~80 days** | ⚠️ Honest but weak — too little data; not deployable, not a bug. |
| Inference warns `no imputation value for winning_bin` / `actual_temp_c` | ❌ Column leak regressed — stop. |
| Reasonable, *stable* test metric on **≥ ~80 days** with walk-forward CV active (`Walk-forward active: N fold(s)`, N≥2) **and** the Group split line present | ✅ Candidate worth a backtest. |

Data span is logged as `Data span: N days`. Below ~14 days there is only a
single time split (no CV) and **no metric is trustworthy** — collect more
calendar days before drawing conclusions.

### Step 4 — Backtest only a model that passed Step 3

`run_backtest.py` runs on the held-out test slice. A backtest of a leaky
or single-split model is meaningless — treat its PnL as noise until the
model has passed Step 3 on a sufficient span.

### Known limitation (do not skip)

`label_is_winning` / `label_is_impossible` / `winning_bin` /
`actual_temp_c` are per-`(city,target_date)` market outcomes. The
train/test split is **group-disjoint by default** (`training.group_split`
— split by market, resolution-ordered) which removed the proven market
leakage (audit §7, REMEDIATED). The methodology gap is also closed:
the spine is now return/mispricing vs price with an EV/Kelly decision
(D1/D2), price-feature firewall (D4), and a model↔market-price
circularity guard (D5/D13.5/D14). **The single remaining hard
constraint is data:** no metric is trustworthy until **D6** (≥ ~80
days; ~2026-08-03). Full open/closed status with evidence lives in
**[`docs/DEVELOPER_DEBT.md`](docs/DEVELOPER_DEBT.md)** /
**[`docs/DEVELOPER_DEBT_PLAN.md`](docs/DEVELOPER_DEBT_PLAN.md)** — read
it before trusting any output.

## Operations — VPS Data Sync & Ingestion

The collector runs on the VPS and appends to per-city SQLite DBs.

- **Local `data/raw/*.db` = append-only ARCHIVE / source of truth** —
  full fidelity (incl. `bids_json`/`asks_json` for future slippage/depth).
  Never overwritten, never pruned.
- **`scripts/sync_vps_delta.py` = incremental delta-append sync.** Pulls
  only rows above a per-(city,table) cursor
  (`pipeline/registry/sync_cursor.json`), gzipped; merges + verifies +
  advances the cursor only on success (idempotent retry; reset-detection).
  Non-disruptive: reads a consistent WAL snapshot, never stops the
  collector. Transfer size ∝ the weekly increment, not total history.
- **DuckDB `pipeline/db/*.duckdb` = training accumulator** — `run_ingestion.py`
  reads the archive incrementally + idempotently (dedup by PK,
  `MAX(timestamp)` delta) and drops heavy JSON for training. DuckDB is
  *derived*; the archive is what gets backed up.
- **`scripts/prune_vps.py` = self-gating VPS disk control** — separate,
  threshold-triggered, **dry-run by default**, never auto-runs after a
  sync. Deletes only old `ticks` that are already archived (id ≤ cursor)
  **and** in a 2nd backup; stops then always restarts the collector.

```powershell
# First time only — seed the archive (full pull) + create the cursor:
python scripts\sync_vps_delta.py --dry-run        # sanity, no changes
python scripts\sync_vps_delta.py

# Steady state (weekly): delta pull → GATE → ingest → pipeline
python scripts\sync_vps_delta.py
python scripts\analyze_ingestion.py               # ★ GATE (must pass)
python scripts\run_ingestion.py
python scripts\run_city_features.py
python scripts\run_city_labels.py
python scripts\train_cities.py
```

Config (no secrets in git): `copy scripts\sync_vps_db.env.example scripts\.env`
then fill `VPS_SSH`, `VPS_DB_DIR`, … `scripts/.env` is gitignored; SSH key
**or** username/password (env or hidden prompt — never hardcoded). Both
sync and prune share this file. Each tool has `--selftest` / `--dry-run`
and a documented header.

### Pipeline Sterilization & Clean Rebuild

If you fix upstream data quality issues, resolve label/feature bugs, or need to ensure a completely clean pipeline execution state, you must **sterilize** the local workspace. 

Running the sterilization utility removes all derived pipeline artifacts (DuckDB databases, Parquet feature/label caches, JSON registries, and trained model binaries) to guarantee no stale data or incorrect targets contaminate your rebuilt pipeline.

```powershell
# 1. Run a dry-run to see what will be targeted for deletion
python scripts/sterilize_pipeline.py --dry-run

# 2. Perform the sterilization (cleans cached DBs, features, labels, and models)
python scripts/sterilize_pipeline.py

# 3. Perform a clean rebuild of the entire pipeline
python scripts/run_ingestion.py --config config/config.yaml --full
python scripts/run_city_features.py --config config/config.yaml --full
python scripts/run_city_labels.py --config config/config.yaml --full
python scripts/train_cities.py --config config/config.yaml --force
```

> 📅 **Weekly routine** (delta sync + GATE + DuckDB ingest + verified
> backup + self-gating VPS prune so the collector always has free disk and
> the full history stays safe locally) — the complete unambiguous runbook
> is **[`docs/WEEKLY_MAINTENANCE.md`](docs/WEEKLY_MAINTENANCE.md)**.

## Modules

| Module | Path | Purpose |
|--------|------|---------|
| Aligner | `dashbox_ml/aligner/` | Fuse ticks + observations + forecasts into aligned snapshots |
| Labels | `dashbox_ml/labels/` | Generate ground-truth labels (returns, regimes, etc.) |
| Features | `dashbox_ml/features/` | Transform raw data into ~100 model-ready features |
| Training | `dashbox_ml/training/` | Train LightGBM models with time-series CV |
| Inference | `dashbox_ml/inference/` | Generate trading decisions from model predictions |
| Backtest | `dashbox_ml/backtest/` | Simulate trades and compute PnL metrics |

## Data Flow

| Stage | Input | Output |
|-------|-------|--------|
| Align | `data/raw/*.db` | `data/aligned/aligned_snapshots.parquet` |
| Labels | `data/aligned/*.parquet` | `data/labels/labels.parquet` |
| Features | `data/labels/*.parquet` | `data/featured/featured_v1.parquet` |
| Training | `data/featured/*.parquet` | `models/baseline_v1/*.pkl` |
| Inference | `data/featured/*.parquet` + model | `data/decisions/decisions_v1.parquet` |
| Backtest | `data/decisions/*.parquet` | `data/backtest/backtest_v1.parquet` + `.json` |

## Status

Codebase work for the debt plan **Phases 0–3 is complete** (decision
engine re-spine, EV/Kelly, group-disjoint split, price firewall,
venue-correct cost model, clean datasets, RR backtest, registry/leak
guards). **Nothing is performance-validated** — by design no metric or
PnL is trusted until **D6** (≥ ~80 days of collected data; ≈ 2026-08-03).
Any number produced before then is plumbing only, never performance.

Live, evidence-backed status per phase/item:
**[`docs/DEVELOPER_DEBT_PLAN.md`](docs/DEVELOPER_DEBT_PLAN.md)**.

## Notebooks

- `notebooks/01_data_exploration.ipynb` — Inspect raw data distributions
- `notebooks/02_feature_analysis.ipynb` — Feature importance & correlations
- `notebooks/03_backtest_results.ipynb` — PnL curves & per-city breakdown

## Known Limitations / Real Constraints

The three former Phase-1 limitations (count-based rolling, row-count
split, per-split imputation) are **FIXED** and regression-guarded in
`tests/test_pipeline.py` (time-based rolling, group-disjoint
timestamp split, train-only imputation). The constraints that actually
remain are tracked with evidence in
**[`docs/DEVELOPER_DEBT.md`](docs/DEVELOPER_DEBT.md)**:

- **Data sufficiency (D6)** — no metric trustworthy until ≥ ~80 days
  (≈ 2026-08-03); the single hard gate.
- **`taipei.db` corrupt (D7, 🟡)** — quarantined; 50/51 cities run;
  needs a maintainer VPS re-pull (runbook in `WEEKLY_MAINTENANCE.md`).
- **Live BUY_NO / aligner NO-spine (D12.4)** — measurable now via the
  clean dataset + RR backtest; the live-pipeline NO grain is a
  deliberate D6-era change.
- **Post-D6 calibration** — `min_net_return`/Kelly thresholds and the
  prob_win/risk models are intentionally uncalibrated until real data
  (D12/D14 #5, plan Phase 4).

## Project Docs

One authoritative home per topic (no duplication, no stale "canonical"):

| Topic | Doc |
|---|---|
| As-built architecture & decision engine | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Deferred work — what & why, evidence | [`docs/DEVELOPER_DEBT.md`](docs/DEVELOPER_DEBT.md) |
| Order, phases, dates, live status | [`docs/DEVELOPER_DEBT_PLAN.md`](docs/DEVELOPER_DEBT_PLAN.md) |
| Strategy north-star (conceptual only) | [`docs/EEE_v1.3.md`](docs/EEE_v1.3.md) |
| What the model learns / sources / "done" criteria | [`docs/parameter.md`](docs/parameter.md) |
| Operations runbook | [`docs/WEEKLY_MAINTENANCE.md`](docs/WEEKLY_MAINTENANCE.md) |
| Agent roles / process | `docs/ROLE_*.md`, `AGENTS.md` |
| Weekly report template | `docs/WEEKLY_REPORT_TEMPLATE.md` |
| Historical change log | `WORKLOG.md` |

`ARCHITECTURE_v1.0/v1.2.md` and the old EEE v1.2 are **retired** to
`docs/archive/` (superseded; in git history) — they described a
pre-audit system and must not be used.

> 🧾 **Known deferred work / strategy gaps** (re-spine to return target,
> EV/Kelly fusion, data-sufficiency, corrupt taipei, etc.) are tracked with
> full rationale in **[`docs/DEVELOPER_DEBT.md`](docs/DEVELOPER_DEBT.md)** —
> read it before trusting any model output. The **sequenced execution
> plan** (phases, dependency DAG, code-only vs calendar-gated, dates) is
> **[`docs/DEVELOPER_DEBT_PLAN.md`](docs/DEVELOPER_DEBT_PLAN.md)**.

Operational/ephemeral docs (audit reports, fix plans, work reports, strategy
notes) are kept **locally only** under `docs/archive/` (gitignored) — they are
history/working notes, not part of the shipped repo.

## Next Steps

All calendar-decoupled code work is done. What remains is **calendar-
gated** and tracked in
**[`docs/DEVELOPER_DEBT_PLAN.md`](docs/DEVELOPER_DEBT_PLAN.md)**:

- Collector runs 24/7 toward **D6** (≥ ~80 days, ≈ 2026-08-03);
  ~30-day checkpoint ≈ 2026-06-14.
- Post-D6: re-run + re-audit on a leak-free walk-forward, then
  calibrate thresholds / prob_win / risk models on real edge
  (plan Phase 4 — D12.1/.2/.3/.5, D14 #5, D13.1–.4).
- Maintainer action: re-pull `taipei.db` (D7).

This README is intentionally numbers-free; do not add metrics/PnL here
before D6.
