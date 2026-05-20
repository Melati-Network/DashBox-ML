# DashBox-ML — Architecture (as-built)

> **Status:** CURRENT. This is the single source of truth for the
> *as-built* architecture. It supersedes `ARCHITECTURE_v1.0.md`
> (pre-implementation draft) and `ARCHITECTURE_v1.2.md` (described the
> heuristic `fusion_score` that **D2 removed**) — both archived to
> `docs/archive/` (and in git history).
>
> - *What & why* of deferred work, *order & when*, live status →
>   **`DEVELOPER_DEBT.md`** + **`DEVELOPER_DEBT_PLAN.md`** (authoritative
>   for phase/status — this file does not restate it).
> - *Strategy rationale / north-star* → the conceptual EEE design doc.
> - *What the model learns, from which sources, expected outcome,
>   learning timeline, minimum "done" criteria* → **`parameter.md`**.
> - *Operations* (sync, GATE, ingest, backup, prune) →
>   **`WEEKLY_MAINTENANCE.md`**.
>
> **No performance numbers appear in this document, by policy.** Nothing
> is performance-validated until **D6** (≥ ~80 days data; ≈ 2026-08-03).

---

## 1. Pipeline (data → decision)

```mermaid
flowchart TD
    VPS["VPS collector"] -->|"sync_vps_delta.py<br/>(delta-append)"| RAW["data/raw/*.db<br/>per-city SQLite — ARCHIVE / source of truth<br/>51 cities (taipei quarantined, D7 🟡)"]
    RAW -->|"run_ingestion.py<br/>(incremental, dedup, drops heavy JSON)"| DUCK["pipeline/db/*.duckdb<br/>training accumulator (derived)"]
    DUCK --> ALIGN["Aligner<br/>(dashbox_ml/aligner)"]
    ALIGN --> LBL["Labels<br/>(labels)"]
    LBL --> FEAT["Features<br/>(features)"]
    FEAT --> TRAIN["Multi-Trainer<br/>(training/multi_trainer)"]
    TRAIN --> REG["Registry"]
    REG --> INFER["MultiModelInference<br/>(inference/multi_model)"]
    INFER --> FUS["FusionEngine<br/>(inference/fusion)"]
    FUS --> DEC["Decisions"]
    DEC --> BT["Backtest<br/>(backtest/engine)"]

    classDef src fill:#FFF3E0,stroke:#FB8C00,color:#000
    classDef store fill:#E8F5E9,stroke:#2E7D32,color:#000
    classDef proc fill:#E3F2FD,stroke:#1565C0,color:#000
    classDef out fill:#F3E5F5,stroke:#6A1B9A,color:#000
    class VPS src
    class RAW,DUCK,REG store
    class ALIGN,LBL,FEAT,TRAIN,INFER,FUS proc
    class DEC,BT out
```

Derived, read-only side datasets (memory-bounded, incremental):
- `dashbox_ml/datasets/clean_markets.py` (**D15**) — per-`condition_id`
  market, YES **and** NO series, dead-quote flag, terminal outcome from
  the resolution tables → `data/clean_markets/*.parquet`.
- `dashbox_ml/datasets/orderbook_features.py` (**D11**) — compact L2
  scalars (microprice, $Y-walked slippage, depth, imbalance) +
  `maker_fill_band()` (D11.5, explicit optimistic/pessimistic
  assumption) → `data/orderbook_features/*.parquet`. Raw
  `bids_json`/`asks_json` never leave the extractor.

## 2. Model zoo

| Key | Type | Target | Role |
|---|---|---|---|
| m1_temp_regression | regression | `label_actual_temp_c` | **spine** → price-free `model_prob` via `norm.cdf` |
| m3_return_2h | regression | `label_realized_return_2h` | return signal (trains only at ≥15 d) |
| m4_prob_positive | binary | `label_prob_positive` | confidence gate |
| m5_regime | multiclass | `label_regime` | regime gate |
| m6_is_winning | binary | `label_is_winning` | EXTENDED-hold selector only |
| m7_is_impossible | binary | `label_is_impossible` | hard FORCE_EXIT block |
| m8_return_sign | multiclass | `label_return_2h_sign` | sign-conflict veto |

**m2 (`winning_bin`) is RETIRED** (D9 — near-chance group-disjoint,
subsumed by the m1 distribution + m3; default OFF, config-toggleable).
m1/m6/m7 (+ m2 if ever re-enabled) are **price-exogenous** per the
single-source policy `dashbox_ml/training/feature_policy.py` (**D4**).

## 3. Training

- Global model scope (per-city path exists but FusionEngine is global).
- **Group-disjoint split** keyed by `(city, target_date)`, ordered by
  resolution — a market never straddles train/test (audit §7). Applies
  to time-split, every walk-forward fold (purged), and the final
  holdout.
- Adaptive walk-forward: `train_days = min(max, max(min, span −
  test − 1))`; per-fold imputation (train-only); LabelEncoder fixed
  once over the full label space for multiclass.
- **Feature policy (D4):** `feature_policy.py` declares groups
  (`post_resolution_truth` = LEAK_COLS, banned for all;
  `contract_price` = PRICE_FEATURE_COLS, banned for `outcome`-role
  models) + `assert_no_banned()` tripwire.
- **Registry guard (D8):** `model_guard.snapshot_models()` snapshots
  `models/<baseline_dir>/` → `models/_snapshots/` before training
  overwrites it; `check_registry_health()` refuses/warns on a
  missing/inconsistent/stale registry at inference.

## 4. Decision engine (`inference/fusion.py`)

Faithful to EEE §9.1/§9.2/§11 — **the heuristic multiplicative
`fusion_score` was removed by D2**:

1. `model_prob = norm.cdf((pred_tmax − bin)/sigma)` (price-free — D4),
   `market_prob = mid_price`, `gross_edge = model_prob − market_prob`.
2. Cost stack via the single source `dashbox_ml/utils/cost_model.py`
   (**D14**): trading fee = `feeRate·p·(1−p)` (price-point, taker-only,
   maker 0; category rate, gas ≈ 0 — sponsored flow), plus
   spread/slippage.
3. **D13.5 unit contract:** internal math is price-point; the decision
   **gate is return space** — trade iff
   `net_return = net_edge / entry_price ≥ min_net_return`
   (`min_net_return` is an UNCALIBRATED placeholder until D14 #5/D6).
4. `prob_win`, `ev`, the **Five Guards** (§11.1), m8 sign-conflict
   veto, **fractional Kelly** sizing (cap), EXTENDED vs TIME_BOXED.
5. **D5 circularity guard:** records `corr(model_prob, market_prob)` on
   the live decision set (→ `signal_breakdown.json`); loud-warns ≥
   `market_corr_warn`; opt-in `suppress_on_market_corr`.

Backtest (`backtest/engine.py`) uses the **same** `cost_model` +
return-space gate (live ≡ backtest). `backtest/rr_backtest.py` (**D3**)
measures realized-return-after-spread on the D15 clean dataset for YES
**and** NO (D12.4 measurement), group-disjoint by construction —
**plumbing only until D6**.

## 5. Invariants (must always hold)

- Group OVERLAP == 0 by `(city,target_date)` in every split.
- No `LEAK_COLS` ever reaches any model; no `PRICE_FEATURE_COLS`
  reaches a price-exogenous model (tripwire raises).
- Live and backtest costs come from one `cost_model` module.
- `model_prob` must not merely track `market_prob` (D5).
- No metric/PnL is performance until **D6**.

The codebase-health oracle is `tests/test_d10_pipeline_smoke.py`
(**D10**) — runs the whole global pipeline on time-rescaled data in
seconds; per-item tests `tests/test_dNN_*.py`.

## 6. Storage map (all of `data/`, `models/`, `pipeline/` gitignored)

| Path | Content |
|---|---|
| `data/raw/*.db` | append-only per-city archive (source of truth) |
| `pipeline/db/*.duckdb` | training accumulator (derived) |
| `data/{aligned,labels,featured,decisions,backtest}/` | pipeline stages |
| `data/clean_markets/*.parquet` | D15 clean per-market dataset |
| `data/orderbook_features/*.parquet` | D11 L2 scalars |
| `models/<baseline_dir>/` + `registry.json` | trained artifacts |
| `models/_snapshots/` | D8 pre-train snapshots |
| `pipeline/registry/sync_cursor.json` | delta-sync cursor |
| `data/raw/_corrupt/` | quarantined corrupt DBs (D7) |

---

*Maintained alongside the code. When a `D*` item changes architecture,
update this file and cross-link `DEVELOPER_DEBT.md`.*
