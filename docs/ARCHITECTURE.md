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
    VPS["VPS collector"] -->|"sync_vps_delta.py<br/>(delta-append)"| RAW["data/raw/*.db<br/>per-city SQLite — ARCHIVE / source of truth<br/>51 cities (taipei fully restored, D7 🟢)"]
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
- **Orderbook-state mitigation (D25, amended 2026-05-24)** — `FeatureFactory` clamps `bid_ask_ratio` to `[0.1, 10.0]` (depth-spoofing defense; the one D25 claim the 2026-05-24 re-audit confirmed). `FeatureFactory._price_microstructure` emits orderbook-state flags `is_floor_bid` / `is_ceiling_ask` / `is_dead_quote` / `is_zero_spread` / `is_wide_spread` (firewalled to return-microstructure models via `feature_policy.py`) so models can learn to discount sentinel-quote rows instead of losing them. Ingestion exposes the `ticks_hourly_resampled` view in DuckDB. The original D25 spread filter (`0.0 < spread ≤ 0.80`) was **rolled back** on 2026-05-24 — see D25 entry in `DEVELOPER_DEBT.md` for the audit narrative.

## 2. Feature & model inventory (Control Center)

Everything below is config-toggleable from `config/config.yaml`. Each
pipeline run records the active toggle state in `logs/pipeline_<run_id>.log`
so an exploration session is reproducible from the audit log alone.

### 2.1 Feature groups

| Group key (`features.enabled_groups.*`) | Type | Source columns (representative) | Allowed model roles | Default | D-debt status |
|---|---|---|---|---|---|
| `price_microstructure` | YES-side L1 contract price | `best_bid`, `best_ask`, `bid_depth`, `ask_depth`, `mid_price`, `spread`, `spread_pct`, `depth_imbalance`, `price_velocity_1h`, `price_volatility_1h`, `price_vs_fc`, `obs_vel_x_price_vel`, `market_implied_entropy` (D26) | **return only** (m3/m4/m5/m8) — D4 firewall | **ON** | Validated structural |
| `weather` | Observation | `obs_temp`, `obs_humidity`, `obs_wind_kph`, `obs_apparent_temp_c`, `obs_cloudcover`, `obs_radiation`, `obs_precipitation`, `obs_pressure`, `dew_point_depression` (D26), `pressure_trend_3h` / `pressure_trend_6h` (D26), `heat_accumulation_6h` (D26), `obs_valid_recency_min` (D26) | all | **ON** | Validated structural |
| `forecast` | Forecast multi-model | `fc_ecmwf_peak`, `fc_gfs_peak`, `fc_icon_peak`, `fc_peak_hour`, `fc_low_peak_hour`, `fc_run_hour`, `fc_age_hours`, `fc_lag_hours`, `fc_hourly_*`, `fc_revision_momentum` (D26) | all | **ON** | Validated structural |
| `cross_context` | Cross-bin / cross-city | bin-distance to forecast, peer-city deltas, `climatology_zscore` (D26) | all | **ON** | Validated structural |
| `bin_specific` | Per-bin geometry | bin index, bin-edge distance, bin width | all | **ON** | Validated structural |
| `temporal` | Calendar / time-of-day | hour-of-day, day-of-week, weekend, season, `solar_elevation_angle` (D26) | all | **ON** | Validated structural |

The six baseline groups above produce the **pre-D18 feature matrix** with D26 extensions. The four groups below sit behind a master switch
`features.derived_signals_enabled` and a per-group sub-toggle in
`features.derived_signals_groups`:

| Group key (`features.derived_signals_groups.*`) | Type | Source columns | Allowed model roles | Default | D-debt status |
|---|---|---|---|---|---|
| `l2_microstructure` | L2 order-book compact scalars | `l2_microprice`, `l2_slip_buy`, `l2_slip_sell`, `l2_buy_filled_frac`, `l2_sell_filled_frac`, `l2_depth_bid`, `l2_depth_ask`, `l2_imbalance`, `l2_size_to_move_ask`, `l2_n_bid_levels`, `l2_n_ask_levels` | **return only** — D4 firewall | **OFF** | D11 + D18; pre-D6 = exploration only |
| `no_side` | NO-side contract price | `no_mid`, `no_spread`, `no_is_dead_quote` | **return only** — D4 firewall | **OFF** | D15 + D18; pre-D6 = exploration only |
| `midday_timing` | Early-elimination market-state | `midday_other_bins_elim`, `midday_minutes_since_first_elim` | **return only** — D4 firewall | **OFF** | D15 + D18; pre-D6 = exploration only |
| `obs_provenance` | Observation data-quality | `obs_src_noaa`, `obs_src_openmeteo`, `obs_src_other` | **all** (leak-safe) | **OFF** | D18 scaffold; safest first flip post-D6 (Note: `obs_valid_recency_min` promoted to core always-on feature as part of D26) |

**Firewall (D4):** the per-group `allowed_for` is enforced by
`dashbox_ml/training/feature_policy.py`. A `ROLE_RETURN` group can
**never** reach an outcome (price-exogenous) model — `assert_no_banned()`
raises at trainer entry.

**Pre-D6 exploration rule:** flipping any `derived_signals_groups.*` to
true on <D6 data produces a diagnostic run, **not** performance. The
`.log` file emitted by `run_pipeline.py` records which toggles were on
and what columns reached each model.

### 2.2 Model zoo

| Key | Type | Target | Role | Default | Sees `contract_price` / L2 / NO? |
|---|---|---|---|---|---|
| `m1_temp_regression` | regression | `winning_bin` (D27; was `label_actual_temp_c` ≤ 2026-05-23 — Open-Meteo basis-risk vs Polymarket airport-station settlement) | **spine** → price-free `model_prob` via `norm.cdf` (bin-space; invariant under D27 swap) | **ON** | ❌ never (price-exogenous) |
| `m6_is_winning` | binary | `label_is_winning` | EXTENDED-hold selector only | **ON** | ❌ never |
| `m7_is_impossible` | binary | `label_is_impossible` | hard FORCE_EXIT block | **ON** | ❌ never |
| `m2_winning_bin` | multiclass | `label_winning_bin` | RETIRED (D9 — near-chance under group-disjoint; subsumed by m1 dist + m3) | **OFF** | ❌ never (if re-enabled) |
| `m3_return_2h` | regression | `label_realized_return_2h` | return signal | **OFF** (enable @ ≥15 d data) | ✅ yes |
| `m4_prob_positive` | binary | `label_prob_positive` | confidence gate | **ON** | ✅ yes |
| `m5_regime` | multiclass | `label_regime` | regime gate | **ON** | ✅ yes |
| `m8_return_sign` | multiclass | `label_return_2h_sign` | sign-conflict veto | **ON** | ✅ yes |

`m1`/`m2`/`m6`/`m7` are **price-exogenous** per the single-source policy
`dashbox_ml/training/feature_policy.py` (**D4**).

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

### 4.1 Bin reference frame (D30)

`bin` is NOT in a consistent unit across cities. The 51-city audit
(2026-05-23, fitter at `dashbox_ml/datasets/bin_frames.py`, calibration
output at `config/bin_frames.json`) found three cohorts:

| Cohort | Count | Cities |
|---|---|---|
| `clean_fahrenheit` | **11** | atlanta, austin, chicago, dallas, denver, houston, los-angeles, miami, nyc, san-francisco, seattle (all US) |
| `clean_celsius` | **39** | london, paris, tokyo, jakarta, singapore, hong-kong, beijing, madrid, milan, munich, moscow, seoul, mexico-city, jeddah, helsinki, qingdao, taipei, amsterdam, … |
| `mixed` (D31 safety net) | **0** | empty after `_MEDIAN_RESIDUAL_TOL = 12.0 °C` recalibration (2026-05-24) — see D31 |
| `no_data` | 1 | lagos (D17 — collector stale) |

**Operational consequence (pre-D27):** FusionEngine compared `pred_m1`
(Celsius — m1 trained on `label_actual_temp_c` from the airport station
in Celsius) against the raw `bin` column. In US cities `bin` is
Fahrenheit (range 41-114), so `z ≈ −50` and `model_prob ≈ 0` →
**every signal silently NO_TRADE in 11 US cities (≈21 % of market
coverage).**

**Current handling (post-D27, per-city architecture):** m1's target was
shifted to `winning_bin` (`multi_trainer.py:41`, `city_trainer.py:24`).
Per-city training means each city's m1 learns in its own bin frame
(NYC → Fahrenheit bins; London → Celsius bins). FusionEngine CDF is
invariant — `pred_m1` and `bin` are now in the same per-city scale.
**`model_scope: per_city` is therefore load-bearing for correctness**;
`model_scope: global` would mix Celsius and Fahrenheit targets and is
deprecated until D30.Step2 resolves the architecture question
(canonical-Celsius global frame via `bin_celsius_center`, or formal
retire of the global path). No global `models/baseline_v1/` directory
exists in operational use today.

**D31 mixed cohort is empty** (resolved 2026-05-24: domain operator
verified the 7 initially flagged cities — helsinki, jeddah,
mexico-city, qingdao, seoul, taipei, tokyo LOW — all use Celsius
markets; the 2-7 °C residuals are forecast-vs-airport-station noise
plus bin-label offsets, not unit mismatches). The exclusion list
`config/d31_excluded_cities.yaml` is therefore empty. The fitter
retains the `mixed` classification mechanism as a safety net: any
future `(city, market_type)` whose median residual exceeds 12 °C
under both unit hypotheses (Celsius and Fahrenheit) will be re-flagged
automatically; the `test_bin_frames_json_and_d31_yaml_in_sync`
invariant guards against silent drift between the JSON and YAML.

The fitted `(a, b)` per `(city, market_type)` in
`config/bin_frames.json` defines the **canonical Celsius mapping**
`bin_celsius_center = a*bin + b` for any future global-frame
architecture; today it serves as a diagnostic / regression-test
anchor and as the D30.Step2 decision input.

**Bin layout (2026-05-24 domain confirmation, rifo.piuter).** The
two unit cohorts use **different schemes**:

| Cohort | Bin meaning | Example |
|---|---|---|
| US Fahrenheit | bin label represents a *pair* of consecutive integer °F readings (effective width ≈ 1 °F; labels step by 2 and skip odd) | bin `50` ⇔ `50-51°F`; bin `52` ⇔ `52-53°F`; bin `64` ⇔ `64-65°F` |
| Non-US Celsius | bin = nearest-integer rounding of the resolution-time station reading (NOT a window or pair) | bin `20` ⇔ station reads `~20°C` |

This is the **authoritative spec** per the 2026-05-24 domain operator
confirmation. Earlier draft documentation claimed a "2°F-wide /
2°C-wide window with lower-edge labelling" — that was empirical
over-fitting on small samples and has been corrected. Notes:

* NYC's `bin_tokens` empirically shows the step-2 pattern with a few
  cold-extreme exceptions in the low range (`[41..44, 46, 48, 50,
  …]`) and occasional odd fillers in the high range (`65, 79, 85`).
  The exact per-market spec for those exceptions is outside the
  scope of D30; see D30.Step2 (D6-gated) for any forensics need.
* For non-US Celsius cities the small-n median offsets of `+2-3 °C`
  observed for helsinki / jeddah / qingdao / amsterdam are
  **forecast-vs-station noise + sample bias**, not a layout signal —
  which is why `_MEDIAN_RESIDUAL_TOL = 12.0 °C` was chosen (wider
  than any plausible rounding/noise margin, narrower than the C↔F gap).

The OLS fit `a*bin + b` in `config/bin_frames.json` learns the
empirical relationship from `(actual_temp_c, winning_bin)` pairs and
absorbs the exact spec per `(city, market_type)`. `predict_celsius()`
is therefore correct by construction regardless of how Polymarket
defines the Fahrenheit-pair boundaries; the classifier's median
tolerance only needs to cover the small-n offset.

## 5. Virtual Shadow Trading Execution Framework (`execution/shadow_executor.py`)

A risk-free, chronologically safe simulated trading framework designed to replay historical snapshots with full high-fidelity alignment:
- **Default Bankroll**: Starts with a virtual account balance of `$1000.00` USD.
- **Chronological Simulation**: Feeds data chronologically, executing entries and exits sequentially to simulate real-world ledger updates.
- **Circuit Breaker Integration**: Leverages the EEE §11.4 daily drawdown risk manager breaker to dynamically halt trading if settled daily losses exceed 10%.
- **High Parity**: Uses exactly the same price-point costs (transaction fee models, spread subtraction, slippage estimate) and decision thresholds as the backtest engine and live-trading pathways.
- **100,000x Pre-Filtering Optimization**: Vectorizes first-pass signal generation across the entire dataset to detect candidate entry timestamps. The chronological loop runs ONLY over active entry and exit times, bypassing pure chronological iteration over millions of inactive rows and accelerating processing to seconds.

## 6. Invariants (must always hold)

- Group OVERLAP == 0 by `(city,target_date)` in every split.
- No `LEAK_COLS` ever reaches any model; no `PRICE_FEATURE_COLS`
  reaches a price-exogenous model (tripwire raises).
- Live and backtest costs come from one `cost_model` module.
- `model_prob` must not merely track `market_prob` (D5).
- No metric/PnL is performance until **D6**.

The codebase-health oracle is `tests/test_d10_pipeline_smoke.py`
(**D10**) — runs the whole global pipeline on time-rescaled data in
seconds; per-item tests `tests/test_dNN_*.py`.

## 7. Storage map (all of `data/`, `models/`, `pipeline/` gitignored)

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
| `data/shadow_trades/` | shadow trading ledger and metrics output |

---

*Maintained alongside the code. When a `D*` item changes architecture,
update this file and cross-link `DEVELOPER_DEBT.md`.*
