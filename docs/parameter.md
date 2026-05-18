# Parameters & Learning Contract

> **The single home for:** every parameter the collector provides, which
> ones the ML uses (and the plain-language reason **why / why not**),
> what each model m1–m8 learns from, what is expected once learned, how
> long it takes, and the **per-model minimum pass criteria (KKM) +
> success indicator**.
>
> Concept → `EEE_v1.3.md`; as-built → `ARCHITECTURE.md`; status/why →
> `DEVELOPER_DEBT.md`/`DEVELOPER_DEBT_PLAN.md`; ops →
> `WEEKLY_MAINTENANCE.md`.
>
> **No performance numbers here, by policy.** Counts/criteria are
> structural facts/targets, not results. Nothing is performance-
> validated until **D6**.

---

## 1. Collector parameters → ML usage (every column, with the reason)

The collector stores 8 data tables. Below is **every column**, whether
the ML uses it, and the human reason. "Used as" = the cleaned/derived
form the model actually sees.

### `ticks` (order book, every ~3 min)

| Column | Used by ML? | Used as / why (or why NOT) |
|---|---|---|
| `best_bid`, `best_ask` | ⚠️ indirect | Raw top-of-book is **not** fed directly (noisy, and feeding the contract's own price into an outcome model is *circular* — you'd predict the answer from the price you're trying to beat). Cleaned into `mid_price`, `spread`, `spread_pct`. |
| `bid_depth`, `ask_depth` | ⚠️ indirect | Not raw; cleaned into `depth_imbalance`, `book_imbalance`, `bid_ask_ratio`, `volume_proxy` (the *shape* of liquidity carries signal, the raw number does not). |
| `bids_json`, `asks_json` (full L2) | ❌ no | The whole depth ladder per tick × 51 cities × a year = too large for the feature matrix (RAM/cost). It IS valuable (true slippage/microprice) → a memory-bounded scalar extractor exists (**D11**) but is **not yet wired into training** (**D18**). Deferred, not rejected. |
| `side` | ❌ no | Aligner keeps only `YES` (NO series dropped → **D12.4/D18**); not a feature. |
| `token_id`, `bin` | ➖ key | `token_id` = identifier (no signal). `bin` **is** used (the temperature bucket is central). |
| `timestamp` | ➖ key→derived | Not a feature itself; turned into temporal features (`hour_sin/cos`, `hours_to_resolve`, …) and used to align/split. |

### `observations` (weather, ~every 5–15 min)

| Column | Used by ML? | Used as / why (or why NOT) |
|---|---|---|
| `temp_c` | ✅ yes | `obs_temp` — **the single strongest signal** for the day's peak-temperature bin. |
| `apparent_temp_c` | ✅ yes | `obs_apparent_temp_c` + `dew_point_delta` — feels-like vs actual is a humidity/heat proxy. |
| `humidity` | ✅ yes | `obs_humidity` — moisture caps/raises the achievable peak. |
| `wind_kph` | ✅ yes | `obs_wind_kph` + in `heat_budget_proxy` — wind disperses heat build-up. |
| `cloudcover_pct` | ✅ yes | `obs_cloudcover` + `heat_budget_proxy` — clouds block solar heating. |
| `shortwave_radiation` | ✅ yes | `obs_radiation` + `heat_budget_proxy` — direct driver of how high temp climbs. |
| `precipitation_mm` | ✅ yes | `obs_precipitation` — rain suppresses the peak. |
| `pressure_msl` | ✅ yes | `obs_pressure` + `pressure_trend_6h` — synoptic context / regime. |
| `source` | ❌ no | Dropped (`obs_source`). NOAA vs Open-Meteo have **different lag regimes** that could help → tracked **D18**; today the lag is partly captured by `obs_lag_minutes`. |
| `obs_valid_time` | ❌ no | Not featurised — only *collection-time* lag (`obs_lag_minutes`) is used. The true valid-time could sharpen recency → **D18**. |
| `timestamp` | ➖ key→derived | Drives `obs_lag_minutes`, `obs_recency`, rolling weather windows. |

### `forecast_snapshots` / `forecast_hourly` (ECMWF+GFS+ICON)

| Column | Used by ML? | Used as / why (or why NOT) |
|---|---|---|
| `ecmwf_peak`, `gfs_peak`, `icon_peak` | ✅ yes | `fc_ecmwf/gfs/icon_peak`, `fc_consensus`, `fc_disagreement`, `fc_reliability`, model-vs-model deltas. The market often prices off **one stale run** — consensus/disagreement is our analytical edge. |
| `forecast_hourly.ecmwf/gfs/icon_temp` | ✅ yes | `fc_hourly_ecmwf/gfs/icon` matched to the tick hour — intraday forecast shape. |
| `peak_hour`, `low_peak_hour` | ✅ yes | `fc_peak_hour`, `fc_low_peak_hour` — *when* the peak is expected (timing the entry). |
| `age_hours`, `run_hour`, `hourly_count` | ✅ yes | `fc_age_hours/sqrt/squared`, `fc_lag_hours`, `fc_run_hour`, `fc_hourly_count` — **how stale** the forecast is; the model learns to discount old forecasts (the information-edge core). |
| `forecast_content_hash` | ❌ no | Dedup hash only — no predictive content. |
| `fetched_at`, `target_date`, `id` | ➖ key | Join/age keys; `fc_snapshot_id` not a feature. |

### `bin_tokens` / `market_info` / `resolutions` / `midday_resolutions`

| Column | Used by ML? | Used as / why (or why NOT) |
|---|---|---|
| `market_info.total_bins` | ✅ yes | `total_bins` + `bin_normalized` — market-structure context. |
| `bin_tokens.condition_id` | ➖ key | Market identity for joins/group-split — not a feature. |
| `market_info.market_type`, `target_date` | ➖ key | Join keys + split keys; `market_type` could be a categorical signal (currently unused — minor). |
| `resolutions.winning_bin`, `actual_temp_c` | ❌ LEAK | **The answer.** Post-resolution truth = `LEAK_COLS`; used only as **targets** (m1/m6/m7 labels), never features (a tripwire raises if one slips in — **D4**). |
| `resolutions.best_forecast_error`, `total_ticks/observations`, `edge_events_detected` | ❌ no | Post-resolution accounting — leakage if used. |
| `midday_resolutions.bin/outcome/resolved_at` | ❌ no (yet) | Early-elimination/impossible-timing signal — used by the clean dataset (**D15**) but **not joined into training features** → **D18**. |

> **Honest summary:** weather + forecast are used near-fully; the
> genuinely *unused* assets are the L2 book, the NO side, and
> midday-timing (all tracked: D11/D12.4/D15/**D18**, deliberately
> deferred to D6 because adding feature breadth on thin data overfits).

## 2. Derived feature catalog (what the model actually sees)

`FeatureFactory` turns the cleaned columns into ~**73** features. There
is **no per-model hand-picked feature list** — every model in a *role*
sees the *same* auto-selected numeric set; models differ only by
**target**, **objective**, and the **price firewall** (below).

| Group | Example features | Why it helps |
|---|---|---|
| price-microstructure | `mid_price, spread, spread_pct, depth_imbalance, book_imbalance, bid_ask_ratio, market_implied_vol, volume_proxy, price_mean_1h, price_volatility_1h, price_acceleration` | how the book is leaning / liquidity = behavioural edge (return models only) |
| weather (obs) | `obs_temp, obs_humidity, obs_wind_kph, obs_apparent_temp_c, obs_cloudcover, obs_radiation, obs_precipitation, obs_pressure, dew_point_delta, heat_budget_proxy, pressure_trend_6h, obs_recency, obs_lag_minutes, obs_acceleration` | physical drivers of the day's peak |
| forecast | `fc_ecmwf/gfs/icon_peak, fc_consensus, fc_disagreement, fc_reliability, fc_peak_hour, fc_low_peak_hour, fc_age_hours/sqrt/squared, fc_lag_hours, fc_run_hour, fc_hourly_*, delta_ecmwf_gfs/icon, delta_gfs_icon` | model consensus vs stale market pricing = analytical/info edge |
| cross-context | `delta_obs_fc, delta_fc_bin, delta_obs_bin, price_vs_fc, price_vs_obs, obs_vel_x_price_vel, fc_disagreement_x_spread, climatology_zscore` | **the core mispricing signal** — gap between market price and what obs/forecast imply |
| bin-specific | `bin, bin_normalized, bin_above_fc, bin_above_obs, bin_dist_consensus, bin_dist_obs, total_bins` | where this bin sits vs the expected peak |
| temporal | `hour_sin/cos, day_of_year_sin/cos, day_of_week, is_morning/afternoon/evening/night, is_weekend, hours_to_resolve, days_to_resolve` | peak timing + time-decay before resolution |

*Note:* `price_velocity_1h`, `obs_velocity_1h/3h` were absent on the
2-day sample (data-sparse) — expected to populate with D6 data; verify
then.

## 3. Per-model parameter set (m1–m8)

Two **roles** decide the feature set (the **price firewall**, D4):
- **Outcome / `model_prob`** models predict the resolved outcome →
  must NOT see the contract's own price (circular) → **58 features**
  (the 73 minus the 15 contract-price/microstructure cols:
  `mid_price, spread, spread_pct, depth_imbalance, book_imbalance,
  bid_ask_ratio, market_implied_vol, volume_proxy, price_acceleration,
  price_mean_1h, price_volatility_1h, price_vs_fc, price_vs_obs,
  obs_vel_x_price_vel, fc_disagreement_x_spread`).
- **Return / microstructure** models legitimately use price → all
  **73 features**.

| Model | Target (label) | Type | Role → feature set | Why this set | Role in decision |
|---|---|---|---|---|---|
| **m1**_temp_regression | `label_actual_temp_c` | regression | outcome → **58** (price-free) | predicts temperature → `model_prob` via Φ; must be price-free or the edge is circular | **spine**: produces `model_prob` |
| **m2**_winning_bin | — | — | **RETIRED (D9)** | near-chance group-disjoint; subsumed by m1 distribution + m3 | none |
| **m3**_return_2h | `label_realized_return_2h` | regression | return → **73** (incl. price) | predicting the *return* legitimately needs the price/microstructure | predicted-return gate (≥15 d data) |
| **m4**_prob_positive | `label_prob_positive` | binary | return → **73** | calibrates "will this be profitable?" — price is a fair input here | confidence gate |
| **m5**_regime | `label_regime` | multiclass | return → **73** | regime is a market-state label — needs microstructure | regime gate (fast/slow reprice) |
| **m6**_is_winning | `label_is_winning` | binary | outcome → **58** (price-free) | predicts the resolved winner → circular if it sees price | EXTENDED-hold selector only |
| **m7**_is_impossible | `label_is_impossible` | binary | outcome → **58** (price-free) | predicts impossibility → circular if it sees price | hard FORCE_EXIT block |
| **m8**_return_2h_sign | `label_return_2h_sign` | multiclass | return → **73** | sign of return — microstructure relevant | sign-conflict veto vs m3 |

`winning_bin` / `actual_temp_c` (LEAK_COLS) are the **targets'** raw
truth and are banned from *every* model's features by an enforced
tripwire (D4).

## 4. Per-model KKM (minimum pass criteria) + success indicator

Evaluation metrics are fixed by model type (`Trainer._evaluate`):
regression → `test_rmse`/`test_mae`; binary → `test_auc`/`test_accuracy`
(+ `test_model_vs_market_corr`, D5); multiclass → `test_accuracy`/
`test_logloss`. **All thresholds are intentionally numeric-free /
deferred to D6 + D14 #5** — the *criteria* below are the contract; the
*numbers* are set only on real data, never quoted before D6.

| Model | Metric(s) | Naive baseline it MUST beat | KKM (pass criteria — qualitative) | Success indicator |
|---|---|---|---|---|
| **m1** | RMSE, MAE | "predict `fc_consensus`" / climatology | on ≥80 market-day **group-disjoint** WF: test-RMSE **stable across folds**, train↔test gap not exploding, **beats the forecast-consensus baseline**; 0 leak/price cols | test-RMSE < consensus-baseline RMSE, consistently, OOS |
| **m3** | RMSE, MAE | "predict 0 return" (no-edge) | same WF/leak rules; **beats the zero-return baseline** out-of-sample (predicts realised-return-after-spread, not mid) | test-RMSE < zero-baseline; sign agrees with m8 |
| **m4** | AUC, accuracy, **D5 corr** | majority class (AUC 0.5) | AUC meaningfully > 0.5 OOS **AND** `corr(pred, market_price)` **below the D5 guard** (not just tracking price) | AUC>0.5 stable + D5 corr OK + calibrated (reliability) |
| **m5** | accuracy, logloss | majority-regime class | accuracy > majority-class, logloss < uniform, stable across folds | beats majority-class OOS; confusion not collapsed |
| **m6** | AUC, accuracy, **D5 corr** | majority class | AUC>0.5 OOS **price-free** AND D5 corr below guard (price-free model must not re-learn the price) | AUC>0.5 + D5 corr OK; only gates EXTENDED hold |
| **m7** | AUC, accuracy, **D5 corr** | majority class | high-precision on the "impossible" class OOS, D5 corr OK (used as a hard block — false blocks are costly) | precision on impossible class high; D5 corr OK |
| **m8** | accuracy, logloss | majority sign / always-0 | accuracy > majority-sign baseline OOS; **sign consistent with m3** | beats majority-sign; low m3↔m8 conflict rate |

**Cross-cutting KKM (applies to ALL m1–m8 before any is "trusted"):**
≥ ~80 **market-coverage** days (D6) · group-disjoint WF active, market
`OVERLAP=0` (audit §7) · 0 `LEAK_COLS` anywhere, 0 `PRICE_FEATURE_COLS`
in m1/m6/m7 (D4) · D5 corr guard recorded · `min_net_return`/Kelly
calibrated on real edge+slippage (D14 #5, D11) · backtest =
realized-return-after-spread, group-disjoint OOS, cost stack identical
live≡backtest (D3) · D10 smoke green · feeding cities not
`STALE_COLLECTOR` (D17/D19) / not `CORRUPT` (D7).

## 5. How long to learn

**D6 gate = ≥ ~80 days counted in MARKET-COVERAGE windows, not calendar
days.** Markets are diurnal (discovered ≈ H-1 16–23 UTC, resolve ≈ H
02–04 UTC) and weather is collected only while a market exists
(collector C1) — so wall-clock to reach 80 *market* days is materially
longer than 80 calendar days and stretches with no-market periods.
Data began ≈ 2026-05-15. Checkpoints: **~30-day sniff** ≈ mid-Jun 2026
(D13.2); **D6** = ~80 market-days (a calendar date *after* a naïve
2026-08-03). **Until D6 every metric is PLUMBING ONLY.** Dates/status →
`DEVELOPER_DEBT_PLAN.md` Phase 4.

## 6. "Done" overall

A model family is *trusted* only when its §4 KKM + the cross-cutting
KKM all hold. **Honesty rule:** nothing is "done"/performance-validated
until then; any number produced before D6 is plumbing, never a result,
and is not quoted anywhere (incl. README).

---

*Single source for this topic. Linked from `EEE_v1.3.md`,
`ARCHITECTURE.md`, `README.md`. Update when the feature contract or the
KKM change (routine status lives in the debt plan, not here).*
