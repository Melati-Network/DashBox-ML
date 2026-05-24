# Parameters & Learning Contract

> [!NOTE]
> **Authoritative Home for**: Every parameter provided by the collector, which ones the ML uses (with plain-language rationale), what each model (m1–m8) learns from, expected behaviors, learning timelines, and **per-model Minimum Passing Criteria (MPC) + success indicators**.
>
> **Cross-References**: Concept/thesis → [`EEE_v1.3.md`](EEE_v1.3.md); As-built architecture → [`ARCHITECTURE.md`](ARCHITECTURE.md); Tech debt backlog & schedules → [`DEVELOPER_DEBT.md`](DEVELOPER_DEBT.md) & [`DEVELOPER_DEBT_PLAN.md`](DEVELOPER_DEBT_PLAN.md); Operations runbook → [`WEEKLY_MAINTENANCE.md`](WEEKLY_MAINTENANCE.md).
>
> **Plumbing Only**: No performance figures appear in this document. Metric thresholds and counts represent structural specifications and targets, not results. No metrics are validated until the **D6** calendar gate is reached.

---

## 1. Collector Parameters & ML Usage

The collector stores data across 8 distinct database tables. Below is every column, its active ML status, and the technical rationale for its inclusion or exclusion.

### `ticks` (Polymarket order book, scraped every ~3 minutes)

| Column | Used by ML? | Used as / Technical Rationale |
|---|---|---|
| `best_bid`, `best_ask` | ⚠️ Indirect | Top-of-book levels are **not** fed directly to outcome models to avoid target circularity (predicting a price from the price itself). Cleaned into `mid_price`, `spread`, `spread_pct`, and the orderbook-state flags `is_floor_bid` / `is_ceiling_ask` / `is_dead_quote` / `is_zero_spread` / `is_wide_spread` (added 2026-05-24 with the **D25 amendment**; the original D25 spread filter `0.0 < spread ≤ 0.80` was rolled back after a re-audit found it dropped 99.7% of YES ticks by misdiagnosing structural Polymarket illiquidity as manipulation — see D25 entry in `DEVELOPER_DEBT.md`). All bid/ask-derived columns are firewalled to return-microstructure models via `feature_policy.py`. |
| `bid_depth`, `ask_depth` | ⚠️ Indirect | Transformed into liquidity shape metrics: `depth_imbalance`, `book_imbalance`, `bid_ask_ratio`, and `volume_proxy`. Raw scalars are discarded. `bid_ask_ratio` is capped to `[0.1, 10.0]` under **D25** (depth-spoofing defense; this is the one D25 mitigation the 2026-05-24 re-audit confirmed and retained). |
| `bids_json`, `asks_json` | ⏳ D18-gated | Raw depth ladders are too heavy for direct training. Extracted into compact L2 scalars under **D11** (`l2_*`). Gated **OFF** until D6 to prevent overfitting on limited samples, but fully scaffolded and tested. |
| `side` | ⏳ D18-gated | The aligner extracts the `YES` side by default. **D12.4** specifies a `no_side` contract group (`no_mid`, `no_spread`, `no_is_dead_quote`). Fully scaffolded, gated **OFF** until D6. |
| `token_id`, `bin` | ➖ Key | `token_id` is an identifier (no signal). `bin` is a core structural feature (temperature bin geometry). |
| `timestamp` | ➖ Key / Derived | Used to compute temporal features (`hour_sin/cos`, `hours_to_resolve`) and drive train/test time splits. |

### `observations` (Real-time weather observations, every ~5–15 minutes)

| Column | Used by ML? | Used as / Technical Rationale |
|---|---|---|
| `temp_c` | ✅ Yes | `obs_temp` — The single strongest physical signal for the peak temperature. |
| `apparent_temp_c` | ✅ Yes | `obs_apparent_temp_c` + `dew_point_delta` — Humidity/heat dispersion proxy. |
| `humidity` | ✅ Yes | `obs_humidity` — Moisture level which caps or accelerates diurnal heating. |
| `wind_kph` | ✅ Yes | `obs_wind_kph` — High winds disperse ground heat accumulation. |
| `cloudcover_pct` | ✅ Yes | `obs_cloudcover` — Clouds block incoming shortwave solar radiation. |
| `shortwave_radiation` | ✅ Yes | `obs_radiation` — The primary driver of temperature increases. |
| `precipitation_mm` | ✅ Yes | `obs_precipitation` — Rainfall suppresses temperature peaks. |
| `pressure_msl` | ✅ Yes | `obs_pressure` + `pressure_trend_6h` — Synoptic atmospheric regime context. |
| `source` | ⏳ D18-gated | NOAA vs. Open-Meteo have different lag signatures. One-hot categories (`obs_src_*`) are fully scaffolded, leak-safe for all models, gated **OFF** until D6. |
| `obs_valid_time` | ✅ Yes | Maps true valid-time recency (`obs_valid_recency_min`), leak-safe, promoted to core always-on feature as part of D26. |
| `timestamp` | ➖ Key / Derived | Drives observations lag calculations, recency, and rolling weather statistics. |

### `forecast_snapshots` & `forecast_hourly` (ECMWF, GFS, ICON)

| Column | Used by ML? | Used as / Technical Rationale |
|---|---|---|
| `ecmwf_peak`, `gfs_peak`, `icon_peak` | ✅ Yes | `fc_ecmwf/gfs/icon_peak`, `fc_consensus`, `fc_disagreement`, and staleness deltas. Markets price off single stale runs; model-to-model disagreement represents an information edge. |
| `forecast_hourly.ecmwf/gfs/icon_temp` | ✅ Yes | `fc_hourly_*` aligned to tick hour — Intraday forecast trajectory. |
| `peak_hour`, `low_peak_hour` | ✅ Yes | `fc_peak_hour` — Coordinates when the diurnal peak occurs (timing entry window). |
| `age_hours`, `run_hour` | ✅ Yes | `fc_age_hours/sqrt/squared`, `fc_lag_hours` — Staleness metrics. The model learns to discount decaying forecast runs. |
| `forecast_content_hash` | ❌ No | De-duplication key; holds no predictive signal. |
| `target_date`, `id` | ➖ Key | Join keys; snapshot ID is not featurized. |

### `bin_tokens` / `market_info` / `resolutions` / `midday_resolutions`

| Column | Used by ML? | Used as / Technical Rationale |
|---|---|---|
| `market_info.total_bins` | ✅ Yes | `total_bins` + `bin_normalized` — Market resolution geometry. |
| `bin_tokens.condition_id` | ➖ Key | Join key for market identity and group-disjoint splits — No feature signal. |
| `resolutions.winning_bin`, `actual_temp_c` | ❌ Target | **The Ground Truth.** Strictly forbidden as features (`LEAK_COLS`). Used only as targets/labels; audited by enforced tripwires (**D4**). |
| `resolutions.best_forecast_error` | ❌ No | Settled metadata — Represents target leakage if used as a feature. |
| `midday_resolutions.outcome` | ⏳ D18-gated | Under **D15** and **D18**, scaffolded to count other bins eliminated in the same market (`midday_other_bins_elim`) — Leak-safe, return models only, gated **OFF** until D6. |

---

## 2. Derived Feature Catalog

The `FeatureFactory` transforms cleaned database columns into **~73** features. There is no hand-picked feature set per model; models within the same *role* share the same numeric feature matrix, separated strictly by target, objective, and the **price firewall** (below).

| Group | Representative Features | Value Proposition |
|---|---|---|
| Price Microstructure | `mid_price, spread, spread_pct, depth_imbalance, book_imbalance, bid_ask_ratio, price_mean_1h, price_volatility_1h, price_acceleration` | Order book behavior, imbalance, and liquidity depth (Return models only). |
| Real-Time Weather | `obs_temp, obs_humidity, obs_wind_kph, obs_apparent_temp_c, obs_cloudcover, obs_radiation, obs_precipitation, obs_pressure, dew_point_delta, pressure_trend_6h` | Diurnal heating variables and atmospheric limits. |
| Model Forecasts | `fc_ecmwf/gfs/icon_peak, fc_consensus, fc_disagreement, fc_reliability, fc_peak_hour, fc_age_hours/sqrt/squared, fc_lag_hours, delta_ecmwf_gfs` | Model consensus vs. slow-moving market pricing (staleness delta). |
| Cross-Context Gaps | `delta_obs_fc, delta_fc_bin, delta_obs_bin, price_vs_fc, price_vs_obs, obs_vel_x_price_vel, climatology_zscore` | **Core mispricing signals** — The gap between physical observations, forecasts, and current market prices. |
| Bin Geometry | `bin, bin_normalized, bin_above_fc, bin_dist_consensus, bin_dist_obs, total_bins` | Coordinates where the contract lies relative to forecast and actual peaks. |
| Temporal / Time Decay | `hour_sin/cos, day_of_year_sin/cos, is_morning/afternoon, hours_to_resolve, days_to_resolve` | Diurnal seasonality and time-decay curves prior to resolution. |

### D18 Gated Feature Groups (Pre-D6: Exploration Only)
Master switch: `features.derived_signals_enabled` (Default: **false**). When disabled, the feature parquet remains byte-identical to baseline parquets.
- `l2_microstructure` — True order book slippage and depth scalars (**Return models only**).
- `no_side` — NO-side mid, spread, and quote status (**Return models only**).
- `midday_timing` — Early-elimination state statistics (**Return models only**).
- `obs_provenance` — Observation lags and specific NOAA/Meteo flags (**All models**).

---

## 3. Model Zoo & The Price Firewall

Two functional **roles** govern model training to protect the pipeline from circular leaks (**D4**):
- **Outcome Models (`model_prob`)**: Predict the weather outcome. They must **never** see the contract's own price or book microstructure. Sees **58 features** (excludes the 15 microstructure columns).
- **Return Models (`gross_edge`)**: Predict expected financial returns. They legitimately require price inputs. Sees **73 features**.

| Model | Target Label | Objective Type | Firewall Role | Decision System Function |
|---|---|---|---|---|
| **m1** | `winning_bin` (D27; was `label_actual_temp_c` ≤ 2026-05-23) | Regression | Outcome (58 features) | **Core Spine**: Predicts the Polymarket-settling bin (= integer °C); output mapped via $\Phi$ to produce `model_prob`. Pre-D27 the target was Open-Meteo `label_actual_temp_c`, which carried a 0.4-1.6 °C station-basis bias vs the official airport thermometer used to resolve contracts; switching to `winning_bin` removes that sensor mismatch. Fusion CDF is invariant — both targets share the integer-bin space. |
| **m2** | — | — | **RETIRED (D9)** | Subsumed by m1 probability density and m3 return regression. |
| **m3** | `label_realized_return_2h` | Regression | Return (73 features) | Predicted-return gate (active at $\ge 15$ days of data). |
| **m4** | `label_prob_positive` | Binary | Return (73 features) | Calibrates win probability (confidence filter). |
| **m5** | `label_regime` | Multiclass | Return (73 features) | Detects market regimes (fast vs. slow repricing). |
| **m6** | `label_is_winning` | Binary | Outcome (58 features) | Triggers EXTENDED hold timing (price-free). |
| **m7** | `label_is_impossible` | Binary | Outcome (58 features) | Hard force-exit block for non-viable bins (price-free). |
| **m8** | `label_return_2h_sign` | Multiclass | Return (73 features) | Vetoes m3 returns on sign conflicts. |

---

## 4. Minimum Passing Criteria (MPC) & Success Indicators

Metrics are calculated dynamically by model type (`Trainer._evaluate`). **All thresholds are qualitative/conceptual before D6** (D14 #5). Actual numeric thresholds are locked post-D6 on validated walk-forward sets.

| Model | Target Metric | Baseline to Beat | Minimum Passing Criteria (MPC) | Success Indicator |
|---|---|---|---|---|
| **m1** | RMSE, MAE | `fc_consensus` / Climatology | Test-RMSE stable across folds in group-disjoint walk-forward sets; no overfitting; beats consensus baseline. | Out-of-sample $RMSE_{model} < RMSE_{consensus}$ |
| **m3** | RMSE, MAE | Zero Return ($EV=0$) | Outperforms the zero-return OOS baseline; models realized-return-after-spread (not mid). | $RMSE_{model} < RMSE_{zero}$; sign matches m8 |
| **m4** | AUC, Accuracy | Random Chance ($AUC=0.5$) | OOS $AUC > 0.5$; **D5 correlation** ($corr(pred, market\_price)$) remains below target leak guards. | Stable OOS $AUC > 0.5$ + Calibration + D5 OK |
| **m5** | Accuracy, Logloss | Majority Regime | Accuracy outperforms majority class; Logloss outperforms uniform baseline; stable across folds. | Outperforms majority class OOS |
| **m6** | AUC, Accuracy | Random Chance | Price-free OOS $AUC > 0.5$; D5 correlation stays below target leak guards. | Stable $AUC > 0.5$ + D5 OK; gates extended hold |
| **m7** | AUC, Accuracy | Random Chance | High precision on the "impossible" class OOS; D5 correlation stays below target leak guards. | High precision on impossible class; D5 OK |
| **m8** | Accuracy, Logloss | Majority Sign (Always 0) | Accuracy outperforms majority class OOS; signs correlate with m3 outputs. | Outperforms majority sign; low m3-m8 conflict |

### Cross-Cutting MPC (Mandatory Across All Models)
To trust *any* model output, the following constraints must be met:
- **D6 Gate**: $\ge \sim 80$ market-coverage days of history accumulated.
- **Data Isolation**: Group-disjoint splits enforced (`OVERLAP == 0`).
- **Leak Prevention**: Complete exclusion of `LEAK_COLS` and price firewall integrity (**D4**).
- **Correlation Guard**: Strict D5 correlation guards enforced.
- **Cost Alignment**: Kelly and expected value parameters calibrated on true slippage and transaction fees (**D11/D14**).
- **Realistic Backtests**: Backtests computed over realized-return-after-spread with identical live/backtest fee structures (**D3**).
- **Operational GATE**: Outage checks (**D17/D19**) and data health (**D7**) passing.

---

## 5. Timeline & Learning Limits

Diurnal temperature markets behave periodically. The accumulation of **market-coverage days** is slower than calendar days, as observations are recorded only while markets are active.
- Data collection commenced: **2026-05-15**.
- **Day-30 checkpoint**: ≈ Mid-June 2026.
- **D6 Gate**: ~80 market-coverage days (calendar date lands after the naive 2026-08-03 target).
- **Until D6 is achieved, all performance metrics represent plumbing verification only.**

---

## 6. Definition of "Done"

A model family is formally marked "done" and trusted for live execution only when all individual MPCs and the cross-cutting MPCs are satisfied. Any metric generated prior to D6 represents code-correctness testing, not trading results, and must never be used to guide investment decisions.
