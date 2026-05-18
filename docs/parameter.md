# Parameters & Learning Contract

> **The single home for: what the model learns, from which sources,
> what is expected once learned, how long learning takes, and the
> minimum "done" criteria.** Concept → `EEE_v1.3.md`; as-built →
> `ARCHITECTURE.md`; status/why → `DEVELOPER_DEBT.md` /
> `DEVELOPER_DEBT_PLAN.md`; ops → `WEEKLY_MAINTENANCE.md`.
>
> **No performance numbers appear here, by policy.** Nothing is
> performance-validated until **D6**. Feature *counts* and *criteria*
> below are structural facts / targets, not results.

---

## 1. Data sources (collector → pipeline)

The VPS collector writes per-city SQLite (synced to `data/raw/*.db`).
**Weather is collected only while a Polymarket market exists for the
city** (intentional & correct — no market ⇒ no ticks ⇒ no training
rows anyway; collector `DEVELOPER_DEBT.md` C1).

| Collector table | Provides |
|---|---|
| `ticks` | order book per (token, bin, side): `best_bid/ask`, `bid/ask_depth`, full L2 `bids_json/asks_json` (YES & NO) |
| `observations` | weather obs: `temp_c, humidity, wind_kph, apparent_temp_c, cloudcover_pct, shortwave_radiation, precipitation_mm, pressure_msl, source, obs_valid_time` |
| `forecast_snapshots` | per-fetch model peaks: `ecmwf/gfs/icon_peak, peak_hour, low_peak_hour, run_hour, age_hours, forecast_content_hash` |
| `forecast_hourly` | hourly `ecmwf/gfs/icon_temp` per snapshot |
| `bin_tokens` | `condition_id, bin, token_id_yes/no` (market identity) |
| `market_info` | `condition_id, market_type(HIGH/LOW), target_date, total_bins` |
| `resolutions` | ground truth: `winning_bin, actual_temp_c, resolved_at` |
| `midday_resolutions` | early elimination: `bin, outcome, resolved_at` |

Pipeline: `Aligner` (YES-centric snapshot grain) → `LabelGenerator` →
`FeatureFactory` → `Trainer` (policy = `feature_policy.py`, **D4**).

## 2. What the model learns

**Targets (labels — never features):**

| Model | Target | Type |
|---|---|---|
| m1_temp_regression | `label_actual_temp_c` | regression (→ price-free `model_prob`) |
| m3_return_2h | `label_realized_return_2h` | regression (≥15 d data) |
| m4_prob_positive | `label_prob_positive` | binary |
| m5_regime | `label_regime` | multiclass |
| m6_is_winning | `label_is_winning` | binary |
| m7_is_impossible | `label_is_impossible` | binary |
| m8_return_2h_sign | `label_return_2h_sign` | multiclass |

`m2_winning_bin` is **retired** (D9). `winning_bin` / `actual_temp_c`
are post-resolution truth (`LEAK_COLS`) — banned from every model.

**Feature parameters (FeatureFactory groups):** price-microstructure,
weather (obs), forecast, cross-context, bin-specific, temporal.

| Model role | Feature set | Note |
|---|---|---|
| return / microstructure (m3,m4,m5,m8) | ~**73** features | may use contract-price/microstructure |
| outcome / `model_prob` (m1,m6,m7) | ~**58** features | **price firewall (D4)** removes ~15 contract-price cols → no circular edge |

**Collected but NOT yet a model input (tracked, honest):** full L2
book (`bids_json/asks_json`) → **D11/D18**; NO-side series →
**D12.4/D18**; midday/impossible-timing → **D15/D18**; `obs_source` /
`obs_valid_time` → **D18**. All deliberately deferred to **D6** (adding
feature breadth on thin data overfits).

## 3. Source-of-learning per feature group

| Feature group | Collector source | Derived at |
|---|---|---|
| price-microstructure (`mid_price, spread, *_imbalance, price_*_1h`, …) | `ticks` (YES top-of-book) | FeatureFactory |
| weather (`obs_temp, obs_humidity, obs_wind, obs_radiation, dew_point, heat_budget`, …) | `observations` | Aligner→FeatureFactory |
| forecast (`fc_ecmwf/gfs/icon, fc_consensus, fc_disagreement, fc_age*`, …) | `forecast_snapshots`/`forecast_hourly` | Aligner→FeatureFactory |
| cross-context (`delta_obs_fc, price_vs_fc/obs, bin_dist_*`, …) | obs × forecast × price | FeatureFactory |
| bin-specific (`bin_normalized, bin_above_fc/obs`) | `bin` × forecast/obs | FeatureFactory |
| temporal (`hour_sin/cos, hours_to_resolve, day_of_year_*`) | timestamp / `target_date` | FeatureFactory |
| labels | `resolutions` / future-bid path / `midday_resolutions` | LabelGenerator |

## 4. What is expected once learned (design intent — NOT a perf claim)

The product is **detecting mispricing and trading the repricing before
resolution**, not forecasting weather (EEE concept). Mechanically
(EEE §9 / `ARCHITECTURE.md`):

1. m1 → price-free `model_prob = Φ((pred_tmax − bin)/σ)`;
   `gross_edge = model_prob − market_prob`.
2. Cost stack (**D14**, price-point fee `feeRate·p·(1−p)`, gas≈0,
   maker/taker) → `net_edge`.
3. **D13.5 gate in return space:** trade iff
   `net_edge / entry_price ≥ min_net_return`.
4. `prob_win`, `ev`, the **Five Guards** (§11.1), m8 sign-conflict
   veto, **fractional Kelly** sizing; m3/m4/m5 gate, m7 hard block,
   m6 EXTENDED only. D5 guards model↔price circularity.

Expected behaviour = the *decision* above being correct on
group-disjoint, leak-free data — expressed as criteria (§6), not
numbers.

## 5. How long to learn (timeline)

**D6 = the data-sufficiency gate: ≥ ~80 days — counted in
MARKET-COVERAGE windows, NOT calendar days.** Polymarket markets are
diurnal (market for day H discovered ≈ H-1 16:00–23:00 UTC, resolves
≈ H 02:00–04:00 UTC) and weather is collected only while a market
exists (collector C1). So:

- each calendar day yields only a partial market-window of trainable
  data; a no-market stretch yields **zero**;
- wall-clock to accumulate ~80 *market* days is **materially longer**
  than 80 calendar days, and stretches further with no-market periods;
- data began ≈ 2026-05-15. Checkpoints: **~30-day sniff** ≈ mid-Jun
  2026 (timing-emergence, D13.2); **D6** = ~80 market-days (a calendar
  date *after* a naïve 2026-08-03, recomputed from accrued windows).

**Until D6, every metric/PnL is PLUMBING ONLY** (audit standing rule).
Live status & dates → `DEVELOPER_DEBT_PLAN.md` Phase 4.

## 6. Minimum completion criteria ("tuntas")

A model/family is *trusted* only when **all** hold (criteria, not
results):

- ✅ ≥ ~80 market-coverage days collected (**D6**).
- ✅ Group-disjoint walk-forward active (≥2 folds); market
  `OVERLAP == 0` by `(city,target_date)` (audit §7).
- ✅ Leak/price firewall clean: 0 `LEAK_COLS` in any model; 0
  `PRICE_FEATURE_COLS` in outcome models (D4 tripwire).
- ✅ `corr(model_prob, market_prob)` below the D5 guard (no
  circularity), recorded on the live decision set.
- ✅ `prob_win` from a calibrated classifier (D12.3); `max_dd` risk
  model (D12.1) if Kelly risk-cap is used.
- ✅ `min_net_return` / Kelly thresholds calibrated on **real edge +
  real slippage** in the D13.5 return space (D14 #5, D11) — not the
  legacy placeholder.
- ✅ Backtest = realized-return-after-spread (`entry=ask`,
  `exit=bid`), group-disjoint OOS, identical cost stack live≡backtest
  (D3/D14).
- ✅ `tests/test_d10_pipeline_smoke.py` green at all times (codebase
  health oracle).
- ✅ Cities feeding training are not `STALE_COLLECTOR` (D17/**D19**
  conjunction rule) and none `CORRUPT` (D7).

**Honesty rule:** nothing is "done" / performance-validated until the
above are met; any number produced before D6 is plumbing, never
performance, and is not quoted as a result anywhere (incl. README).

---

*Single source for this topic. Linked from `EEE_v1.3.md`,
`ARCHITECTURE.md`, `README.md`. Update when the feature contract or the
completion criteria change (not for routine status — that is the debt
plan's job).*
