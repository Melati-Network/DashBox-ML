# Developer Debt — Sequenced Execution Plan

Companion to **[`DEVELOPER_DEBT.md`](DEVELOPER_DEBT.md)**. That file is
*what & why* (evidence per item). This file is *in what order & when*.

**Governing principle.** **D6** (≥ ~80 days of data) is **pure calendar
time** — the collector runs 24/7 and we cannot accelerate it. Therefore
every item that needs *real edge / statistical significance* is blocked
behind D6, but every item that is *code correctness or measurement
infrastructure* is **not** — and must be done **now**, while data
accrues, so that the day D6 matures, validation is one button, not a
month of engineering. The plan front-loads all calendar-decoupled work.

**Hard rules (do not violate while executing this plan):**
- Numbers from time-rescaled / synthetic data are **plumbing proof
  only** — never quoted as performance (D10).
- Nothing is performance-validated until **D6** (audit standing rule).
- No item is "done" until its `DEVELOPER_DEBT.md` **Acceptance** is met;
  then move it to the "Done / implemented" section there.
- Auditor/Developer role split respected: measurement code that could
  silently fabricate edge (D15/D11/D3) gets the same scrutiny as the
  leakage audit.

---

## Dependency DAG

```mermaid
flowchart TD
    D13_5["D13.5<br/>(unit decision)"] --> D14C["D14 (code)<br/><i>corrects D2</i>"]
    D14C --> D10["D10<br/>smoke-test oracle"]
    D10 -.guards.-> D8["D8 registry"]
    D10 -.guards.-> D4["D4 feat registry"]
    D10 -.guards.-> D5["D5 corr@inference"]
    D10 -.guards.-> D3["D3 RR-backtest"]

    D7["D7 (taipei 51/51)"] --> D15["D15<br/>clean per-market dataset"]
    D8 --> D15
    D4 --> D15
    D5 --> D15

    D15 --> D12_4["D12.4 (BUY_NO)"]
    D12_4 --> D3
    D15 --> D11["D11<br/>orderbook extractor + maker-fill"]
    D11 --> D14C
    D11 --> D3
    D11 --> D9["D9 (m2 reframe — subsumed by D1)"]

    subgraph P15["PHASE 1.5 — pre-D6 hardening (calendar-decoupled, default OFF)"]
        direction TB
        D17V["D17.V.1<br/>MARKET_GAP verdict"]
        D20G["D20.G.1–.4<br/>anti-contamination guards"]
        D20H["D20.H.1–.6<br/>day-30 harness"]
        D12Xi["D12.X.1/.2/.3/.5<br/>interface skeleton (identity)"]
        D13X51["D13.X.5.1<br/>forecast-window knob"]
    end
    D3 --> P15
    D15 --> P15
    D11 --> P15
    D10 --> P15

    subgraph CAL["PURE CALENDAR (Phase 4 only)"]
        direction TB
        D6["D6<br/>≥~80d data<br/>collector only — cannot be worked, only waited"]
        D12X["D12.1/.2/.3/.5 (values)"]
        D13X["D13.1–.4 (decisions)"]
    end
    P15 -.feeds.-> CAL

    classDef cal fill:#FFEBEE,stroke:#C62828,color:#000
    classDef done fill:#E8F5E9,stroke:#2E7D32,color:#000
    classDef ready fill:#E3F2FD,stroke:#1565C0,color:#000
    classDef p15 fill:#FFF8E1,stroke:#F57C00,color:#000
    class D6,D12X,D13X cal
    class D13_5,D14C,D10,D8,D4,D5,D7,D15,D11,D3,D9,D12_4 ready
    class D17V,D20G,D20H,D12Xi,D13X51 p15
```

Read top-to-bottom = required order. D6 / the right-hand "PURE CALENDAR"
cluster are **calendar-gated** and worked only in Phase 4.

---

## Phase 0 — Spec decisions (no code; unblocks D14 + D3; this week)

| Item | Action | Status |
|---|---|---|
| **D13.5** | **🟢 DECIDED 2026-05-17 — Hybrid:** internal math price-point (EEE/D14 unchanged), decision gate in return space `net_return = net_edge/entry_price ≥ min_net_return`; `min_net_return` number deferred to D14#5/Phase 4. Recorded in EEE doc §9.1+§11.1 notes, `config.yaml inference:` D13.5 block, `DEVELOPER_DEBT.md` D13.5. Gate-wiring itself is **Phase-1 D14(code)**. | 🟢 decision done |
| **D14 unit fix** | ✅ Correction box + suggestion #2 fixed (`feeRate·p·(1−p)`). | 🟢 done |

Rationale: the D14 audit round-2 showed the fee differs **~10×**
between price-point and return-on-capital space. No cost work below is
meaningful until the unit is pinned. This is a decision, not code — do
it first, it costs an afternoon and unblocks two phases.

## Phase 1 — Code correctness, calendar-decoupled (do now; ordered)

Each step lands behind the **D10** test once D10 exists, so do D10 first.

| # | Item | Deliverable | Blocks-removed |
|---|---|---|---|
| 1 | **D10** ✅ | `tests/test_d10_pipeline_smoke.py`: real raw DBs, timestamps rescaled ~120 d + forced signal path. 6/6 hard asserts (0 skips, ~10 s): m1+m3 trained & walk-forward, 0 leak/price cols, group OVERLAP=0, corr recorded, registry+artifacts written, backtest numeric. **DONE — regression gate now live for #2–#6 and Phase 2/3.** | done |
| 2 | **D8** ✅ | `model_guard.py`: pre-train atomic snapshot+retention (wired in run_training); `check_registry_health` in run_inference refuses/loud-warns on missing/inconsistent/stale models. Config `snapshot_retain`/`strict_registry`. **DONE — 8/8 unit tests + D10 green.** | done |
| 3 | **D7** 🟢 | Detector (`analyze_ingestion` → `CORRUPT`) + quarantine + `WEEKLY_MAINTENANCE.md` runbook + tests **DONE**; taipei `ticks` fully recovered from VPS and verified healthy. | done |
| 4 | **D14 (code)** ✅ | `utils/cost_model.py` (single source) used identically by fusion + backtest: `feeRate·p·(1−p)`, taker-only, maker 0, gas 0; D13.5 return-space gate wired. **DONE — 7/7 + D10 + backtest regression green.** Threshold NUMBER stays Phase 4. | done |
| 5 | **D4** ✅ | `feature_policy.py`: declarative `FEATURE_GROUPS` + `allowed_for` roles; `banned_columns`/`assert_no_banned` single enforcement; trainer/multi_trainer consume it (no hardcoded copies). **DONE — 6/6 + regression.** | done |
| 6 | **D5** ✅ | fusion records `corr(model_prob, market_prob)` on the live decision set (signal_breakdown.json), loud-warns ≥ `market_corr_warn`, opt-in `suppress_on_market_corr`. **DONE — 3/3 + regression.** | done |
| 7 | **D21** ✅ | `model_guard.py`: empty path registry bypass validation fix (using `is_file()` + empty string checks) and new unit test. **DONE — 10/10 model guard tests green.** | done |
| 8 | **D22** ✅ | `fusion.py`: EEE `net_edge` unit mix spread correction (subtracting absolute spread `ba - bb` instead of percentage spread ratio). **DONE — 11/11 + D14 cost parity tests green.** | done |
| 9 | **D37** ✅ | **CRITICAL (2026-05-30 audit).** Per-city inference (`city_engine.py`, `multi_model.py`) loaded feature order from the importance-sorted CSV, not training order → LightGBM positional predict scrambled all 51×8 predictions. Fix: features from `model.feature_name()`; new regression test pins inference to ground truth. **DONE — 19/19 targeted + 487 full.** No retrain needed (re-run inference). | done |
| 10 | **D38** ✅ | **(2026-05-30 audit).** `market_implied_entropy` (D26) missing from the D4 `contract_price` firewall denylist → leaked into outcome models m1/m6/m7. Fix: added to `FEATURE_GROUPS["contract_price"]`; membership snapshot test updated. **DONE — full suite green.** Effective on next retrain. | done |
| 11 | **D39** ✅ | **CRITICAL (2026-05-30 audit).** Active per-city `CityTrainer` bypassed the price firewall AND the group-disjoint split (`_create_trainer` never received `training_config` → `price_exogenous=False`, `group_cols=None`). Outcome spine m1/m6/m7 trained on contract price (circular edge) + non-disjoint split leaked market-constant labels. Fix: mirror `multi_trainer.py`; 2 regression tests. **DONE — 10/10 per-city.** Operator must re-retrain `--force`. | done |

**Phase 1 exit:** `pytest` (D10) green; cost stack identical
inference≡backtest; registry safe; 51/51 cities ingest; corr recorded
live. "Is the codebase healthy?" answerable in seconds, anytime.

## Phase 2 — Measurement infra (memory-bounded, incremental)

Prerequisite for **any** NO / impossible / timing / slippage number
being real. Built like the existing DuckDB ingest: incremental,
streaming, never materialise all books/markets in RAM.

| # | Item | Deliverable |
|---|---|---|
| 7 | **D15** ✅ | `datasets/clean_markets.py` + `scripts/build_clean_markets.py`: read-only, per-city memory-bounded, incremental; YES+NO carried; case-normalised join; dead-quote flag; table-derived terminal_outcome. **DONE — 6/6 + CLI; unblocks D12.4, feeds D11.** |
| 8 | **D11** ✅ | `datasets/orderbook_features.py` + `scripts/build_orderbook_features.py`: contract enforced (no raw JSON out), memory-bounded streaming extractor (microprice, $Y slippage walked, depth@N, imbalance, size-to-move); `maker_fill_band()` = explicit optimistic/pessimistic ASSUMPTION (D11.5). **DONE — 6/6 + CLI.** Live-net_edge wiring = D14#5/Phase 4. |

**Phase 2 exit:** D12.4 is *measurable*; slippage feeds `net_edge`;
maker-fill PnL only ever reported with its fill-risk band.

## Phase 3 — Strategy expansion (needs Phase 2; significance still D6-gated)

| # | Item | Deliverable |
|---|---|---|
| 9 | **D12.4** 🟡 | **Measurement DONE** via D15+D3 (BUY_NO measurable: nyc NO trades=3,358, PLUMBING); NO slippage = D11. Aligner-spine un-drop + live fusion BUY_NO mapping **intentionally deferred to D6-era** (rewrites the YES grain → zero validated value + big regression surface pre-D6). |
| 10 | **D9** ✅ | m2 retired standalone (`config` default OFF; subsumed by m1-distribution + m3; fusion has 0 m2 dep). **DONE — 2/2 + regression.** |
| 11 | **D3** ✅ | `backtest/rr_backtest.py` + `scripts/run_rr_backtest.py`: realized-return-after-spread on D15, D14 costs, group-disjoint by construction, YES & NO. **DONE — 4/4 + CLI; PLUMBING until D6.** |

**Phase 3 exit:** NO/cross-bin measurable; backtest uses
realized-return-after-spread + correct costs; reproducible (NOT
significant until D6).

## Phase 1.5 — Pre-D6 hardening & D20 harness 🟢 **COMPLETE 2026-05-21** (16/16)

> **Auditor consultation 2026-05-21.** Phases 1–3 green; D20 protocol
> locked today. Before day-30 fires (2026-06-18) there is
> calendar-decoupled work that is **not yet** executed: (a) **D20.H**
> harness (`D20_PROTOCOL.md` §6), (b) **D20.G** anti-contamination
> guards (`D20_PROTOCOL.md` §0 enforced in code), (c) **D12.X**
> interface skeleton (split from Phase 4 D12.1/.2/.3/.5 — interface
> = code-only, value = D6-gated), (d) **D17.V.1** explicit MARKET_GAP
> verdict, (e) **D13.X.5.1** forecast-window knob plumbing.
>
> **🟢 COMPLETED 2026-05-21.** All 16 sub-items landed across 8 weekly
> commits (`d9f8364` backlog + `39f6d01`/`7a65796`/`d9f9a42`/
> `1236f2c`/`150980c`/`49bf237`/`a7a81f0`/this week). Total: 22 files
> added/modified, ~8,500 lines, 178 new tests (139 → 408 in suite).
> Day-30 protocol (locked 2026-05-21, fires 2026-06-18) can be run
> today via `python scripts/run_d20_day30.py --dry-run --date
> 2026-06-18 --output reports/`. All four sub-items emit real probe
> verdicts; no placeholders in `reports/D20_day30_<date>.md`.
>
> **Hard rule (un-violated by Phase 1.5):** all deliverables are default OFF
> / byte-identical to current behavior; all are tested on synthetic
> / time-rescaled data. Nothing advances D6 — the goal is: when
> D6 arrives, Phase 4 = swap values/implementations, not engineering.
>
> **Target exit ≈ 2026-06-14** (≥ 4 days buffer before day-30 fires).
> Total estimation ~20–30 dev-days; D6 ≈ 11 weeks from now.

Dependency order (only items in Phase 1.5; all Phase 1–3 ✅):

| # | Item | Dep | Est. | Suggested Slot |
|---|---|---|---|---|
| 1 | **D17.V.1** explicit `MARKET_GAP` verdict | D19✅ | S (0.5d) | Week 1 — quick win |
| 2 | **D20.G.1** holdout-tail isolation enforcer | D15✅, D3✅ | S–M (1–2d) | Week 1 — guard before harness reads data |
| 3 | **D20.G.2** placeholder-threshold tripwire | D14✅ | S (0.5d) | Week 1 |
| 4 | **D20.H.1** integrity harness (I1–I6) | D4/D8/D15/D17,19✅ | M (2–3d) | Week 2 |
| 5 | **D20.H.6** report renderer (skeleton) | — | S–M (1–2d) | Week 2 (parallel #4) |
| 6 | **D20.H.2** edge-as-CI reporter (E1–E6) | D14✅, D3✅ | M (2–3d) | Week 3 |
| 7 | **D20.H.4** NO-side boundary probe (B1–B5) | D15✅, D11✅ | M (2–3d) | Week 3 (parallel #6) |
| 8 | **D20.H.3** regime half-life probe (R1–R3) | D10✅ | M–L (3–5d) | Week 4 |
| 9 | **D20.H.5** day-30 runner | H.1–H.4 | S (1d) | Week 5 |
| 10 | **D20.G.3** pre-registration drift detector | H.1–H.4 | S–M (1–2d) | Week 5 |
| 11 | **D20.G.4** D18 flag-flip gate | D18✅ | S (0.5d) | Week 5 |
| 12 | **D13.X.5.1** forecast-window knob plumbing | — | S (1d) | Week 6 |
| 13 | **D12.X.3** `prob_win` calibration interface | D5✅, D14✅ | S–M (1–2d) | Week 6 |
| 14 | **D12.X.1** `max_drawdown_2h` risk-model interface | D11✅ | S–M (1–2d) | Week 6 |
| 15 | **D12.X.5** m3 magnitude sizing plumbing | — | S–M (1–2d) | Week 7 |
| 16 | **D12.X.2** `RiskManager` skeleton | — | M (2–3d) | Week 7–8 |
| 17 | **D25** Polymarket Market Manipulation and Anomaly Mitigation 🟡 | — | M (2–3d) | **DONE 2026-05-23, AMENDED 2026-05-24** (spread filter rolled back, was misdiagnosis; depth-imbalance cap retained — see D25 entry in DEVELOPER_DEBT.md) |
| 18 | **D26** Situational Awareness and Diurnal Feature Expansion ✅ | — | M (3–4d) | **DONE 2026-05-23** |
| 19 | **D27** Sensor-to-Settlement Calibration via Winning Bin Target Shift ✅ | — | S–M (1–2d) | **DONE 2026-05-23** |
| 20 | **D28** Historical METAR/TAF Retroactive Backfill & Feed | — | M (2–3d) | **Post-D6 / Strategy Expansion (Active)** |
| 21 | **D29** Satellite Cloud Imagery Retroactive Backfill & Pipeline | — | L (4–5d) | **Post-D6 / Strategy Expansion (Active)** |
| 22 | **D30** Bin reference frame is per-city (F/C/mixed) and undocumented 🟡 | D27 (residue) | M (2–3d audit + decision) | **Step 1+3+4 DONE 2026-05-23 — fitter + JSON + 11-US retrain + ARCHITECTURE §4.1. Step 2 architecture decision D6-gated.** |
| 23 | **D31** Seven cities flagged as bin-layout-mixed by the initial small-sample audit ✅ | D30.Step1 | S (TOL recalibration after domain confirmation) | **RESOLVED 2026-05-24 — domain operator confirmed all 7 are Celsius markets; `_MEDIAN_RESIDUAL_TOL` 2.0 → 12.0 °C; `mixed` cohort now empty; mechanism retained as safety net via test invariant.** |


**Minimal critical path (if only these 3 tasks are green pre day-30, the protocol can fire with a valid deliverable):** D20.G.1 → D20.H.1 → D20.H.5. The rest add quality diagnostics & permanent guards.

**Phase 1.5 exit:** 6 D20 harnesses green on synthetic + time-rescaled data; 4 D20.G guards active in CI; one negative test intentionally red by design; D12.X.1/.2/.3/.5 interfaces green with default identity (byte-identical); `D20_PROTOCOL.md` §7 Amendments is still empty.

## Phase 4 — Validation gate + post-D6 calibration (calendar-gated)

Worked **only** once D6 matures. Approx timeline (data started
~2026-05-15; depends on collector uptime):

| Checkpoint | ≈ Date | Work |
|---|---|---|
| ~30 days | **~2026-06-14** | D13.2 first timing-emergence sniff; sanity re-run on group-disjoint. |
| ~80 days (**D6**) | **~2026-08-03** | Full re-run + re-audit, ≥~80 d walk-forward over market groups. m1/m2/m6/m7 validated or not. |
| ~80–90 days | **~2026-08-13** | D13.1–.4 (timing emergence, basket prototype on `net_edge`, forecast-window knob), D9 final call. |

Post-D6 calibration (needs real edge **and** real slippage from D11):
- **D12.3** `prob_win` calibrated classifier (replaces `prob_win=model_prob`).
- **D12.1** trained `max_drawdown_2h` risk model → Kelly `risk_cap`.
- **D12.2** daily circuit breakers in an execution `RiskManager` (not per-row).
- **D12.5** m3 magnitude as a primary sizing input.
- **D14 #5** calibrate `min_net_edge`/Kelly vs the doc 12 %/20 % on real edge.

**Phase 4 exit:** metrics trusted; thresholds calibrated on real edge +
real slippage; D1–D15 Acceptances closeable.

---

## Status / phase index

| Item | Phase | Calendar-gated? | Status |
|---|---|---|---|
| D1, D2 | — | — | 🟢 done |
| D13.5 (unit decision) | 0 | no | 🟢 decided (Hybrid; gate-wiring → P1) |
| D14 unit fix (doc) | 0 | no | 🟢 done |
| D10 | 1 | no | 🟢 done (6/6 asserts, ~10s; regression gate live) |
| D8 | 1 | no | 🟢 done (snapshot + staleness guard; 8/8 tests) |
| D7 | 1 | no | 🟢 done 2026-05-18 — taipei re-pulled & verified (aligner 5,946 rows; GATE OK, no CORRUPT) |
| D14 (code) | 1 | no (tuning→4) | 🟢 done (cost_model; fusion≡backtest; 7/7 + regression) |
| D4 | 1 | no | 🟢 done (feature_policy.py single source; 6/6 + regression) |
| D5 | 1 | no | 🟢 done (inference corr guard recorded+suppressible; 3/3) |
| D15 | 2 | no (signif→D6) | 🟢 done (clean_markets builder; 6/6 + CLI) |
| D11 | 2 | no (signif→D6) | 🟢 done (extractor + D11.5 fill band; 6/6 + CLI) |
| D12.4 | 3 | no (signif→D6) | 🟡 measurement done (D15+D3); aligner-spine + live BUY_NO = D6-era |
| D9 | 3 | partial | 🟢 done (m2 retired standalone; default OFF; 2/2) |
| D3 | 3 | no (signif→D6) | 🟢 done (rr_backtest; 4/4 + CLI; PLUMBING) |
| D6 | 4 | **yes (pure)** | 🔴 |
| D12.1/.2/.3/.5 | 4 | yes | 🔴 |
| D13.1–.4 | 4 | yes | 🔴 |
| **D16** (per-city path / red tests) | post-audit | no | 🟢 done 2026-05-18 — FIX (not retire); suite 103/103 |
| **D17** (collector-health: freshness axis) | post-audit | core done / calibrate D6 | 🟡 2026-05-18 — STALE_COLLECTOR 2 rules (never-redeployed + cross-city recency) built + GATE/runbook reframed; ✅ over-flag RESOLVED by D19 (2026-05-19): no-market candidates → benign MARKET_GAP; fine lag thresholds post-D6 |
| **D18** (wire derived signals → training features) | post-audit | scaffold now / **value gated by D6** | 🟡 2026-05-19 — calendar-decoupled scaffold landed: feature_policy D18 firewall groups + `derived_signals.py` gated 1:1 join (default OFF = byte-identical) + config/CLI wiring; 12 D18 tests, D4/D10 updated, suite 122 green. Flag-ON + value claim still D6-gated by design (audit standing rule) |
| **D19** (D17 over-flag fix: conjunction guard) | post-audit | done / threshold D6 | 🟢 RESOLVED 2026-05-19 — `apply_market_gap_guard` + shared `_has_recent_market_activity` predicate: stale ∧ no recent ticks ⇒ benign MARKET_GAP (`[INFO]`, GATE OK); stale ∧ recent ticks ⇒ STALE_COLLECTOR kept. Both D17 rules, never overrides CORRUPT; 9 tests, D17 unaffected, suite 130 green. Shared defn for collector C5; only `lag_h` post-D6 |
| **D20** (day-30 pre-registered diagnostic + regime half-life probe) | post-audit | scaffold now / **run at day-30 (pre-D6, non-gating); interpret post-D6** | 🔴 2026-05-19 — surfaced by consultation: 2-clock tension (statistical power vs stationarity). Does **NOT** move D6 (still the sole value-claim gate). Adds a *pre-registered* day-30 checkpoint whose deliverable is **diagnostics, not go/no-go**: pipeline integrity on real data + edge-as-CI vs breakeven (green only if CI-lower > breakeven) + regime half-life probe (retunes static-vs-rolling **D13** architecture). Eval protocol locked BEFORE the look (anti-forking-paths). Day-30 numbers NEVER quoted as performance (D10 rule) |
| **D20.H.1–.6** (day-30 diagnostic harness — code) | **1.5** | no (calendar-decoupled per `D20_PROTOCOL.md` §6) | 🟢 **6/6 done 2026-05-21** — H.1 (27/27); H.6 (28/28); H.2 (26/26); H.5 runner+CLI (16/16); H.3 (20/20); **H.4 (21/21, SHARPER/DULLER/INDISTINGUISHABLE verdict tri-state, stratified bootstrap on condition_id, wired into runner)**. Full D20.H harness complete |
| **D20.G.1–.4** (anti-contamination guards — code enforces §0) | **1.5** | no | 🟢 **4/4 done 2026-05-21** — G.1 (17/17); G.2 (9/9); G.3 (12/12); **G.4 (D18 flag-flip gate) 🟢 `dashbox_ml/diagnostics/d18_flag_gate.py` (17/17 tests): refuses `features.derived_signals_enabled=true` unless §7 Amendment OR `[D6-GATED-OVERRIDE]` commit tag**. Full D20.G family complete |
| **D12.X.1/.2/.3/.5** (interface skeletons; values stay Phase 4) | **1.5** | no (interface) / yes (values → P4) | 🟢 **4/4 done 2026-05-21** — X.3 calibrator (15/15); X.1 risk_model + Kelly-cap helper (20/20); **X.2 RiskManager** 🟢 `dashbox_ml/inference/risk_manager.py` daily-drawdown breaker + fusion wiring (23/23); **X.5 m3 magnitude sizing** 🟢 `fusion.py` plumbing with NaN fail-safe + clipping (11/11). All four byte-identical with defaults |
| **D17.V.1** (explicit `MARKET_GAP` verdict) | **1.5** | no | 🟢 DONE 2026-05-21 — `apply_market_gap_detection` in `scripts/analyze_ingestion.py` relabels `OK` cities with fresh weather but no recent market activity as `MARKET_GAP` (cohort-relative; shared `_has_recent_market_activity` predicate with D19); 8/8 tests, existing D17+D19 16/16 still green. Threshold calibration stays post-D6 |
| **D13.X.5.1** (forecast-window knob plumbing) | **1.5** | no (plumbing) / yes (decision → P4) | 🟢 DONE 2026-05-21 — `config/config.yaml` `inference.forecast_window_k: null` default-disabled; `fusion.py` adds `g_window` guard with NaN-forecast fail-safe + `fail_forecast_window` breakdown record. **D13.1 decision** (whether to use it) **stays post-D6**. 8/8 tests in `tests/test_d13_x_5_1_forecast_window.py` |
| **D21** (Registry empty-path / directory bypass) | **post-audit** | no | 🟢 DONE 2026-05-21 — `model_guard.py` checks for non-empty string and uses `is_file()` check; added dedicated unit tests; all model_guard tests green. |
| **D22** (Unit mix in EEE `net_edge` calculation) | **post-audit** | no | 🟢 DONE 2026-05-21 — corrected `fusion.py` `net_edge` calculation to subtract absolute spread `(ba - bb)` instead of percentage spread ratio; added test parity assert; all green. |
| **D23** (Midnight UTC timezone shift in Time Guard) | **post-audit** | no | 🟢 DONE 2026-05-22 — resolved hours_to_resolve calculations using local timezone midnight at end of target date |
| **D24** (Case Mismatch in CityLabelGenerator) | post-audit | no | 🟢 DONE 2026-05-22 |
| **D25** (Polymarket Market Manipulation and Anomaly Mitigation) | **1.5** | no | 🟡 DONE 2026-05-23, AMENDED 2026-05-24 — original spread filter (0 or >0.80) **rolled back** after follow-up audit found it misdiagnosed structural Polymarket weather-market illiquidity as manipulation and dropped 99.7% of YES ticks. `ticks_hourly_resampled` view retained, depth-imbalance clamp `[0.1, 10.0]` retained (the one confirmed mitigation), spread filter replaced by orderbook-state flags (`is_dead_quote` / `is_zero_spread` / `is_wide_spread` / `is_floor_bid` / `is_ceiling_ask`) in FeatureFactory. Restored 1,430× trainable ticks; training went from 1/13→51/51 cities. See D25 entry in DEVELOPER_DEBT.md for full audit. |
| **D26** (Situational Awareness and Diurnal Feature Expansion) | **1.5** | no | 🟢 DONE 2026-05-23 — implemented solar angle astronomical geometry, Magnus-Tetens dew point depression, implied market entropy, obs valid recency, climatology z-score lookup, pressure trend (3h/6h), forecast revision momentum (12h), degree-hours heat accumulation, with 6/6 unit tests green |
| **D27** (Sensor-to-Settlement Calibration via Winning Bin Target Shift) | **1.5** | no | 🟢 DONE 2026-05-23 — shifted `m1_temp_regression` target from `label_actual_temp_c` to `winning_bin` in `multi_trainer.py` + `city_trainer.py`. **Audit 2026-05-23 (during D30 surfacing): the register premise was incorrect** — `label_actual_temp_c` is 303,543/303,543 rows from `resolved_actual_temp_c` (= airport station, NOT Open-Meteo); the bug D27 actually fixed is bin-unit mismatch across cities. Root cause now tracked in **D30**. Per-city operational fix retained (FusionEngine CDF invariant; sanity retrain on london verified; 4/4 dedicated tests + 45/45 regression). NYC/Miami/9 US Fahrenheit cities still pending operational retrain → tracked under D30.Step4 |
| **D28** (Historical METAR/TAF Retroactive Backfill & Feed) | **4/Opt** | no | 🔴 active / exploration — backfill aviation logs to unblock T-2h micro-precision forecasts |
| **D29** (Satellite Cloud Imagery Retroactive Backfill & Pipeline) | **4/Opt** | no | 🔴 active / exploration — retroactive satellite image embeddings for visual cloud ceilings |
| **D30** (Bin reference frame is per-city F/C/mixed and undocumented) | **1.5** | partial (Steps 1+3+4 now / Step 2 decision D6-gated) | 🟡 DONE 2026-05-23 (Steps 1+3+4) — fitter `dashbox_ml/datasets/bin_frames.py` + CLI `scripts/build_bin_frames.py` + canonical `config/bin_frames.json` (11 F / 32 C / 7 mixed / 1 no_data); `tests/test_d30_bin_frames.py` 34/34 incl. JSON↔YAML sync invariant + 11-US-cohort guard; `ARCHITECTURE.md §4.1 Bin reference frame`; 11 US cities operationally retrained (`scripts/train_cities.py --city <c> --force` for atlanta…seattle) → m1 `target_col=winning_bin`, FusionEngine CDF distribution proven non-zero end-to-end (NYC pre-D27: silently 0; post: model_prob ∈ [0, 0.29, 1.0]). **Step 2** (per-city vs canonical-Celsius architecture decision) D6-gated by audit standing rule |
| **D31** (Seven cities flagged as bin-layout-mixed by the initial small-sample audit) | **1.5** | no | 🟢 RESOLVED 2026-05-24 — domain operator confirmed all 7 cities (helsinki, jeddah, mexico-city, qingdao, seoul, taipei, tokyo LOW) use Celsius markets; the 2-7 °C residuals are forecast/station noise + bin-label offsets, not unit mismatches. `_MEDIAN_RESIDUAL_TOL` recalibrated 2.0 → 12.0 °C in `dashbox_ml/datasets/bin_frames.py`; `mixed` cohort now empty; `config/d31_excluded_cities.yaml` `excluded_cities: []` in lockstep via the `test_bin_frames_json_and_d31_yaml_in_sync` invariant. Mechanism retained as safety net for any future drift |


> D16/D17 surfaced by the 2026-05-18 doc audit, NOT regressions of it
> (proven: the 2 red tests fail identically at `87ea1c2`, pre-doc-work;
> no test reads the moved docs). Calendar-decoupled, not D6-blocking.

**Critical path to a trustworthy first trade:**
D13.5 → D10 → D14(code) → D15 → D11 → D3 → **D20.G.1 ✅ + D20.H.1 ✅ +
D20.H.5 ✅** (Phase 1.5 minimum complete 2026-05-21; day-30 protocol
can fire 2026-06-18 with synthetic dry-run or once a real-data adapter
lands) → **D6 wait** → D12.3 + D14 #5 calibration.

*Owner: ML/dev. Re-sequence when an item's Acceptance closes or a new
debt lands. Linked from `README.md` and `DEVELOPER_DEBT.md`.*
