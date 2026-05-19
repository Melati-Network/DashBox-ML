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

```
                 ┌─────────────────────────── PURE CALENDAR ──────────────────────────┐
                 │                                                                     │
   D13.5 (unit)  │   D6  (≥~80d data — collector only; cannot be worked, only waited)  │
      │          │                                  │                                  │
      ▼          └──────────────────────────────────┼──────────────────────────────────┘
   D14(code) ◄── corrects D2                         │
      │                                              │
      ▼                                              ▼
   D10 (smoke-test oracle) ──guards──► D8, D4, D5, D14(code), D3      D12.1/.2/.3/.5
      │                                                               D13.1–.4
   D7 (taipei 51/51) ──┐                                                  ▲
   D8 (registry) ──────┤                                                  │
   D4 (feat registry) ─┤                                                  │
   D5 (corr@inference) ┘                                                  │
                 │                                                        │
                 ▼                                                        │
   D15 (clean per-market dataset) ──► D12.4 (BUY_NO) ──► D3 (RR-backtest) ┘
                 │                         ▲
                 ▼                         │
   D11 (orderbook extractor + maker-fill) ─┘──► feeds D14 slippage, D3
                 │
                 ▼
   D9 (m2 reframe — low priority, subsumed by D1)
```

Read top-to-bottom = required order. D6 / the right-hand column are
**calendar-gated** and worked only in Phase 4.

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
| 3 | **D7** 🟡 | Detector (`analyze_ingestion` → `CORRUPT`) + quarantine + `WEEKLY_MAINTENANCE.md` runbook + tests **DONE**; taipei `ticks` unrecoverable locally → **re-pull from VPS still open** (maintainer creds). | partial — 50/51 clean; taipei pending re-pull |
| 4 | **D14 (code)** ✅ | `utils/cost_model.py` (single source) used identically by fusion + backtest: `feeRate·p·(1−p)`, taker-only, maker 0, gas 0; D13.5 return-space gate wired. **DONE — 7/7 + D10 + backtest regression green.** Threshold NUMBER stays Phase 4. | done |
| 5 | **D4** ✅ | `feature_policy.py`: declarative `FEATURE_GROUPS` + `allowed_for` roles; `banned_columns`/`assert_no_banned` single enforcement; trainer/multi_trainer consume it (no hardcoded copies). **DONE — 6/6 + regression.** | done |
| 6 | **D5** ✅ | fusion records `corr(model_prob, market_prob)` on the live decision set (signal_breakdown.json), loud-warns ≥ `market_corr_warn`, opt-in `suppress_on_market_corr`. **DONE — 3/3 + regression.** | done |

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

> D16/D17 surfaced by the 2026-05-18 doc audit, NOT regressions of it
> (proven: the 2 red tests fail identically at `87ea1c2`, pre-doc-work;
> no test reads the moved docs). Calendar-decoupled, not D6-blocking.

**Critical path to a trustworthy first trade:**
D13.5 → D10 → D14(code) → D15 → D11 → D3 → **D6 wait** → D12.3 +
D14 #5 calibration.

*Owner: ML/dev. Re-sequence when an item's Acceptance closes or a new
debt lands. Linked from `README.md` and `DEVELOPER_DEBT.md`.*
