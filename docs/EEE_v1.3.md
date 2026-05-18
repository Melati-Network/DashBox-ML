# Edge Extraction Engine (EEE) — Strategy & Design (conceptual)

> **Status: CURRENT — conceptual north-star ONLY.** This document
> explains *what we are trying to do and why*. It is **not** an
> implementation spec and contains **no formulas, thresholds, schemas,
> model lists, roadmaps, or performance numbers** — those drift and
> live in one authoritative place each:
>
> | You want… | Read |
> |---|---|
> | As-built architecture / decision engine | **`ARCHITECTURE.md`** |
> | What the model learns / sources / "done" criteria | **`parameter.md`** |
> | What's deferred, why, evidence | **`DEVELOPER_DEBT.md`** |
> | Order, phases, dates, status | **`DEVELOPER_DEBT_PLAN.md`** |
> | Operations (sync/GATE/ingest/backup) | **`WEEKLY_MAINTENANCE.md`** |
>
> Supersedes `Edge_Extraction_Engine_Technical_Documentation_v1.2.md`
> (archived to `docs/archive/`, gitignored; in git history) whose
> implementation chapters had diverged from the code (heuristic fusion,
> 9-label zoo, `aggregated.db`, weekly roadmap, etc.). The *ideas*
> below survived the audit and remain the design intent; the *specifics*
> did not and were removed.
>
> **Nothing is performance-validated until D6** (≥ ~80 days of data).

---

## 1. Purpose & Principles

This is **NOT a weather-forecasting system.** It is a financial
edge-detection system that uses weather as one input to predict
**price movement (return)**, i.e. a *behavioral* engine: it forecasts
how other market participants (mostly bots) will reprice Polymarket
temperature bins as information arrives.

Core principles (these are commitments, not parameters):

- **Probability flow, not exact prediction.** We trade the *direction
  of probability redistribution* across bins, not the temperature.
- **Return as label.** Models are judged on realized return after
  cost, never on temperature accuracy.
- **Per-bin, per-city, per-time.** Edge is re-evaluated continuously
  as forecasts/observations update.
- **Hybrid exit.** Default time-boxed; extended hold is a privilege
  earned by confidence, not a default.
- **Behavioral edge.** We trade against other bots' interpretation of
  the weather, not the weather itself.
- **Elite ≠ high winrate.** A high blended winrate is a red flag for
  overfitting; the goal is high expectancy / profit factor. No target
  number is committed before D6.

## 2. Philosophy & Paradigm

**Old paradigm (wrong):** "What will the temperature be?" → buy that
bin, hold to resolution. Fragile to rounding / heat-burst / black swan.

**New paradigm (correct):** "Which bin will receive probability inflow
in the next ~2 h, and is it mispriced *now*?" → enter on the
mispricing, exit on the repricing, before resolution. The bin need not
win — being less wrong than the market and the market correcting
toward us is what pays.

**Information Evolution.** Market price is a Bayesian belief
distribution over outcomes; it updates *slowly* (stale forecasts,
bots that don't ingest real-time obs, emotional humans, liquidity
constraints). Our edge is **speed and combinatorial depth** — detect
the mispricing before the market corrects.

**Three layers of edge:**
1. **Information** — better/faster data (live obs vs stale 00z forecast).
2. **Analytical** — better processing (cloud cover + radiation ⇒ no
   heat build-up, while the market only sees the raw number).
3. **Behavioral** — exploit market psychology (fade the "heatwave"
   overreaction toward a climatology baseline). A Keynesian beauty
   contest: predict what other bots will believe, not the ground truth.

## 3. Hybrid Strategy — Time-Boxed default, Extended Hold as privilege

Two strategies in tension: **time-boxed** (exit in a few hours —
consistent, compoundable, boundary-risk eliminated) vs
**hold-to-resolve** (higher payout but exposed to rounding / black
swan). **Resolution: default time-boxed; extend ONLY when confidence
is strong AND microstructure supports it (tight spread, deep book).**

Extended hold carries boundary risk and a brutal psychological
profile (a large floating profit can invert before resolution).
Mitigations are conceptual commitments: trailing stop from peak, a
hard max-hold well short of resolution, reduced size, and re-evaluation
on a midday elimination.

Maturity stance (data-driven, not date-driven): **early on, 100%
time-boxed — never extended hold**; only after the model is validated
on enough calendar data does a small extended-hold fraction become
permissible. (The *implemented* gate/threshold values are intentionally
uncalibrated until D6 — see `DEVELOPER_DEBT_PLAN.md` Phase 4; the live
mechanics are in `ARCHITECTURE.md`.)

## 4. Spread, Slippage & Liquidity are Cost (not just features)

**Critical rule:** the training/eval label must be **realized return
after spread** — buy at the ask, sell at the future bid — never a
mid-price return. A bin with a +20 %-on-mid move but a wide spread can
be a *losing* trade; the model must see that, or it will recommend
mathematically-losing trades. Slippage (walking the real book for a
$Y order) and a venue-correct fee are part of the cost, and a hard
liquidity filter (spread / depth / slippage / activity) is
non-negotiable.

*Implementation of this principle* (the price-point cost model with
category fee, the return-space decision gate, the order-book slippage
extractor, and the realized-return backtest) is documented in
`ARCHITECTURE.md` and tracked as D13.5 / D14 / D11 / D3 / D15 in
`DEVELOPER_DEBT.md` — deliberately kept out of this doc so the concept
and the (evolving) numbers never contradict each other again.

---

## What this document deliberately does NOT contain

Model zoo & labels, fusion/EV/Kelly formulas, thresholds, gas/fee
values, the database schema, the phased roadmap, SQL, and any
metric/PnL. Each of those has exactly one authoritative home (table at
the top). If you find such a specific here in future, it is a bug in
this doc — delete it and point to the right source.

*Conceptual design. Revised when the **strategy** changes, not when an
implementation detail changes.*
