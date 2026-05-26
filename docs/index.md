# DashBox-ML — Documentation Home

Welcome to the internal documentation site for the **DashBox-ML** Edge Extraction Engine. This repository tracks our as-built architecture, tech debt, execution strategies, operations, and empirical edge investigations.

> [!NOTE]
> **Project Status (as of 2026-05-22):** Awaiting **D6** calendar maturity (≥ ~80 days of market-coverage data; ≈ 2026-08-03). **No performance metrics are validated** prior to D6 under the D10/D20 rules. The day-30 diagnostic protocol ([D20](D20_PROTOCOL.md)) was locked on 2026-05-21 and triggers around 2026-06-18. The Phase 1.5 Virtual Shadow Trading framework is fully merged and operational in the codebase.

---

## Navigation Guide

| Intent / Goal | Documentation Entry Point |
|---|---|
| Understand the **as-built pipeline architecture & decision logic** | [Architecture Guide](ARCHITECTURE.md) |
| Read about the **Virtual Shadow Trading framework** and its mechanics | [Architecture — §4. Shadow Trading](ARCHITECTURE.md#4-virtual-shadow-trading-framework) |
| Review the **empirical evidence** of tradeable edges in raw book data | [Edge Investigation](EDGE_INVESTIGATION.md) |
| Read the **complementary-token arbitrage analysis** (mint/merge mechanics, real findings, ML integration plan) | [Arbitrage Opportunity Analysis](ARBITRAGE_OPPORTUNITY_ANALYSIS.md) |
| Study **what the models learn** and their feature engineering scopes | [Parameters & Learning Contract](parameter.md) |
| Review the core **north-star trading strategy** and EV logic | [Strategy — EEE v1.3](EEE_v1.3.md) |
| Track active **technical debt, backlogs, and milestone plans** | [Tracked Debt](DEVELOPER_DEBT.md) · [Execution Plan](DEVELOPER_DEBT_PLAN.md) |
| Read the pre-registered **day-30 locked integrity protocol** | [D20 Protocol (Locked)](D20_PROTOCOL.md) |
| Execute **weekly maintenance, ingestion, and VPS pruning** | [Weekly Maintenance Runbook](WEEKLY_MAINTENANCE.md) |
| Understand **AI agent role boundaries** and interaction rules | [AI Developer Role](ROLE_DEVELOPER.md) · [AI Auditor Role](ROLE_AUDITOR.md) |

---

## Immutable Standing Rules (Never Violate)

1. **Plumbing and Correctness Only**: Metrics from rescaled, synthetic, or < D6 data are purely for plumbing verification. They must **never** be cited as true performance or PnL (D10 rule).
2. **Strict Role Separation**: The AI Auditor remains read-only for codebase and commands; the AI Developer operates the write/edit lifecycle.
3. **No Feature Creep**: Adding experimental feature breadth on thin data (< D6) causes overfitting and invalidates statistical tests. Keep features structural.
4. **Main Branch Branching Workflow**: Every merge to the `main` branch must follow the audited staging-to-main fast-forward flow under user approval.

---

## Reproducing Documentation Charts

Charts shown in [Edge Investigation](EDGE_INVESTIGATION.md) are generated deterministically from the raw read-only SQLite files:

```bash
pip install -r requirements-docs.txt
python scripts/generate_doc_charts.py
```

## Running MkDocs Locally

To preview or compile this documentation site locally:

```bash
pip install -r requirements-docs.txt
mkdocs serve   # Live preview at http://127.0.0.1:8000
mkdocs build   # Compile static HTML site to site/ (gitignored)
```
