"""dashbox_ml.diagnostics — pre-D6 hardening & D20 diagnostic harness.

Phase 1.5 (`DEVELOPER_DEBT_PLAN.md`):
  * `holdout_tail` (D20.G.1) — 25 % holdout-tail isolation enforcer.

Forthcoming (calendar-decoupled, default OFF / synthetic-tested only):
  * `d20_integrity`, `d20_edge_ci`, `d20_regime`, `d20_no_side`,
    `d20_report` — day-30 harness per `D20_PROTOCOL.md` §6.

All outputs from this package on real data MUST carry the stamp
`DIAGNOSTIC ONLY — NOT PERFORMANCE (D10)` until D6 closes.
"""
