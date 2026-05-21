"""D12.X.2 — `RiskManager` skeleton (Phase 1.5 plumbing).

`DEVELOPER_DEBT.md` D12.X.2 (split from D12.2). The EEE doc §11.4
calls for daily circuit breakers — *portfolio-level* state, not a
per-row feature (forward-looking). The trading-loop layer that
maintains this state does not exist yet; this module locks the API
now so Phase 4 (post-D6) plugs in execution / persistence without
touching call sites.

Hard rule (D6 + D10): the default :class:`PassThroughRiskManager`
**always allows** trading. Wiring it into ``FusionEngine`` with default
config is byte-identical with pre-D12.X.2 behaviour.

API
---
* :class:`RiskManager` — abstract ``check_breaker(now)
  -> (allowed, reason)``.
* :class:`PassThroughRiskManager` — always allows (today).
* :class:`DrawdownBreakerRiskManager` — closes the gate when settled
  daily P&L breaches ``daily_drawdown_limit`` (default 0.10, per EEE
  §11.4). Holds in-memory state: open positions + closed-trade
  ledger; tests cover the state transitions but the wire-up to a
  real execution layer remains post-D6.
* :func:`build_risk_manager` — config → manager. Unknown name raises.
"""

from __future__ import annotations

import abc
import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_DAILY_DRAWDOWN_LIMIT = 0.10        # EEE §11.4 default


@dataclass
class ClosedTrade:
    """A settled trade contributing to daily P&L. ``pnl`` is signed
    USDC (positive = profit, negative = loss)."""

    trade_id: str
    closed_at: datetime
    pnl: float


@dataclass
class OpenPosition:
    """A position whose exit has not yet been recorded."""

    trade_id: str
    opened_at: datetime
    notional_usd: float


class RiskManager(abc.ABC):
    """Abstract portfolio-level breaker.

    Implementations track in-memory state across the trading loop and
    can refuse a per-decision-batch ``check_breaker(now)`` call when a
    portfolio invariant is breached.
    """

    name: str = "risk_manager"                # override in subclasses

    @abc.abstractmethod
    def check_breaker(self, now: datetime) -> Tuple[bool, str]:
        """Return ``(allowed, reason)``. ``allowed=False`` ⇒ caller
        must force all decisions to NO_TRADE for this batch."""
        raise NotImplementedError


class PassThroughRiskManager(RiskManager):
    """Default — always allows. Byte-identical with the pre-D12.X.2
    code path that had no breaker at all."""

    name = "pass_through"

    def check_breaker(self, now: datetime) -> Tuple[bool, str]:
        return True, "pass_through manager — no breakers configured"


class DrawdownBreakerRiskManager(RiskManager):
    """EEE §11.4 daily-drawdown breaker.

    Refuses trading when **settled** P&L on ``now.date()`` (UTC) sums
    below ``-daily_drawdown_limit``. Settled means
    :meth:`close_trade` has been called for the trade — open positions
    do NOT contribute (they are forward-looking). Once tripped for a
    day, the breaker stays tripped for that day; a fresh UTC date
    resets it automatically because the sum filter is by-date.

    State is in-memory only. Persistence / restart-safety is a
    Phase-4 wire-up.
    """

    name = "daily_drawdown"

    def __init__(self,
                 daily_drawdown_limit: float = DEFAULT_DAILY_DRAWDOWN_LIMIT,
                 bankroll_usd: float = 1000.0):
        if not (0.0 < daily_drawdown_limit <= 1.0):
            raise ValueError(
                f"daily_drawdown_limit must be in (0, 1], got "
                f"{daily_drawdown_limit!r}")
        if bankroll_usd <= 0.0:
            raise ValueError(
                f"bankroll_usd must be positive, got {bankroll_usd!r}")
        self.daily_drawdown_limit = float(daily_drawdown_limit)
        self.bankroll_usd = float(bankroll_usd)
        self._open: Dict[str, OpenPosition] = {}
        self._closed: List[ClosedTrade] = []

    # --- state API (called by the trading loop / tests) -------------

    def register_trade(self, trade_id: str, opened_at: datetime,
                       notional_usd: float) -> None:
        """Record an open position. Idempotent: re-registering an
        existing id overwrites (last-write-wins) — useful for replay."""
        self._open[trade_id] = OpenPosition(
            trade_id=trade_id, opened_at=opened_at,
            notional_usd=float(notional_usd))

    def close_trade(self, trade_id: str, closed_at: datetime,
                    pnl: float) -> None:
        """Move a position from open → closed with a signed P&L.
        Closing an unknown id is allowed (the open ledger may have
        been cleared); the P&L still contributes to the day's total."""
        self._open.pop(trade_id, None)
        self._closed.append(ClosedTrade(trade_id=trade_id,
                                         closed_at=closed_at,
                                         pnl=float(pnl)))

    def daily_pnl(self, on_date: date) -> float:
        """Sum of ``pnl`` for trades whose ``closed_at`` falls on
        ``on_date`` (UTC). Open positions do NOT contribute."""
        return sum(t.pnl for t in self._closed
                   if t.closed_at.astimezone(timezone.utc).date()
                       == on_date)

    def daily_drawdown_pct(self, on_date: date) -> float:
        """Daily P&L as a fraction of bankroll. Positive when in
        profit; only the negative side triggers the breaker."""
        return self.daily_pnl(on_date) / self.bankroll_usd

    # --- contract ----------------------------------------------------

    def check_breaker(self, now: datetime) -> Tuple[bool, str]:
        today = now.astimezone(timezone.utc).date()
        dd_pct = self.daily_drawdown_pct(today)
        if dd_pct <= -self.daily_drawdown_limit:
            return False, (
                f"daily drawdown {dd_pct:.4f} ≤ "
                f"-{self.daily_drawdown_limit:.4f} on {today.isoformat()} "
                f"(EEE §11.4 breaker tripped — all decisions forced "
                f"NO_TRADE this batch).")
        return True, (f"daily P&L {dd_pct:+.4f} within "
                      f"±{self.daily_drawdown_limit:.4f} on "
                      f"{today.isoformat()}")


# Registry — extend as fitted risk-management strategies land post-D6.
_REGISTRY: Dict[str, type] = {
    "pass_through":   PassThroughRiskManager,
    "daily_drawdown": DrawdownBreakerRiskManager,
}


def build_risk_manager(
    config: Optional[Dict[str, Any]] = None,
) -> RiskManager:
    """Build a risk manager from the ``inference:`` config block.

    Looks up ``config["risk_manager"]`` (str). Missing / None →
    :class:`PassThroughRiskManager` (today's behaviour). Unknown name
    → loud ValueError.
    """
    cfg = config or {}
    name = cfg.get("risk_manager")
    if name is None:
        return PassThroughRiskManager()
    key = str(name).lower().strip()
    if key not in _REGISTRY:
        raise ValueError(
            f"D12.X.2: unknown risk manager {name!r}. Known: "
            f"{sorted(_REGISTRY)}. Real execution wire-up + state "
            f"persistence are post-D6 (D12.2 acceptance).")
    params = cfg.get("risk_manager_params") or {}
    return _REGISTRY[key](**params)
