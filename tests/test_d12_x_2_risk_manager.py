"""D12.X.2 — RiskManager skeleton (deterministic).

`DEVELOPER_DEBT.md` D12.X.2. Verifies:
  * abstract base class enforces `check_breaker`;
  * `PassThroughRiskManager` always allows;
  * `DrawdownBreakerRiskManager` state transitions + EEE §11.4
    threshold semantics;
  * factory returns pass-through on missing key (byte-identical
    today);
  * fusion integration — breaker tripped → all size_usd = 0;
  * breakdown records breaker state.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from dashbox_ml.inference.fusion import FusionEngine
from dashbox_ml.inference.risk_manager import (
    DEFAULT_DAILY_DRAWDOWN_LIMIT,
    DrawdownBreakerRiskManager,
    PassThroughRiskManager,
    RiskManager,
    build_risk_manager,
)


def _dt(year=2026, month=5, day=21, hour=12, minute=0):
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


# --- abstract + default ---------------------------------------------

def test_risk_manager_is_abstract():
    with pytest.raises(TypeError):
        RiskManager()                          # type: ignore[abstract]


def test_pass_through_always_allows():
    rm = PassThroughRiskManager()
    allowed, reason = rm.check_breaker(_dt())
    assert allowed is True
    assert "pass_through" in reason


def test_pass_through_name():
    assert PassThroughRiskManager().name == "pass_through"


# --- DrawdownBreakerRiskManager ------------------------------------

def test_default_drawdown_limit_matches_eee_11_4():
    assert DEFAULT_DAILY_DRAWDOWN_LIMIT == 0.10


def test_drawdown_breaker_empty_state_allows():
    rm = DrawdownBreakerRiskManager()
    allowed, _ = rm.check_breaker(_dt())
    assert allowed is True


def test_drawdown_breaker_register_open_position_does_not_trigger():
    """Open positions are forward-looking → should NOT contribute to
    the breaker (only settled trades count)."""
    rm = DrawdownBreakerRiskManager(daily_drawdown_limit=0.10,
                                     bankroll_usd=1000.0)
    rm.register_trade("t1", _dt(), notional_usd=500.0)
    allowed, _ = rm.check_breaker(_dt())
    assert allowed is True
    # daily_pnl is settled-only — no open contribution
    assert rm.daily_pnl(_dt().date()) == 0.0


def test_drawdown_breaker_settled_loss_below_threshold_allows():
    rm = DrawdownBreakerRiskManager(daily_drawdown_limit=0.10,
                                     bankroll_usd=1000.0)
    rm.register_trade("t1", _dt(hour=9), notional_usd=200.0)
    # close at a loss of $50 = 5% of bankroll, within ±10%
    rm.close_trade("t1", _dt(hour=10), pnl=-50.0)
    allowed, reason = rm.check_breaker(_dt(hour=11))
    assert allowed is True, reason
    assert "within" in reason
    assert rm.daily_drawdown_pct(_dt().date()) == pytest.approx(-0.05)


def test_drawdown_breaker_trips_at_exactly_threshold():
    """≤ -limit triggers — i.e. EXACTLY -limit must trip."""
    rm = DrawdownBreakerRiskManager(daily_drawdown_limit=0.10,
                                     bankroll_usd=1000.0)
    rm.close_trade("t1", _dt(hour=10), pnl=-100.0)   # exactly -10%
    allowed, reason = rm.check_breaker(_dt(hour=11))
    assert allowed is False
    assert "tripped" in reason
    assert "-0.1000" in reason


def test_drawdown_breaker_trips_below_threshold():
    rm = DrawdownBreakerRiskManager(daily_drawdown_limit=0.10,
                                     bankroll_usd=1000.0)
    rm.close_trade("t1", _dt(hour=10), pnl=-150.0)   # -15%
    allowed, _ = rm.check_breaker(_dt(hour=11))
    assert allowed is False


def test_drawdown_resets_with_new_utc_date():
    """Yesterday's losses don't trigger today's breaker."""
    rm = DrawdownBreakerRiskManager(daily_drawdown_limit=0.10,
                                     bankroll_usd=1000.0)
    yesterday = _dt(day=20, hour=14)
    rm.close_trade("t1", yesterday, pnl=-500.0)      # -50% yesterday
    # Check today
    today = _dt(day=21, hour=10)
    allowed, _ = rm.check_breaker(today)
    assert allowed is True                            # yesterday's losses don't count


def test_drawdown_close_unknown_trade_id_is_allowed():
    """Closing a trade not in the open ledger still records P&L
    (open-ledger persistence is post-D6)."""
    rm = DrawdownBreakerRiskManager(daily_drawdown_limit=0.10,
                                     bankroll_usd=1000.0)
    rm.close_trade("never_registered", _dt(), pnl=-200.0)
    allowed, _ = rm.check_breaker(_dt())
    assert allowed is False                           # -20% loss applied


def test_drawdown_register_idempotent():
    rm = DrawdownBreakerRiskManager()
    rm.register_trade("t1", _dt(), notional_usd=100.0)
    rm.register_trade("t1", _dt(), notional_usd=200.0)   # overwrite
    assert rm._open["t1"].notional_usd == 200.0


def test_drawdown_rejects_invalid_limits():
    with pytest.raises(ValueError):
        DrawdownBreakerRiskManager(daily_drawdown_limit=0.0)
    with pytest.raises(ValueError):
        DrawdownBreakerRiskManager(daily_drawdown_limit=-0.1)
    with pytest.raises(ValueError):
        DrawdownBreakerRiskManager(daily_drawdown_limit=1.5)
    with pytest.raises(ValueError):
        DrawdownBreakerRiskManager(bankroll_usd=0.0)


# --- factory ---------------------------------------------------------

def test_build_risk_manager_none_returns_pass_through():
    rm = build_risk_manager(None)
    assert isinstance(rm, PassThroughRiskManager)


def test_build_risk_manager_pass_through_explicit():
    rm = build_risk_manager({"risk_manager": "pass_through"})
    assert isinstance(rm, PassThroughRiskManager)


def test_build_risk_manager_daily_drawdown():
    rm = build_risk_manager({"risk_manager": "daily_drawdown"})
    assert isinstance(rm, DrawdownBreakerRiskManager)
    assert rm.daily_drawdown_limit == DEFAULT_DAILY_DRAWDOWN_LIMIT


def test_build_risk_manager_daily_drawdown_with_params():
    rm = build_risk_manager({
        "risk_manager": "daily_drawdown",
        "risk_manager_params": {
            "daily_drawdown_limit": 0.05,
            "bankroll_usd": 5000.0,
        },
    })
    assert isinstance(rm, DrawdownBreakerRiskManager)
    assert rm.daily_drawdown_limit == 0.05
    assert rm.bankroll_usd == 5000.0


def test_build_risk_manager_unknown_raises_loud():
    with pytest.raises(ValueError) as exc:
        build_risk_manager({"risk_manager": "stop_loss"})
    msg = str(exc.value)
    assert "stop_loss" in msg
    assert "D12.X.2" in msg
    assert "D6" in msg


# --- fusion wiring ---------------------------------------------------

def _mk_rows():
    return pd.DataFrame([{
        "timestamp": pd.Timestamp("2026-05-21T00:00:00", tz="UTC"),
        "city": "nyc", "bin": 17.0,
        "pred_m1_temp_regression": 17.5,
        "fc_disagreement": 0.5,
        "mid_price": 0.20, "best_bid": 0.19, "best_ask": 0.21,
        "bid_depth": 10_000.0, "ask_depth": 10_000.0, "spread_pct": 0.02,
        "hours_to_resolve": 4.0,
        "pred_m3_predicted_return_2h": 0.0,
        "pred_m4_prob_positive_prob":  0.80,
        "pred_m5_regime_class":        "fast_reprice",
        "pred_m7_is_impossible_prob":  0.0,
        "pred_m8_return_sign_class":   0.0,
        "label_realized_return_2h":    0.0,
    }])


def test_fusion_default_risk_manager_is_pass_through():
    fe = FusionEngine(config={"inference": {}})
    assert fe.risk_manager.name == "pass_through"


def test_fusion_default_does_not_force_no_trade():
    fe = FusionEngine(config={"inference": {}})
    fe.fuse(_mk_rows())
    bd = fe.get_last_breakdown()
    assert bd["risk_manager"] == "pass_through"
    assert bd["risk_manager_breaker_tripped"] is False


def test_fusion_tripped_breaker_zeroes_all_size_usd():
    """A tripped daily-drawdown breaker forces every row's size to 0."""
    fe = FusionEngine(config={"inference": {
        "risk_manager": "daily_drawdown",
        "risk_manager_params": {
            "daily_drawdown_limit": 0.10,
            "bankroll_usd": 1000.0,
        },
    }})
    # Trip the breaker
    fe.risk_manager.close_trade(
        "loss_t", datetime.now(tz=timezone.utc),
        pnl=-200.0)                                  # -20% > 10%
    out = fe.fuse(_mk_rows())
    bd = fe.get_last_breakdown()
    assert bd["risk_manager"] == "daily_drawdown"
    assert bd["risk_manager_breaker_tripped"] is True
    assert (out["size_usd"] == 0.0).all()


def test_fusion_unknown_risk_manager_refuses():
    with pytest.raises(ValueError):
        FusionEngine(config={"inference": {
            "risk_manager": "magic_breaker"}})


def test_real_config_default_is_null():
    """The real config.yaml ships risk_manager: null."""
    from pathlib import Path
    import yaml
    repo = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load(
        (repo / "config" / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["inference"].get("risk_manager") is None
