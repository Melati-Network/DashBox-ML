"""Decision engine — EEE net-edge / EV / fractional-Kelly (D1+D2 re-spine).

Faithful to the EEE doc §9.1 (per-bin evaluation), §9.2 (decision matrix
output), §11.1 (the Five Guards) and §11.2 (fractional Kelly). This
REPLACES the previous heuristic multiplicative `fusion_score` (which had
no EV meaning, treated cost as a binary filter, and re-injected the
contract's own price via m6/m2 multipliers — fusion methodology finding
2026-05-17, docs/DEVELOPER_DEBT.md D1/D2).

Spine (D1): m1 → price-free `model_prob` → `gross_edge = model_prob -
market_prob`; m3 predicted return, m4 prob_positive, m5 regime as the
confidence gates; m7 is_impossible as a hard block; m6 is_winning only
selects EXTENDED hold; m2 is demoted (unused). Decision (D2): cost-aware
`net_edge` + calibrated `prob_win` vs the doc thresholds, sized by
fractional Kelly.

NOTE (debt): the doc's max_drawdown / daily_drawdown guards and the Kelly
risk-cap need a risk model + portfolio state — no such model exists in
the zoo and the label is forward-looking (leakage), so those terms are
SKIPPED here (documented in DEVELOPER_DEBT.md), never faked from labels.
"""

import logging
from datetime import datetime, timezone
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

from dashbox_ml.inference.calibration import Calibrator, build_calibrator
from dashbox_ml.inference.risk_manager import (
    RiskManager,
    build_risk_manager,
)
from dashbox_ml.training.risk_model import (
    RiskModel,
    build_risk_model,
    kelly_cap_from_max_dd,
)
from dashbox_ml.utils.cost_model import resolve_rates, round_trip_fee

logger = logging.getLogger(__name__)


class PlaceholderThresholdError(RuntimeError):
    """D20.G.2 — raised when `inference.strict_thresholds` is True but
    `inference.min_net_return_calibrated` is False (the threshold is
    still the D14 #5 / Phase 4 placeholder).

    `DEVELOPER_DEBT.md` D14 #5 + D20.G.2; `D20_PROTOCOL.md` §0 rule 1
    (*no hyperparameter tuning on day-30 data; no calibrated number
    until D6*).
    """


class FusionEngine:
    """Per-(timestamp,city,bin) EV decision per EEE §9.1."""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        inf = self.config.get("inference", {})
        risk = self.config.get("risk", {})
        # Thresholds — defaults match the EEE doc; config overrides.
        self.min_net_edge = float(inf.get("min_net_edge", 0.12))          # §11.1 Edge Guard (min)
        self.prob_pos_min = float(inf.get("prob_positive_min", 0.65))     # §11.1 Confidence
        self.regime_allowed = set(inf.get(
            "regime_allowed", ["fast_reprice", "slow_reprice"]))          # §9.1 step 7
        self.max_spread_pct = float(inf.get("max_spread_pct",
                                            risk.get("max_spread_pct", 0.15)))
        self.min_bid_depth = float(inf.get("min_bid_depth", 100))         # §11.1 Liquidity
        self.min_ask_depth = float(inf.get("min_ask_depth", 100))
        self.slippage_max = float(inf.get("slippage_max", 0.05))          # §9.1 step 7
        self.is_impossible_block = float(inf.get("is_impossible_block", 0.90))  # §11.3 Hermes
        self.return_conflict_hi = float(inf.get("return_conflict_hi", 0.15))    # doc l.762
        self.min_hours_to_resolve = float(inf.get("min_hours_to_resolve", 2.0)) # §11.1 Time
        # D14: gas ≈ 0 on the sponsored proxy/email flow (was 0.01).
        self.gas_cost = float(inf.get("gas_cost", 0.0))                   # §9.1 step 4
        self.nominal_order_usd = float(inf.get("nominal_order_usd", 100.0))
        # D14 venue cost model (price-point) — IDENTICAL stack in backtest.
        self.fee_rate, self.maker_rebate = resolve_rates(inf)
        self.entry_is_taker = bool(inf.get("entry_is_taker", True))
        self.exit_is_maker = bool(inf.get("exit_is_maker", True))
        self.count_maker_rebate = bool(inf.get("count_maker_rebate", False))
        # D13.5: gate is in RETURN space. This number is a PLACEHOLDER
        # (the EEE doc's 12% reinterpreted as a return) — NOT calibrated;
        # real value deferred to D14#5 / post-D6 (DEVELOPER_DEBT D13.5).
        self.min_net_return = float(inf.get("min_net_return", 0.12))
        # D20.G.2 placeholder-threshold tripwire — operator must explicitly
        # acknowledge the threshold is calibrated before relying on it for
        # anything other than DIAGNOSTIC output (D14 #5, D20 §0 rule 1).
        # Default False = today's state (uncalibrated PLACEHOLDER); a one-
        # time loud WARN is emitted below to surface the state. With
        # `strict_thresholds: true` the engine REFUSES to run with a
        # placeholder (use for the live-trade path post-D6). Behaviour
        # otherwise byte-identical (the threshold value itself is unchanged).
        self.min_net_return_calibrated = bool(
            inf.get("min_net_return_calibrated", False))
        self.strict_thresholds = bool(inf.get("strict_thresholds", False))
        if not self.min_net_return_calibrated:
            logger.warning(
                "D20.G.2: inference.min_net_return=%.4f is a PLACEHOLDER "
                "(NOT calibrated; D14 #5 / D20 §0 rule 1). Any number "
                "emitted while this is True is DIAGNOSTIC ONLY — NOT "
                "PERFORMANCE (D10). Set inference.min_net_return_calibrated="
                "true ONLY after the D6 / Phase 4 calibration lands.",
                self.min_net_return)
        # D5: inference-side circularity guard (covers the
        # regression→norm.cdf→model_prob path the training binary guard
        # cannot see). flag+record by default; opt-in hard suppression.
        self.market_corr_warn = float(inf.get("market_corr_warn", 0.90))
        self.suppress_on_market_corr = bool(
            inf.get("suppress_on_market_corr", False))
        self.kelly_fraction = float(inf.get("kelly_fraction", 0.25))      # §11.2
        self.kelly_cap = float(inf.get("kelly_cap", 0.10))
        self.bankroll_usd = float(inf.get("bankroll_usd", 1000.0))
        self.default_hold_hours = float(inf.get("time_boxed_hours", 2.0))
        self.extended_hold = bool(inf.get("allow_extended_hold", False))
        self.extended_win_thr = float(inf.get("extended_hold_threshold", 0.85))
        self.extended_max_hours = float(inf.get("extended_hold_max_hours", 8.0))
        self.sigma_proxy = inf.get("sigma_proxy", "fc_disagreement_plus_half")
        # D13.X.5.1 — forecast-window knob (Phase 1.5 plumbing). When set
        # to a positive integer, fusion restricts scoring to bins within
        # ±k of the m1 forecast peak. Default `None` ⇒ disabled (decision
        # set unchanged → byte-identical with today). The DECISION whether
        # to use this knob is post-D6 (D13.1); only the plumbing lands now.
        _k = inf.get("forecast_window_k", None)
        self.forecast_window_k: Optional[int] = (
            int(_k) if _k is not None else None)
        # D12.X.3 — probability calibration interface (Phase 1.5
        # plumbing). Default `IdentityCalibrator` ⇒ byte-identical
        # with today's prob_win = model_prob (EEE §9.1 step 5). Phase 4
        # swaps the implementation; nothing in the call sites changes.
        self.calibrator: Calibrator = build_calibrator(inf)
        # D12.X.1 — risk-model interface (Phase 1.5 plumbing). Default
        # ``None`` ⇒ Kelly cap stays the scalar ``self.kelly_cap``
        # (today's behaviour). When a model is configured, the cap
        # becomes per-row ``KELLY_CAP_NUMERATOR / max_dd`` (EEE §11.2),
        # falling back to ``kelly_cap`` on NaN / non-positive
        # predictions so pathological output cannot inflate sizing.
        self.risk_model: Optional[RiskModel] = build_risk_model(inf)
        # D12.X.2 — portfolio-level circuit breaker. Default
        # `PassThroughRiskManager` ⇒ always allows (byte-identical
        # with today). When `daily_drawdown` is configured the
        # caller's trading loop must call `register_trade` /
        # `close_trade` so the breaker has real P&L to evaluate.
        self.risk_manager: RiskManager = build_risk_manager(inf)
        # D12.X.5 — m3 magnitude sizing plumbing. Default 0.0 = today
        # (m3 stays a sign-veto via g_conflict only). When > 0 the
        # fractional Kelly is scaled by (1 + weight × |pred_m3|),
        # capped via the existing Kelly-cap path.
        self.m3_magnitude_weight = float(
            inf.get("m3_magnitude_weight", 0.0))
        if self.m3_magnitude_weight < 0.0:
            raise ValueError(
                f"m3_magnitude_weight must be ≥ 0, got "
                f"{self.m3_magnitude_weight!r}")
        self._last_breakdown: Dict = {}

    # ---- helpers ---------------------------------------------------- #
    def _col(self, df: pd.DataFrame, name: str, default: float) -> pd.Series:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce")
        return pd.Series(default, index=df.index, dtype=float)

    @staticmethod
    def _get_sigma(df: pd.DataFrame, sigma_proxy: str) -> pd.Series:
        if sigma_proxy == "fc_disagreement_plus_half":
            return df.get("fc_disagreement", pd.Series(0.5, index=df.index)).fillna(0.5) + 0.5
        return pd.Series(1.0, index=df.index)

    def _apply_m1_signal(self, df: pd.DataFrame) -> pd.DataFrame:
        """§9.1 step 1-3: price-free model_prob from m1, then gross_edge."""
        df["pred_sigma"] = self._get_sigma(df, self.sigma_proxy)
        df["z_score"] = ((df["pred_m1_temp_regression"] - df["bin"])
                         / df["pred_sigma"].clip(lower=0.1))
        # D12.X.3 — apply the probability calibrator. Default
        # IdentityCalibrator means today's pass-through (byte-identical).
        raw_prob = norm.cdf(df["z_score"])
        df["model_prob"] = self.calibrator.transform(np.asarray(raw_prob))
        df["market_prob"] = pd.to_numeric(df["mid_price"], errors="coerce")
        df["gross_edge"] = df["model_prob"] - df["market_prob"]
        return df

    # ---- core ------------------------------------------------------- #
    def fuse(self, df: pd.DataFrame) -> pd.DataFrame:
        # D20.G.2: hard refuse when strict mode is on AND the threshold
        # is still the placeholder. Belt-and-braces vs the __init__ WARN.
        if self.strict_thresholds and not self.min_net_return_calibrated:
            raise PlaceholderThresholdError(
                f"inference.strict_thresholds=true but "
                f"min_net_return={self.min_net_return:.4f} is the "
                f"D14 #5 PLACEHOLDER (min_net_return_calibrated=false). "
                f"Refusing to run — calibrate post-D6 first, or unset "
                f"strict_thresholds for DIAGNOSTIC runs (D20 §0 rule 1).")
        df = df.copy()
        n = len(df)
        bd: Dict = {"total_rows": n}

        if "pred_m1_temp_regression" not in df.columns:
            logger.warning("M1 prediction absent — no model_prob, no trades.")
            df["model_prob"] = np.nan
            df["market_prob"] = pd.to_numeric(df.get("mid_price", 0.5),
                                              errors="coerce")
            df["gross_edge"] = np.nan
        else:
            df = self._apply_m1_signal(df)

        # §9.1 step 4: cost-adjusted net edge
        bb = self._col(df, "best_bid", np.nan)
        ba = self._col(df, "best_ask", np.nan)
        mid = df["market_prob"].replace(0, np.nan)
        df["spread_pct"] = ((ba - bb) / mid).clip(lower=0)
        ask_depth = self._col(df, "ask_depth", 0.0)
        bid_depth = self._col(df, "bid_depth", 0.0)
        df["slippage_estimate"] = ((self.nominal_order_usd
                                    / ask_depth.clip(lower=1.0)) * 0.5)
        # D14: trading fee in PRICE-POINT space (feeRate*p*(1-p), taker
        # entry / maker exit), NOT feeRate*(1-p). entry≈best_ask,
        # exit≈best_bid. Same cost_model used by the backtest engine.
        fee_e, fee_x = round_trip_fee(
            ba, bb, self.fee_rate,
            entry_is_taker=self.entry_is_taker,
            exit_is_maker=self.exit_is_maker,
            maker_rebate=self.maker_rebate,
            count_maker_rebate=self.count_maker_rebate)
        df["fee_entry"], df["fee_exit"] = fee_e, fee_x
        # NOTE (D14 follow-up): spread_pct here is (ask-bid)/mid (a ratio),
        # while gross_edge/fee are price-point — a pre-existing unit mix
        # left intentionally untouched (out of D13.5/D14-fee scope; tracked
        # in D14). Only the fee term is corrected here.
        df["net_edge"] = (df["gross_edge"] - df["spread_pct"]
                          - self.gas_cost - df["slippage_estimate"]
                          - df["fee_entry"] - df["fee_exit"])
        # D13.5: the DECISION GATE is evaluated in RETURN space.
        df["net_return"] = df["net_edge"] / ba.replace(0, np.nan)

        # §9.1 step 5: prob_win + EV
        df["prob_win"] = np.where(df["gross_edge"] > 0,
                                  df["model_prob"], 1 - df["model_prob"])
        df["ev"] = (df["prob_win"] * (1 - df["market_prob"])
                    - (1 - df["prob_win"]) * df["market_prob"])

        # gate signals from the re-spined model zoo (D1)
        prob_pos = self._col(df, "pred_m4_prob_positive_prob", 0.0)
        is_imp = self._col(df, "pred_m7_is_impossible_prob", 0.0)
        is_win = self._col(df, "pred_m6_is_winning_prob", 0.0)
        pred_ret = self._col(df, "pred_m3_return_2h", np.nan)
        ret_sign = self._col(df, "pred_m8_return_sign_class", 0.0)
        hours_res = self._col(df, "hours_to_resolve", np.nan)
        regime = (df["pred_m5_regime_class"].astype(str)
                  if "pred_m5_regime_class" in df.columns
                  else pd.Series("", index=df.index))
        df["predicted_return_2h"] = pred_ret
        df["prob_positive"] = prob_pos
        df["regime"] = regime
        df["is_winning"] = is_win
        df["is_impossible"] = is_imp

        # §11.1 Five Guards + §9.1 step 7 (each counted independently)
        g_dir = df["gross_edge"] > 0                                  # must be underpriced
        g_edge = df["net_return"] >= self.min_net_return              # Edge Guard (D13.5 return space)
        g_conf = (prob_pos > self.prob_pos_min) & (regime != "reverse")  # Confidence Guard
        g_regime = regime.isin(self.regime_allowed)                   # §9.1 step 7
        g_liq = ((bid_depth > self.min_bid_depth)
                 & (ask_depth > self.min_ask_depth)
                 & (df["spread_pct"] < self.max_spread_pct))          # Liquidity Guard
        g_slip = df["slippage_estimate"] < self.slippage_max
        g_time = hours_res > self.min_hours_to_resolve                # Time Guard
        g_imp = is_imp <= self.is_impossible_block                    # Hermes block
        # doc l.762: magnitude says strongly up but sign model says down
        g_conflict = ~((pred_ret > self.return_conflict_hi) & (ret_sign == -1))
        # D13.X.5.1 — forecast-window knob (default disabled → all True)
        if self.forecast_window_k is None:
            g_window = pd.Series(True, index=df.index)
        else:
            _peak = pd.to_numeric(
                df.get("pred_m1_temp_regression", np.nan), errors="coerce")
            _bin = pd.to_numeric(df["bin"], errors="coerce")
            # Within ±k of forecast peak. NaN forecast ⇒ no narrowing
            # (fail-safe: don't drop rows when the knob can't apply).
            dist = (_bin - _peak).abs()
            g_window = dist.isna() | (dist <= float(self.forecast_window_k))

        tradeable = (g_dir & g_edge & g_conf & g_regime & g_liq
                     & g_slip & g_time & g_imp & g_conflict & g_window)

        # §11.2 fractional Kelly. D12.X.1: per-row cap from RiskModel
        # when configured; otherwise the scalar ``kelly_cap`` (today).
        pw = df["prob_win"].clip(1e-6, 1 - 1e-6)
        b = (df["net_edge"] / (1 - pw)).replace([np.inf, -np.inf], np.nan)
        kelly = (pw * b - (1 - pw)) / b
        # D12.X.5 — optional m3 magnitude scaling (default 0.0 = no
        # effect → byte-identical with today). NaN m3 ⇒ scale = 1.0
        # (fail-safe), so a missing prediction never inflates sizing.
        if self.m3_magnitude_weight > 0.0:
            m3_abs = pd.to_numeric(pred_ret, errors="coerce").abs()
            m3_scale = (1.0 + self.m3_magnitude_weight
                        * m3_abs.fillna(0.0).clip(lower=0.0, upper=1.0))
        else:
            m3_scale = pd.Series(1.0, index=df.index)
        scaled_kelly_fraction = (kelly * self.kelly_fraction * m3_scale)
        if self.risk_model is not None:
            max_dd = self.risk_model.predict_max_dd(df)
            cap = kelly_cap_from_max_dd(max_dd, default_cap=self.kelly_cap)
            size_frac = scaled_kelly_fraction.clip(lower=0.0, upper=cap)
        else:
            size_frac = scaled_kelly_fraction.clip(
                lower=0.0, upper=self.kelly_cap)
        kelly_ok = kelly > 0                                          # §11.2 kelly<=0 → no trade
        tradeable = tradeable & kelly_ok

        # D5: circularity guard at INFERENCE — does the live model_prob
        # (m1 regression → norm.cdf) just track the market price? If so
        # there is no independent edge (EEE doc 785-797). The training
        # #3 guard only covers BINARY models; this covers the m1 path
        # fusion actually uses, on the live decision set.
        _mp = pd.to_numeric(df["model_prob"], errors="coerce")
        _mk = pd.to_numeric(df["market_prob"], errors="coerce")
        _m = _mp.notna() & _mk.notna()
        corr = (float(_mp[_m].corr(_mk[_m]))
                if int(_m.sum()) >= 3 else float("nan"))
        bd["model_vs_market_corr"] = corr
        bd["market_corr_warn"] = self.market_corr_warn
        _hot = (not np.isnan(corr)) and abs(corr) >= self.market_corr_warn
        if _hot:
            logger.warning(
                f"D5: |corr(model_prob, market_prob)| = {corr:.3f} >= "
                f"{self.market_corr_warn} on the live decision set — "
                f"model_prob largely TRACKS THE PRICE, little independent "
                f"edge (DEVELOPER_DEBT.md D5).")
            if self.suppress_on_market_corr:
                logger.warning(
                    "D5: suppress_on_market_corr=true → all signals "
                    "forced NO_TRADE this run.")
                tradeable = pd.Series(False, index=df.index)
        bd["market_corr_suppressed"] = bool(
            _hot and self.suppress_on_market_corr)

        # D12.X.2 — portfolio-level breaker check (default
        # PassThroughRiskManager ⇒ always allows). When tripped, all
        # decisions this batch become NO_TRADE — EEE §11.4 semantics.
        now = datetime.now(tz=timezone.utc)
        breaker_allowed, breaker_reason = self.risk_manager.check_breaker(now)
        if not breaker_allowed:
            logger.warning(
                "D12.X.2: risk_manager breaker tripped — forcing all "
                "decisions NO_TRADE. Reason: %s", breaker_reason)
            tradeable = pd.Series(False, index=df.index)
        bd["risk_manager"] = self.risk_manager.name
        bd["risk_manager_breaker_tripped"] = bool(not breaker_allowed)

        df["size_usd"] = np.where(tradeable,
                                  size_frac * self.bankroll_usd, 0.0)

        # EXTENDED vs TIME_BOXED (§9.1 step 7 / §11.3)
        ext = (tradeable & self.extended_hold
               & (is_win > self.extended_win_thr) & (hours_res > 6))
        df["strategy"] = np.where(ext, "EXTENDED_HOLD", "TIME_BOXED")
        df["hold_hours"] = np.where(
            ext, np.minimum(self.extended_max_hours, hours_res.fillna(0)),
            self.default_hold_hours)
        df["signal"] = np.where(tradeable, "BUY_YES", "NO_TRADE")

        # §9.2 execution columns
        df["entry_price"] = ba
        df["exit_price"] = bb
        df["stop_loss"] = df["entry_price"] * 0.85                    # §11.3 Hard Stop
        df["trailing_stop"] = np.where(ext, 0.15, np.nan)             # §11.3

        # breakdown (guard funnel — independent counts)
        bd["gross_edge_gt0"] = int(g_dir.sum())
        bd["fail_edge_guard"] = int((~g_edge).sum())
        bd["fail_confidence_guard"] = int((~g_conf).sum())
        bd["fail_regime_gate"] = int((~g_regime).sum())
        bd["fail_liquidity_guard"] = int((~g_liq).sum())
        bd["fail_slippage"] = int((~g_slip).sum())
        bd["fail_time_guard"] = int((~g_time).sum())
        bd["blocked_is_impossible"] = int((~g_imp).sum())
        bd["fail_return_conflict"] = int((~g_conflict).sum())
        bd["fail_kelly_nonpositive"] = int((~kelly_ok).sum())
        bd["fail_forecast_window"] = int((~g_window).sum())
        bd["forecast_window_k"] = self.forecast_window_k
        bd["calibrator"] = self.calibrator.name
        bd["risk_model"] = (self.risk_model.name if self.risk_model
                            is not None else None)
        bd["m3_magnitude_weight"] = self.m3_magnitude_weight
        bd["final_buy_yes"] = int((df["signal"] == "BUY_YES").sum())
        bd["final_no_trade"] = int(n - bd["final_buy_yes"])
        bd["min_net_edge"] = self.min_net_edge
        bd["min_net_return"] = self.min_net_return        # D13.5 gate (placeholder)
        # D20.G.2: record calibration state so any consumer of the
        # signal_breakdown (audit logs, weekly review, day-30 report)
        # can tell at a glance whether the threshold is trustworthy.
        bd["min_net_return_calibrated"] = self.min_net_return_calibrated
        if not self.min_net_return_calibrated:
            bd["placeholder_warning"] = (
                "DIAGNOSTIC ONLY — min_net_return is the D14 #5 / Phase "
                "4 PLACEHOLDER; do NOT report counts/PnL as performance "
                "(D10 / D20 §0 rule 1).")
        self._last_breakdown = bd
        self._log_breakdown(bd)
        return df

    def _log_breakdown(self, bd: Dict) -> None:
        for line in [
            "Signal Breakdown (EEE net-edge / Kelly):",
            f"  Total rows evaluated:        {bd['total_rows']:,}",
            f"  gross_edge > 0 (underpriced):{bd['gross_edge_gt0']:,}",
            f"  fail Edge Guard (net_edge):  {bd['fail_edge_guard']:,}",
            f"  fail Confidence Guard:       {bd['fail_confidence_guard']:,}",
            f"  fail Regime gate:            {bd['fail_regime_gate']:,}",
            f"  fail Liquidity Guard:        {bd['fail_liquidity_guard']:,}",
            f"  fail slippage / time:        {bd['fail_slippage']:,} / {bd['fail_time_guard']:,}",
            f"  blocked is_impossible:       {bd['blocked_is_impossible']:,}",
            f"  fail return-sign conflict:   {bd['fail_return_conflict']:,}",
            f"  Kelly <= 0 (no edge):        {bd['fail_kelly_nonpositive']:,}",
            f"  >>> Final BUY_YES:           {bd['final_buy_yes']:,}",
            f"      Final NO_TRADE:          {bd['final_no_trade']:,}",
            f"  D5 corr(model_prob,market): {bd.get('model_vs_market_corr')} "
            f"(warn>={bd.get('market_corr_warn')}, "
            f"suppressed={bd.get('market_corr_suppressed')})",
        ]:
            logger.info(line)

    def generate_decisions(self, df: pd.DataFrame) -> pd.DataFrame:
        """BUY_YES rows with the §9.2 schema + columns the backtest needs."""
        df = self.fuse(df)
        out = df[df["signal"] == "BUY_YES"].copy()

        schema = [  # EEE §9.2
            "timestamp", "city", "bin", "market_prob", "model_prob",
            "gross_edge", "net_edge", "predicted_return_2h", "prob_positive",
            "regime", "is_winning", "is_impossible", "ev", "prob_win",
            "signal", "strategy", "size_usd", "hold_hours",
            "entry_price", "exit_price", "stop_loss", "trailing_stop",
        ]
        # columns the backtest engine consumes (engine.py:48-51,66,76,106)
        bt_needed = [
            "best_bid", "best_ask", "bid_depth", "ask_depth", "spread_pct",
            "label_realized_return_2h", "pred_m7_is_impossible_prob",
            "net_return", "fee_entry", "fee_exit",   # D14: backtest parity
        ]
        pred_cols = [c for c in df.columns if c.startswith("pred_")]
        cols = schema + [c for c in bt_needed if c not in schema] + pred_cols
        for c in cols:
            if c not in out.columns:
                out[c] = np.nan
        # de-dup preserving order
        seen, ordered = set(), []
        for c in cols:
            if c not in seen:
                seen.add(c)
                ordered.append(c)
        return out[ordered]

    def get_last_breakdown(self) -> Dict:
        return getattr(self, "_last_breakdown", {})
