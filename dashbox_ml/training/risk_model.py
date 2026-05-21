"""D12.X.1 — `max_drawdown_2h` risk-model interface (Phase 1.5 plumbing).

`DEVELOPER_DEBT.md` D12.X.1 (split from D12.1). The EEE doc §11.2 Kelly
sizing uses ``risk_cap = 0.05 / max_dd`` (a per-row cap derived from a
forward-looking max-drawdown prediction). No such model exists today
and the label is forward-looking (leakage); D12.1 stayed open. This
module locks the *API contract* now so Phase 4 swaps in a trained
risk model without touching call sites.

Hard rule (D6 + D10): the default :class:`ConstantRiskModel` returns
``max_dd = 0.5`` per row ⇒ ``risk_cap = 0.05 / 0.5 = 0.10``, matching
the fixed ``kelly_cap = 0.10`` `fusion.py` uses today. Therefore
turning on the risk-model pathway with the **default** model produces
**byte-identical** Kelly sizing.

API
---
* :class:`RiskModel` — abstract ``predict_max_dd(features) -> Series``.
* :class:`ConstantRiskModel` — returns a constant max-dd per row.
* :func:`build_risk_model` — config → risk model. Unknown name raises.
"""

from __future__ import annotations

import abc
import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Numerator of the EEE §11.2 Kelly cap formula `risk_cap = 0.05 / max_dd`.
# Pinned here so callers cannot drift from the protocol number silently.
KELLY_CAP_NUMERATOR = 0.05


class RiskModel(abc.ABC):
    """Abstract forward-looking risk-of-drawdown estimator.

    Returns one ``max_dd`` value per row of ``features``. ``risk_cap``
    is then derived by the caller as ``KELLY_CAP_NUMERATOR / max_dd``
    (clipped to a safe upper bound to avoid runaway sizing on tiny
    predicted drawdowns).
    """

    name: str = "risk_model"                  # override in subclasses

    @abc.abstractmethod
    def predict_max_dd(self, features: pd.DataFrame) -> pd.Series:
        """One predicted max-drawdown per row (positive number; e.g.
        0.10 = 10% drawdown). NaN ⇒ caller falls back to scalar
        kelly_cap (the today-safe behaviour).
        """
        raise NotImplementedError


class ConstantRiskModel(RiskModel):
    """Default — emits a fixed ``max_dd`` per row.

    With the default ``max_dd_value = 0.5``, ``risk_cap = 0.05 / 0.5
    = 0.10`` — exactly the hardcoded ``kelly_cap = 0.10`` the engine
    uses today. So enabling this risk model with default settings is
    byte-identical.
    """

    name = "constant"

    def __init__(self, max_dd_value: float = 0.5):
        if not np.isfinite(max_dd_value) or max_dd_value <= 0.0:
            raise ValueError(
                f"ConstantRiskModel: max_dd_value must be positive, "
                f"got {max_dd_value!r}")
        self.max_dd_value = float(max_dd_value)

    def predict_max_dd(self, features: pd.DataFrame) -> pd.Series:
        return pd.Series(self.max_dd_value, index=features.index,
                         dtype=float)


# Registry — extend as fitted risk-model families land post-D6.
_REGISTRY: Dict[str, type] = {
    "constant": ConstantRiskModel,
}


def build_risk_model(
    config: Optional[Dict[str, Any]] = None,
) -> Optional[RiskModel]:
    """Build a risk model from the ``inference:`` config block.

    Looks up ``config["risk_model"]`` (str). Missing / None →
    ``None`` (caller keeps the legacy scalar ``kelly_cap`` path — today's
    behaviour). Unknown name → loud ValueError.

    Parameters
    ----------
    config
        The ``inference:`` config dict. ``None`` ⇒ ``{}``.

    Returns
    -------
    RiskModel or None
        ``None`` means the caller should use the scalar
        ``kelly_cap`` path — that is the safe today-default.
    """
    cfg = config or {}
    name = cfg.get("risk_model")
    if name is None:
        return None                            # today's path
    key = str(name).lower().strip()
    if key not in _REGISTRY:
        raise ValueError(
            f"D12.X.1: unknown risk model {name!r}. Known: "
            f"{sorted(_REGISTRY)}. Fitted max_dd models are post-D6 "
            f"(D12.1 acceptance).")
    params = cfg.get("risk_model_params") or {}
    return _REGISTRY[key](**params)


def kelly_cap_from_max_dd(
    max_dd: pd.Series, default_cap: float,
    *, upper_clip: float = 1.0,
) -> pd.Series:
    """Convert a per-row max-dd prediction to a per-row Kelly cap.

    ``risk_cap = KELLY_CAP_NUMERATOR / max_dd`` (EEE §11.2), clipped to
    ``[0, upper_clip]``. NaN or non-positive ``max_dd`` ⇒ fall back to
    the scalar ``default_cap`` (today's hardcoded ``kelly_cap``) so a
    pathological prediction can never inflate position sizing.
    """
    arr = pd.to_numeric(max_dd, errors="coerce")
    safe = arr.where(arr > 0.0)
    caps = (KELLY_CAP_NUMERATOR / safe).clip(lower=0.0, upper=upper_clip)
    return caps.fillna(default_cap)
