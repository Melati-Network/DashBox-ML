"""D12.X.3 — Probability calibration interface (Phase 1.5 plumbing).

`DEVELOPER_DEBT.md` D12.X.3 (split from D12.3). The protocol's
``prob_win = model_prob`` today (EEE §9.1 step 5 — Gaussian m1
straight through). Post-D6 a calibrated classifier (isotonic / Platt /
beta) replaces that pass-through; this module locks the *API contract*
now so Phase 4 swaps the implementation, not the call sites.

Hard rule (D6 + D10): the default
:class:`IdentityCalibrator` is **byte-identical** to today's behaviour.
Setting `inference.calibrator: identity` or omitting the key both
yield the same prob_win the engine emitted before this module landed.

API
---
* :class:`Calibrator` — abstract ``transform(probs) -> probs``.
* :class:`IdentityCalibrator` — returns input unchanged
  (modulo NaN handling).
* :func:`build_calibrator` — config → calibrator. Unknown name
  raises loud.
"""

from __future__ import annotations

import abc
import logging
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


class Calibrator(abc.ABC):
    """Abstract probability calibrator.

    Implementations transform raw ``model_prob`` into calibrated
    probabilities. Must be **pure** (no I/O side effects in
    ``transform``); training / fitting lives outside this class until
    a fitted calibrator family lands post-D6.
    """

    name: str = "calibrator"                  # override in subclasses

    @abc.abstractmethod
    def transform(self, probs: np.ndarray) -> np.ndarray:
        """Map raw probabilities → calibrated. Output must stay in
        [0, 1]; NaN inputs propagate to NaN outputs."""
        raise NotImplementedError


class IdentityCalibrator(Calibrator):
    """Default — passes probabilities through unchanged (clipping to
    [0, 1] for safety; NaN preserved). Byte-identical to today's
    ``prob_win = model_prob`` semantics."""

    name = "identity"

    def transform(self, probs: np.ndarray) -> np.ndarray:
        arr = np.asarray(probs, dtype=float)
        # Clip into [0,1] but preserve NaN.
        out = np.where(np.isnan(arr), np.nan, np.clip(arr, 0.0, 1.0))
        return out


# Registry — extend as fitted calibrator families land post-D6.
_REGISTRY: Dict[str, type] = {
    "identity": IdentityCalibrator,
}


def build_calibrator(config: Optional[Dict[str, Any]] = None) -> Calibrator:
    """Build a calibrator from the ``inference:`` config block.

    Looks up ``config["calibrator"]`` (str). Missing / None → identity
    (today's behaviour). Unknown name → loud ValueError.

    Parameters
    ----------
    config
        The ``inference:`` config dict (or any dict containing a
        ``calibrator`` key). ``None`` is treated as ``{}``.
    """
    cfg = config or {}
    name = cfg.get("calibrator")
    if name is None:
        return IdentityCalibrator()
    key = str(name).lower().strip()
    if key not in _REGISTRY:
        raise ValueError(
            f"D12.X.3: unknown calibrator {name!r}. Known: "
            f"{sorted(_REGISTRY)}. Fitted calibrators (isotonic / "
            f"Platt / beta) are post-D6 (D12.3 acceptance).")
    return _REGISTRY[key]()
