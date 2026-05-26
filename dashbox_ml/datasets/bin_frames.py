"""D30 — per-city bin reference frame fitter.

DEVELOPER_DEBT.md D30. The codebase has historically assumed `bin` is
always Celsius-scaled, but a 51-city audit (2026-05-23) revealed:

* **11 US cities** (atlanta, austin, chicago, dallas, denver, houston,
  los-angeles, miami, nyc, san-francisco, seattle) use a
  **Fahrenheit-scale** `bin` column (NYC range 41-114, Miami 67-100).
* **39 cities** use Celsius (London 0-30, Tokyo 14-28, Seoul, Mexico-City,
  Jeddah, Helsinki, Qingdao, Taipei, Amsterdam, …).
* **1 city** (lagos) has no resolutions yet (D17 collector-stale).
* The empirical median-residual tolerance is set to ``12 °C`` (see
  ``_MEDIAN_RESIDUAL_TOL``) per the 2026-05-24 domain confirmation
  that all non-US cities use Celsius markets — the small-sample
  +2-7 °C biases observed in the initial audit are forecast-vs-
  station noise / bin-label offsets, not unit mismatches. The
  ``mixed`` cohort mechanism is retained as a safety net (cities
  with future median-residual > 12 °C under both hypotheses are
  routed to **D31** automatically), but is empty for the current
  dataset.

Bin layout pattern (2026-05-24 domain insight)
-----------------------------------------------
The two unit cohorts use **different bin schemes**:

* **US Fahrenheit cities — paired labelling, step-2 in labels.**
  Per domain confirmation (rifo.piuter, 2026-05-24): each bin label
  represents a *pair* of consecutive integer °F readings (e.g. bin
  ``50`` ⇔ ``50–51°F``, bin ``52`` ⇔ ``52–53°F``, bin ``64`` ⇔
  ``64–65°F``). Effective bin width ≈ 1 °F; bin labels typically step
  by 2 and skip the odd integers. NYC's ``bin_tokens`` empirically
  shows this with occasional sub-spec exceptions in the cold-extreme
  low range (``[41..44, 46, 48, 50, …]``) and a few odd fillers in
  the high range (``65, 79, 85``). The full per-market spec is
  outside the scope of D30; for any forensics see D30.Step2 (D6-gated).
* **Non-US Celsius cities — simple integer rounding, no windowing.**
  Per the same 2026-05-24 confirmation: bin = nearest-integer °C
  of the resolution-time station reading; *no* 2 °C-wide or pair
  scheme. The ``+2-3 °C`` median residuals observed for helsinki /
  jeddah / qingdao / amsterdam on the initial small-sample audit are
  **forecast-vs-station noise + small-n bias**, NOT a layout signature.
  That is why ``_MEDIAN_RESIDUAL_TOL`` was set to ``12.0 °C`` — wider
  than any plausible rounding/noise margin, narrower than the C↔F gap.
* **Operational consequence (unchanged from the prior note):** the
  **OLS fit** ``a*bin + b`` learns the empirical mapping from
  ``(actual_temp_c, winning_bin)`` pairs and absorbs whatever the
  exact spec is per ``(city, market_type)``. ``predict_celsius`` is
  therefore correct by construction regardless of the precise
  Fahrenheit pair semantics; the classifier's tolerance only needs to
  cover the small-n median offset.

Pre-D27 m1 trained globally on Celsius (`label_actual_temp_c` =
`resolved_actual_temp_c` from the resolutions table) but FusionEngine
compared its Celsius prediction against the raw `bin` column in
inference, producing `z ≈ −50` and silent NO_TRADE on every US-city
signal.

This module fits the **canonical Celsius mapping**
`bin_celsius_center = a * bin + b` per `(city, market_type)` from the
`(winning_bin, actual_temp_c)` pairs in the resolutions table. The
fitted parameters are persisted to `config/bin_frames.json` and used by:

1. **D30.Step1 (this module):** explicit per-city bin → Celsius mapping
   that any future global-frame architecture can consume.
2. **D31 cohort detection:** cities whose fit residual or coefficients
   fall outside the clean-Celsius / clean-Fahrenheit envelopes are
   classified `mixed` and routed to D31's data-forensics process.

The fitter is **pure**: no I/O, no SQLite access, no JSON serialisation.
Inputs are `pandas.DataFrame` of resolutions rows; outputs are dataclass
results. The CLI (`scripts/build_bin_frames.py`) handles the read/write.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

# Minimum non-degenerate (winning_bin, actual_temp_c) pairs required to
# fit a stable per-market frame. Below this, the fit is unstable / one
# point gives a 0-DOF line; we return a degenerate result and the caller
# must fall back to the identity frame.
MIN_SAMPLES = 3

# Classification thresholds. We classify by **median residual under
# the candidate unit hypothesis** rather than by OLS coefficients
# directly: with only 3-8 resolutions per (city, market_type) in the
# current dataset, OLS slopes are too jumpy to be reliable bucket
# selectors. The median residual test is:
#
#   * Celsius hypothesis:    actual_temp_c ≈ winning_bin (a=1, b=0)
#     residual = actual_temp_c - winning_bin; |median| ≤ TOL → clean_celsius
#   * Fahrenheit hypothesis: actual_temp_c ≈ (winning_bin - 32) / 1.8
#     residual = actual_temp_c - (winning_bin - 32)/1.8;
#     |median| ≤ TOL → clean_fahrenheit
#
# We do **not** gate on IQR — chicago HIGH shows median F-residual of
# −0.17 °C with IQR 12.25 °C (forecast-vs-realised-temp noise, NOT a
# unit signal). The median test is the bug-resistant detector; the
# residual_std and IQR fields are kept for diagnostics only. If both
# hypotheses pass simultaneously (would require degenerate inputs that
# satisfy both linear identities — only achievable when actual_temp_c ≈
# (winning_bin−32)/1.8 ≈ winning_bin, i.e. all temps near −40), Celsius
# wins (the canonical FusionEngine frame).
#
# OLS (a, b) is still computed and stored — it is the *operational*
# mapping that downstream code uses (`bin_celsius_center = a*bin + b`).
# Classification only decides which D30 cohort the city belongs to.
#
# `_MEDIAN_RESIDUAL_TOL = 12.0 °C` (2026-05-24): domain confirmation
# that all non-US Polymarket weather markets use Celsius bins. The
# 2-7 °C systematic offsets seen on the initial small-sample audit
# (helsinki, jeddah, mexico-city, qingdao, seoul, taipei, tokyo LOW)
# are forecast-vs-airport-station noise + bin-label offsets, not unit
# mismatches. 12 °C is wider than any observed Celsius-market bias yet
# still narrower than the 32 °C C↔F intercept gap, so the F detector
# remains intact (US cities have |median_celsius_residual| ≈ 50 °C).
_MEDIAN_RESIDUAL_TOL = 12.0     # °C; see 2026-05-24 calibration comment above
_CLEAN_FAHRENHEIT_SLOPE = 1.0 / 1.8     # 0.5555...
_CLEAN_FAHRENHEIT_INTERCEPT = -32.0 / 1.8   # -17.777...

# D34 (2026-05-26): the 11 US cities Polymarket runs in Fahrenheit. The
# upstream collector (C31, dashbox 2026-05-24) now stores BOTH `winning_bin`
# AND `actual_temp_c` in Fahrenheit for these cities — the `_c` column
# suffix is a historical misnomer post-C31. The classifier was originally
# designed for the pre-C31 contract (`actual_temp_c` always Celsius), so
# `fit_city_frames` un-does the Fahrenheit storage by converting F → C
# at entry. The non-US cities (40 in the current corpus) are unaffected:
# their `actual_temp_c` was, is, and remains Celsius.
#
# This list is hard-coded rather than auto-detected because magnitude
# heuristics ("if median bin > 45 it's Fahrenheit") false-positive on hot
# Celsius cities — Lucknow (`HIGH` bin 41-43, actual 36.8-43 °C) being the
# motivating case. The Polymarket-uses-Fahrenheit-for-US-cities convention
# is stable and well-documented; any new US city Polymarket adds should be
# appended here and verified via the test_d30 fixtures.
_FAHRENHEIT_CITIES = frozenset({
    "atlanta", "austin", "chicago", "dallas", "denver",
    "houston", "los-angeles", "miami", "nyc",
    "san-francisco", "seattle",
})


@dataclass(frozen=True)
class BinFrame:
    """Per (city, market_type) fitted bin → Celsius mapping.

    `bin_celsius_center = a * bin + b` (OLS, the operational mapping).
    Residual is in °C. `median_residual_celsius` and
    `median_residual_fahrenheit` are the median(actual - hypothesis)
    used for classification (robust to small-n noise). `classification`
    ∈ {clean_celsius, clean_fahrenheit, mixed, degenerate, identity}.
    """

    a: float
    b: float
    n: int
    r2: float
    residual_std: float
    median_residual_celsius: float
    median_residual_fahrenheit: float
    iqr_celsius: float
    iqr_fahrenheit: float
    classification: str

    def predict_celsius(self, bin_value: float | np.ndarray) -> float | np.ndarray:
        """Map a bin label to its canonical Celsius centre via OLS fit."""
        return self.a * np.asarray(bin_value, dtype=float) + self.b


def _identity_frame(classification: str = "identity") -> BinFrame:
    nan = float("nan")
    return BinFrame(
        a=1.0, b=0.0, n=0,
        r2=nan, residual_std=nan,
        median_residual_celsius=nan, median_residual_fahrenheit=nan,
        iqr_celsius=nan, iqr_fahrenheit=nan,
        classification=classification,
    )


def _iqr(values: np.ndarray) -> float:
    """Inter-quartile range, NaN-safe and finite-guarded.

    For n < 2 returns NaN (cannot define an IQR); we never reach this
    branch from ``fit_bin_frame`` because it short-circuits to identity
    before classification.
    """
    if values.size < 2:
        return float("nan")
    q75, q25 = np.percentile(values, [75, 25])
    return float(q75 - q25)


def _classify(median_c: float, median_f: float) -> str:
    """Bucket via median-residual test under both unit hypotheses.

    Median (not mean / OLS coefficient / IQR) is robust to (a) the
    small-sample variance of 3-8 resolutions per market_type that the
    current dataset offers and (b) the forecast-vs-realised-temp noise
    that inflates IQR without shifting the central tendency. Tie-break:
    Celsius wins (canonical engine frame).
    """
    finite_c = np.isfinite(median_c)
    finite_f = np.isfinite(median_f)
    if not (finite_c or finite_f):
        return "degenerate"
    is_celsius = finite_c and abs(median_c) <= _MEDIAN_RESIDUAL_TOL
    is_fahrenheit = finite_f and abs(median_f) <= _MEDIAN_RESIDUAL_TOL
    if is_celsius and is_fahrenheit:
        # Vanishingly rare — only at temps near −40 — but Celsius wins.
        return "clean_celsius"
    if is_celsius:
        return "clean_celsius"
    if is_fahrenheit:
        return "clean_fahrenheit"
    return "mixed"


def fit_bin_frame(
    bin_values: Iterable[float],
    temp_c_values: Iterable[float],
) -> BinFrame:
    """Fit ``actual_temp_c ≈ a * winning_bin + b`` via OLS.

    Pure function. Drops NaN rows. Returns an ``identity`` frame for
    insufficient samples or zero-variance inputs (caller can fall back).

    Bug-safety notes:
    * Uses ``np.polyfit`` order-1 with float64; the manual normal-equation
      path is avoided so we do not silently invert a near-singular matrix.
    * R² is computed from explained-vs-total variance and clipped to a
      well-defined ``[−inf, 1]`` range — for a degenerate (constant-y) input
      we return identity rather than NaN-poisoning callers.
    """
    x = np.asarray(list(bin_values), dtype=float)
    y = np.asarray(list(temp_c_values), dtype=float)
    if x.shape != y.shape:
        raise ValueError(
            f"bin_values / temp_c_values length mismatch: "
            f"{x.shape} vs {y.shape}")
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < MIN_SAMPLES:
        return _identity_frame()
    # Degenerate predictors → constant bin → no fit.
    if np.allclose(x.std(ddof=0), 0.0):
        return _identity_frame()

    # OLS via polyfit; first coefficient is slope (highest power = 1).
    a, b = np.polyfit(x, y, 1)
    y_pred = a * x + b
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    # If y is constant ss_tot == 0; R² is undefined, treat as degenerate.
    if ss_tot <= 0.0:
        return _identity_frame()
    r2 = 1.0 - (ss_res / ss_tot)
    # Population residual std (n divisor; we are not extrapolating beyond
    # the sample, just summarising fit quality).
    residual_std = float(np.sqrt(ss_res / x.size))

    # Hypothesis residuals for classification — robust median + IQR
    # (small-sample-safe, unlike OLS coefficients alone).
    resid_c = y - x                                # actual - bin (Celsius)
    resid_f = y - ((x - 32.0) / 1.8)               # actual - F→C(bin)
    median_c = float(np.median(resid_c))
    median_f = float(np.median(resid_f))
    iqr_c = _iqr(resid_c)
    iqr_f = _iqr(resid_f)
    classification = _classify(median_c, median_f)

    return BinFrame(
        a=float(a),
        b=float(b),
        n=int(x.size),
        r2=float(r2),
        residual_std=residual_std,
        median_residual_celsius=median_c,
        median_residual_fahrenheit=median_f,
        iqr_celsius=iqr_c,
        iqr_fahrenheit=iqr_f,
        classification=classification,
    )


@dataclass(frozen=True)
class CityBinFrames:
    """All per-market fits for one city + cohort flag derived from them."""

    city: str
    frames: Dict[str, BinFrame] = field(default_factory=dict)

    @property
    def cohort(self) -> str:
        """Per-city cohort = consensus across **informative** market fits.

        ``identity`` / ``degenerate`` frames carry no information (no
        data or zero-variance input) and are excluded from the consensus
        — they neither vote nor block. A city with HIGH=clean_celsius
        and LOW=identity is therefore ``clean_celsius`` (the LOW market
        simply hasn't had a resolution yet). A city is ``mixed`` only
        when at least one informative frame is ``mixed`` OR when two
        informative frames disagree (e.g. HIGH clean_celsius + LOW
        clean_fahrenheit — would be a real configuration bug).
        """
        cls = [f.classification for f in self.frames.values()]
        informative = [c for c in cls
                       if c not in ("identity", "degenerate")]
        if not informative:
            return "no_data"
        if all(c == "clean_celsius" for c in informative):
            return "clean_celsius"
        if all(c == "clean_fahrenheit" for c in informative):
            return "clean_fahrenheit"
        return "mixed"


def fit_city_frames(resolutions: pd.DataFrame, city: str) -> CityBinFrames:
    """Fit one ``BinFrame`` per ``market_type`` row of the resolutions table.

    Expects columns: ``market_type``, ``winning_bin``, ``actual_temp_c``.
    ``market_type`` is upper-cased to canonical form (matches the join
    convention used by D15 / D24). Empty / missing tables return an
    empty ``CityBinFrames`` rather than raising.
    """
    if resolutions is None or resolutions.empty:
        return CityBinFrames(city=city, frames={})
    needed = {"market_type", "winning_bin", "actual_temp_c"}
    missing = needed - set(resolutions.columns)
    if missing:
        raise ValueError(
            f"fit_city_frames({city!r}): resolutions missing columns "
            f"{sorted(missing)}")
    df = resolutions[list(needed)].copy()
    df["market_type"] = df["market_type"].astype(str).str.upper()

    # D34 (2026-05-26): C31 (dashbox, 2026-05-24) made US-city collectors
    # write `actual_temp_c` in Fahrenheit to match the Fahrenheit `winning_bin`
    # units that Polymarket uses for those markets. The classifier below was
    # designed under the pre-C31 contract where `actual_temp_c` was always
    # Celsius (regardless of bin unit). Restore that contract here by
    # converting F → C for the known US cities. No-op for non-US cities.
    if city in _FAHRENHEIT_CITIES:
        df["actual_temp_c"] = (df["actual_temp_c"] - 32.0) / 1.8

    frames: Dict[str, BinFrame] = {}
    for mt, sub in df.groupby("market_type", sort=True):
        frames[mt] = fit_bin_frame(sub["winning_bin"], sub["actual_temp_c"])
    return CityBinFrames(city=city, frames=frames)


def bin_frame_to_dict(frame: BinFrame) -> Dict:
    """Stable JSON-ready dict for one BinFrame. Float precision = 6 dp."""

    def _opt(x: float) -> Optional[float]:
        return round(x, 6) if np.isfinite(x) else None

    return {
        "a": round(frame.a, 6),
        "b": round(frame.b, 6),
        "n": frame.n,
        "r2": _opt(frame.r2),
        "residual_std": _opt(frame.residual_std),
        "median_residual_celsius": _opt(frame.median_residual_celsius),
        "median_residual_fahrenheit": _opt(frame.median_residual_fahrenheit),
        "iqr_celsius": _opt(frame.iqr_celsius),
        "iqr_fahrenheit": _opt(frame.iqr_fahrenheit),
        "classification": frame.classification,
    }


def city_frames_to_dict(cf: CityBinFrames) -> Dict:
    """Serialise one city's frames + cohort flag."""
    return {
        "cohort": cf.cohort,
        "markets": {mt: bin_frame_to_dict(fr)
                    for mt, fr in sorted(cf.frames.items())},
    }


def build_bin_frames_payload(
    city_frames: List[CityBinFrames],
    generated_at: str,
    source_note: Optional[str] = None,
) -> Dict:
    """Compose the full JSON payload for ``config/bin_frames.json``.

    Output schema (v1)::

        {
          "version": 1,
          "generated_at": "ISO-8601 UTC",
          "source_note": "...",
          "cities": {
            "<city>": {"cohort": "...", "markets": {"HIGH": {...}, ...}},
            ...
          }
        }
    """
    cities = {cf.city: city_frames_to_dict(cf) for cf in sorted(city_frames,
                                                                key=lambda c: c.city)}
    payload: Dict = {
        "version": 1,
        "generated_at": generated_at,
        "cities": cities,
    }
    if source_note:
        payload["source_note"] = source_note
    return payload
