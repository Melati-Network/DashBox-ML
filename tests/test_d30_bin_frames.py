"""D30 — bin reference frame fitter unit + integration tests.

Covers ``dashbox_ml/datasets/bin_frames.py``.

Tests fall into three buckets:

* **Pure math (synthetic):** known Celsius / Fahrenheit / noisy /
  degenerate inputs → expected coefficients, classification, residual.
* **Schema invariants:** JSON-payload structure stable across versions.
* **Integration (real raw DBs):** known-clean cities (london, nyc, miami)
  classify as expected; the D31 cohort is detected without false negatives.
"""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.datasets.bin_frames import (
    MIN_SAMPLES,
    BinFrame,
    CityBinFrames,
    bin_frame_to_dict,
    build_bin_frames_payload,
    city_frames_to_dict,
    fit_bin_frame,
    fit_city_frames,
)

RAW_DIR = Path("D:/DashBox-ML/data/raw")

# Subset of the 51-city audit (2026-05-23). Tests against the real DBs
# are skipped if a DB is missing — keeps the suite portable.
KNOWN_CELSIUS = ["london", "paris", "tokyo", "singapore"]
KNOWN_FAHRENHEIT = ["nyc", "miami", "chicago"]
KNOWN_MIXED = ["seoul", "mexico-city"]


# --------------------------- pure-math tests ----------------------------

def test_clean_celsius_synthetic():
    """Pure Celsius (bin ≈ temp_c) → identity-like slope/intercept, clean."""
    rng = np.random.default_rng(0)
    bins = np.arange(5, 25, 1.0)
    temps = bins + rng.normal(0, 0.2, bins.size)   # +noise inside tolerance
    frame = fit_bin_frame(bins, temps)
    assert frame.classification == "clean_celsius", frame
    assert abs(frame.a - 1.0) < 0.05
    assert abs(frame.b) < 1.0
    assert frame.r2 > 0.95


def test_clean_fahrenheit_synthetic():
    """Pure F (bin = 1.8*temp_c + 32) → a≈0.556, b≈-17.78, clean."""
    rng = np.random.default_rng(1)
    temps_c = np.arange(0.0, 30.0, 1.0)
    bins = 1.8 * temps_c + 32.0 + rng.normal(0, 0.2, temps_c.size)
    frame = fit_bin_frame(bins, temps_c)
    assert frame.classification == "clean_fahrenheit", frame
    assert abs(frame.a - 1.0 / 1.8) < 0.05
    assert abs(frame.b - (-32.0 / 1.8)) < 1.0
    assert frame.r2 > 0.95


def test_fit_recovers_known_celsius_value():
    """``predict_celsius`` round-trips a known input under a clean F fit."""
    rng = np.random.default_rng(2)
    temps_c = np.arange(10.0, 25.0, 1.0)
    bins = 1.8 * temps_c + 32.0 + rng.normal(0, 0.1, temps_c.size)
    frame = fit_bin_frame(bins, temps_c)
    # bin = 95 corresponds to 35 °C (the textbook reference Polymarket
    # uses for the NYC summer max ≈ 95 °F).
    predicted = float(frame.predict_celsius(95.0))
    assert abs(predicted - 35.0) < 1.0, (predicted, frame)


def test_insufficient_samples_returns_identity():
    """< MIN_SAMPLES rows → identity frame, no exception."""
    bins = [10.0, 11.0]
    temps = [10.0, 11.0]
    assert len(bins) < MIN_SAMPLES
    frame = fit_bin_frame(bins, temps)
    assert frame.classification == "identity"
    assert frame.a == 1.0 and frame.b == 0.0
    assert frame.n == 0
    assert math.isnan(frame.r2)


def test_zero_variance_predictor_returns_identity():
    """All-equal `bin` (no signal) → identity, even with enough samples."""
    bins = [10.0] * 6
    temps = [10.0, 10.5, 11.0, 10.2, 10.7, 10.3]
    frame = fit_bin_frame(bins, temps)
    assert frame.classification == "identity"


def test_zero_variance_response_returns_identity():
    """Constant response → ss_tot = 0 → identity instead of NaN R²."""
    bins = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    temps = [20.0] * 6
    frame = fit_bin_frame(bins, temps)
    assert frame.classification == "identity"


def test_nan_rows_are_dropped():
    """NaN entries are silently filtered (alignment preserved)."""
    bins = [10.0, np.nan, 12.0, 13.0, 14.0, 15.0]
    temps = [10.0, 11.0, np.nan, 13.0, 14.0, 15.0]
    frame = fit_bin_frame(bins, temps)
    # 4 surviving pairs (>= MIN_SAMPLES) form a clean identity line.
    assert frame.classification == "clean_celsius"
    assert frame.n == 4


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="length mismatch"):
        fit_bin_frame([1.0, 2.0, 3.0], [1.0, 2.0])


def test_noisy_celsius_still_celsius():
    """Heavy zero-mean noise around a Celsius identity → still clean_celsius.

    Chicago HIGH demonstrated the inverse pitfall in real data:
    median(F-residual) ≈ −0.17 °C with IQR ≈ 12 °C (forecast noise,
    not a unit signal). The classifier deliberately uses median only —
    IQR / residual_std are diagnostic, not gating. So a noisy-Celsius
    series MUST still classify as clean_celsius.
    """
    rng = np.random.default_rng(3)
    bins = np.arange(10.0, 25.0, 1.0)
    temps = bins + rng.normal(0, 3.0, bins.size)   # 3 °C jitter
    frame = fit_bin_frame(bins, temps)
    assert frame.classification == "clean_celsius", frame
    # Median sits near 0; IQR is large but does not gate.
    assert abs(frame.median_residual_celsius) < 1.5, frame


def test_systematic_bias_classified_mixed():
    """A systematic Celsius+OFFSET (median residual outside ±TOL) → mixed.

    Mexico-City HIGH is the empirical exemplar: median(actual − bin) ≈
    +5 °C across the 6 resolved markets — neither pure Celsius (median
    too large) nor pure Fahrenheit (residual ~ 30 °C). This is the D31
    cohort signature.
    """
    bins = np.arange(15.0, 25.0, 1.0)
    temps = bins + 5.0      # constant +5 °C bias
    frame = fit_bin_frame(bins, temps)
    assert frame.classification == "mixed", frame


# --------------------------- table-level tests --------------------------

def test_fit_city_frames_splits_high_low():
    """Each market_type gets its own fit; canonical uppercase keys."""
    df = pd.DataFrame({
        "market_type": ["HIGH"] * 6 + ["LOW"] * 6,
        "winning_bin": list(np.arange(10.0, 16.0))
                       + list(np.arange(0.0, 6.0)),
        "actual_temp_c": list(np.arange(10.0, 16.0))
                         + list(np.arange(0.0, 6.0)),
    })
    cf = fit_city_frames(df, city="testopolis")
    assert set(cf.frames) == {"HIGH", "LOW"}
    for fr in cf.frames.values():
        assert fr.classification == "clean_celsius"
    assert cf.cohort == "clean_celsius"


def test_fit_city_frames_lowercase_market_type_normalised():
    """Lower-case market_type (D24 case-mismatch survivor) is upper-cased."""
    df = pd.DataFrame({
        "market_type": ["high"] * 5,
        "winning_bin": list(np.arange(10.0, 15.0)),
        "actual_temp_c": list(np.arange(10.0, 15.0)),
    })
    cf = fit_city_frames(df, city="x")
    assert set(cf.frames) == {"HIGH"}


def test_fit_city_frames_missing_columns_raises():
    df = pd.DataFrame({"market_type": ["HIGH"]})
    with pytest.raises(ValueError, match="missing columns"):
        fit_city_frames(df, city="x")


def test_fit_city_frames_empty_returns_no_data():
    cf = fit_city_frames(pd.DataFrame(), city="x")
    assert cf.frames == {}
    assert cf.cohort == "no_data"


def _frame(cls: str) -> BinFrame:
    """Fixture: minimal BinFrame with the given classification."""
    return BinFrame(1.0, 0.0, 5, 0.99, 0.1, 0.0, -17.78, 0.5, 0.5, cls)


def _identity() -> BinFrame:
    nan = float("nan")
    return BinFrame(1.0, 0.0, 0, nan, nan, nan, nan, nan, nan, "identity")


def test_cohort_aggregation_uniform():
    """Two markets agreeing on a clean classification → that classification."""
    cf = CityBinFrames(city="x", frames={
        "HIGH": _frame("clean_celsius"),
        "LOW": _frame("clean_celsius"),
    })
    assert cf.cohort == "clean_celsius"
    cf2 = CityBinFrames(city="x", frames={
        "HIGH": _frame("clean_fahrenheit"),
        "LOW": _frame("clean_fahrenheit"),
    })
    assert cf2.cohort == "clean_fahrenheit"


def test_cohort_aggregation_mixed_disagrees():
    """Any informative `mixed` frame → cohort is mixed."""
    cf = CityBinFrames(city="x", frames={
        "HIGH": _frame("mixed"),
        "LOW": _frame("clean_celsius"),
    })
    assert cf.cohort == "mixed"


def test_cohort_identity_does_not_block_clean():
    """A clean HIGH + identity LOW (LOW has no resolutions yet) → clean.

    Reproduces the live operational shape — most cities only have HIGH
    market resolutions in the current dataset; LOW is empty / identity.
    Pre-fix this rounded the cohort to ``mixed``, falsely including
    11 healthy single-market cities (incl. NYC, Miami, London, Paris)
    in the D31 quarantine.
    """
    cf = CityBinFrames(city="x", frames={
        "HIGH": _frame("clean_fahrenheit"),
        "LOW": _identity(),
    })
    assert cf.cohort == "clean_fahrenheit", cf
    cf2 = CityBinFrames(city="x", frames={
        "HIGH": _frame("clean_celsius"),
        "LOW": _identity(),
    })
    assert cf2.cohort == "clean_celsius", cf2


def test_cohort_all_identity_is_no_data():
    cf = CityBinFrames(city="x", frames={"HIGH": _identity(),
                                          "LOW": _identity()})
    assert cf.cohort == "no_data"


def test_cohort_disagreeing_clean_classes_is_mixed():
    """HIGH=Celsius + LOW=Fahrenheit would be a real config bug → mixed."""
    cf = CityBinFrames(city="x", frames={
        "HIGH": _frame("clean_celsius"),
        "LOW": _frame("clean_fahrenheit"),
    })
    assert cf.cohort == "mixed"


# --------------------------- payload schema -----------------------------

def test_bin_frame_to_dict_schema_stable():
    fr = BinFrame(a=1.0, b=0.0, n=5, r2=0.99, residual_std=0.1,
                  median_residual_celsius=0.0,
                  median_residual_fahrenheit=-17.78,
                  iqr_celsius=0.5, iqr_fahrenheit=0.5,
                  classification="clean_celsius")
    d = bin_frame_to_dict(fr)
    assert set(d) == {
        "a", "b", "n", "r2", "residual_std",
        "median_residual_celsius", "median_residual_fahrenheit",
        "iqr_celsius", "iqr_fahrenheit", "classification",
    }
    assert d["a"] == 1.0 and d["b"] == 0.0
    assert d["n"] == 5 and d["classification"] == "clean_celsius"
    assert d["median_residual_celsius"] == 0.0


def test_bin_frame_to_dict_nan_serialises_as_none():
    fr = BinFrame(a=1.0, b=0.0, n=0,
                  r2=float("nan"), residual_std=float("nan"),
                  median_residual_celsius=float("nan"),
                  median_residual_fahrenheit=float("nan"),
                  iqr_celsius=float("nan"), iqr_fahrenheit=float("nan"),
                  classification="identity")
    d = bin_frame_to_dict(fr)
    assert d["r2"] is None and d["residual_std"] is None
    assert d["median_residual_celsius"] is None
    assert d["iqr_fahrenheit"] is None


def test_build_bin_frames_payload_schema():
    cf = CityBinFrames(city="x", frames={
        "HIGH": BinFrame(1.0, 0.0, 5, 0.99, 0.1, 0.0, -17.78, 0.5, 0.5,
                         "clean_celsius"),
    })
    payload = build_bin_frames_payload([cf], generated_at="2026-05-23T00:00:00Z")
    assert payload["version"] == 1
    assert "x" in payload["cities"]
    assert payload["cities"]["x"]["cohort"] == "clean_celsius"
    assert "HIGH" in payload["cities"]["x"]["markets"]


# --------------------------- integration tests --------------------------

def _read_resolutions(city: str) -> pd.DataFrame:
    p = RAW_DIR / f"{city}.db"
    if not p.exists():
        pytest.skip(f"raw DB missing: {p}")
    con = sqlite3.connect(str(p))
    try:
        return pd.read_sql(
            "SELECT market_type, winning_bin, actual_temp_c FROM resolutions "
            "WHERE winning_bin IS NOT NULL AND actual_temp_c IS NOT NULL",
            con,
        )
    finally:
        con.close()


@pytest.mark.parametrize("city", KNOWN_CELSIUS)
def test_real_celsius_cities_classified_clean_celsius(city):
    res = _read_resolutions(city)
    if len(res) < MIN_SAMPLES:
        pytest.skip(f"{city} has < {MIN_SAMPLES} resolutions")
    cf = fit_city_frames(res, city=city)
    # At least one market_type must be clean_celsius; cohort cannot be
    # clean_fahrenheit. (Some cohorts have only one market_type with
    # < MIN_SAMPLES rows; that's a `degenerate` fit, not a contradiction.)
    market_classes = {fr.classification for fr in cf.frames.values()}
    assert "clean_celsius" in market_classes or cf.cohort == "clean_celsius", (
        f"{city}: expected clean_celsius, got {market_classes} "
        f"cohort={cf.cohort}")
    assert "clean_fahrenheit" not in market_classes


@pytest.mark.parametrize("city", KNOWN_FAHRENHEIT)
def test_real_fahrenheit_cities_classified_clean_fahrenheit(city):
    res = _read_resolutions(city)
    if len(res) < MIN_SAMPLES:
        pytest.skip(f"{city} has < {MIN_SAMPLES} resolutions")
    cf = fit_city_frames(res, city=city)
    market_classes = {fr.classification for fr in cf.frames.values()}
    assert "clean_fahrenheit" in market_classes or cf.cohort == "clean_fahrenheit", (
        f"{city}: expected clean_fahrenheit, got {market_classes} "
        f"cohort={cf.cohort}")
    assert "clean_celsius" not in market_classes


@pytest.mark.parametrize("city", KNOWN_MIXED)
def test_real_mixed_cities_not_clean(city):
    """D31 cohort: must NOT be classified as a clean unit."""
    res = _read_resolutions(city)
    if len(res) < MIN_SAMPLES:
        pytest.skip(f"{city} has < {MIN_SAMPLES} resolutions")
    cf = fit_city_frames(res, city=city)
    assert cf.cohort not in ("clean_celsius", "clean_fahrenheit"), (
        f"{city}: expected mixed/no_data, got cohort={cf.cohort} "
        f"frames={[(mt,fr.classification) for mt,fr in cf.frames.items()]}")


def test_bin_frames_json_and_d31_yaml_in_sync():
    """``config/bin_frames.json`` and ``config/d31_excluded_cities.yaml``
    must agree on the D31 cohort set. Re-run ``scripts/build_bin_frames.py``
    and refresh the YAML when this fails.

    Drift between the two would silently re-admit a mixed-layout city
    into cross-city evaluation pools, which is exactly what D31 exists
    to prevent.
    """
    import yaml

    bf_path = Path("D:/DashBox-ML/config/bin_frames.json")
    yml_path = Path("D:/DashBox-ML/config/d31_excluded_cities.yaml")
    if not bf_path.exists() or not yml_path.exists():
        pytest.skip("config/bin_frames.json or d31_excluded_cities.yaml missing")
    bf = json.loads(bf_path.read_text(encoding="utf-8"))
    yml = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
    json_mixed = {c for c, info in bf["cities"].items()
                  if info.get("cohort") == "mixed"}
    yaml_excluded = set(yml.get("excluded_cities", []) or [])
    assert json_mixed == yaml_excluded, (
        f"D31 drift — JSON mixed cohort = {sorted(json_mixed)}, "
        f"YAML excluded = {sorted(yaml_excluded)}. "
        f"Re-run scripts/build_bin_frames.py and update the YAML.")


def test_bin_frames_json_has_all_11_us_fahrenheit_cities():
    """All 11 US cities surfaced by the D27 audit must be in JSON as
    ``clean_fahrenheit``. Regression guard against an audit drift
    that re-introduces the silent NO_TRADE bug (pre-D27)."""
    bf_path = Path("D:/DashBox-ML/config/bin_frames.json")
    if not bf_path.exists():
        pytest.skip("config/bin_frames.json missing")
    bf = json.loads(bf_path.read_text(encoding="utf-8"))
    us_fahrenheit = {
        "atlanta", "austin", "chicago", "dallas", "denver", "houston",
        "los-angeles", "miami", "nyc", "san-francisco", "seattle",
    }
    actual = {c for c, info in bf["cities"].items()
              if info.get("cohort") == "clean_fahrenheit"}
    assert us_fahrenheit == actual, (
        f"D30 US-Fahrenheit cohort changed. Expected {sorted(us_fahrenheit)}, "
        f"got {sorted(actual)}.")


def test_real_nyc_predict_celsius_matches_resolutions():
    """End-to-end sanity: NYC bin 95 → ≈ 35 °C using the FITTED frame
    (not the textbook F→C formula). Tolerance is loose because NYC bin
    layout is non-uniform (step 1 low, step 2 high) so the linear fit
    has a residual ≈ 1-2 °C.
    """
    res = _read_resolutions("nyc")
    if len(res) < MIN_SAMPLES:
        pytest.skip("nyc has insufficient resolutions")
    cf = fit_city_frames(res, city="nyc")
    high = cf.frames.get("HIGH")
    if high is None or high.classification not in (
            "clean_fahrenheit", "mixed"):
        pytest.skip("nyc HIGH market not fittable yet")
    predicted = float(high.predict_celsius(95.0))
    assert 33.0 <= predicted <= 37.0, (predicted, high)
