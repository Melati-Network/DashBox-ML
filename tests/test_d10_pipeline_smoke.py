"""D10 — global-pipeline integration smoke-test on TIME-RESCALED real data.

DEVELOPER_DEBT.md D10 / DEVELOPER_DEBT_PLAN.md Phase 1, item 1.

Purpose: a correctness ORACLE that runs the WHOLE global pipeline
(aligner → labels → features → multi-model training → fusion inference →
backtest) in seconds, DECOUPLED from calendar data, so "is the codebase
healthy?" is answerable any time while real data accrues toward D6.

It builds a fixture from the real 2-day raw DBs, then **rescales the
`timestamp` column to span ~120 days** (labels are generated on the REAL
2 h horizon FIRST, only the train/test calendar is stretched) so that:
  * the m3 `n_days >= 15` guard passes (m3 actually trains),
  * adaptive walk-forward can activate,
  * there are >= 2 resolution groups for a leak-free split.

Asserted invariants:
  1. enabled models train (incl. m3) or skip for a KNOWN reason;
  2. ZERO leak/price columns reach any price-exogenous model
     (LEAK_COLS always, PRICE_FEATURE_COLS for outcome models);
  3. group OVERLAP == 0 — no (city,target_date) market straddles
     train/test in time_split AND in every walk-forward fold;
  4. the model↔market-price corr guard is recorded for a binary model;
  5. registry.json + per-model artifacts are written;
  6. inference predicts, fusion returns the §9.2 schema;
  7. a FORCED BUY_YES block drives the backtest to a numeric summary.

!!! Numbers produced here are PLUMBING PROOF ONLY — never quote any
metric/PnL from rescaled or forced data as performance (D6 standing
rule). This test asserts the code RUNS and is LEAK-FREE, nothing else.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashbox_ml.aligner.core import Aligner
from dashbox_ml.labels.generator import LabelGenerator
from dashbox_ml.features.factory import FeatureFactory
from dashbox_ml.training.trainer import Trainer, LEAK_COLS, PRICE_FEATURE_COLS
from dashbox_ml.training.feature_policy import derived_signal_columns
from dashbox_ml.training.multi_trainer import MultiTrainer
from dashbox_ml.training.model_registry import ModelRegistry
from dashbox_ml.inference.multi_model import MultiModelInference
from dashbox_ml.inference.fusion import FusionEngine
from dashbox_ml.backtest.engine import BacktestEngine
from dashbox_ml.utils.config import load_config

RAW_DIR = Path("D:/DashBox-ML/data/raw")
CONFIG_PATH = Path("D:/DashBox-ML/config/config.yaml")
RESCALE_DAYS = 120.0          # > 80 (D6 gate) and > 15 (m3 guard)
GROUP_COLS = ["city", "target_date"]
# Smallest healthy cities — keeps the oracle fast. taipei excluded (D7).
CANDIDATE_CITIES = [
    "amsterdam", "houston", "mexico-city", "panama-city", "karachi",
    "san-francisco", "jeddah", "lagos",
]
MIN_ROWS = 400                # below this the fixture is too thin to assert


def _rescale_timestamps(df: pd.DataFrame, span_days: float) -> pd.DataFrame:
    """Linearly stretch `timestamp` to `span_days`, order-preserving.

    Labels were already computed on the REAL 2 h horizon, so stretching
    the split calendar afterwards changes only WF/group geometry, never
    the realized-return values. Per-row monotonic → group/label/feature
    relationships are untouched.
    """
    df = df.copy()
    ts = pd.to_datetime(df["timestamp"], utc=True)
    t0, t1 = ts.min(), ts.max()
    real_span = (t1 - t0).total_seconds()
    if real_span <= 0:
        pytest.skip("D10: real data has zero time span — cannot rescale")
    frac = (ts - t0).dt.total_seconds() / real_span
    df["timestamp"] = t0 + pd.to_timedelta(frac * span_days * 86400.0, unit="s")
    return df


@pytest.fixture(scope="module")
def featured() -> pd.DataFrame:
    """Build the rescaled featured frame ONCE from real raw DBs."""
    if not RAW_DIR.exists():
        pytest.skip(f"D10: raw data dir absent ({RAW_DIR}) — nothing to smoke")

    aligner = Aligner(raw_data_path=str(RAW_DIR))
    gen = LabelGenerator()
    parts = []
    used = []
    for city in CANDIDATE_CITIES:
        db = RAW_DIR / f"{city}.db"
        if not db.exists():
            continue
        try:
            adf = aligner.process_city(db)
            if adf is None or len(adf) == 0:
                continue
            labeled = gen.generate(adf)
            parts.append(labeled)
            used.append(city)
        except Exception as exc:  # corrupt DB (e.g. taipei/D7) → skip city
            print(f"D10: skipping {city} ({exc})")
        if len(used) >= 3:
            break

    if len(used) < 2:
        pytest.skip("D10: <2 healthy cities with data — cannot group-split")

    combined = pd.concat(parts, ignore_index=True)
    feats = FeatureFactory().transform(combined)
    feats = _rescale_timestamps(feats, RESCALE_DAYS)

    if len(feats) < MIN_ROWS:
        pytest.skip(f"D10: only {len(feats)} featured rows (< {MIN_ROWS})")
    for gc in GROUP_COLS:
        assert gc in feats.columns, f"D10 fixture missing group col {gc}"
    print(f"\nD10 fixture: cities={used} rows={len(feats):,} "
          f"span={(feats['timestamp'].max()-feats['timestamp'].min()).days}d "
          f"(PLUMBING ONLY)")
    return feats


def _group_set(df: pd.DataFrame) -> set:
    return set(df[GROUP_COLS].astype(str).agg("|".join, axis=1))


# ───────────────────────────────────────────────────────────────────────────
# Invariant 3 (FAST): group OVERLAP == 0 — the core anti-leakage guarantee.
# Pure split logic, no model training, runs in well under a second.
# ───────────────────────────────────────────────────────────────────────────
def test_d10_group_disjoint_split(featured: pd.DataFrame) -> None:
    tr = Trainer(
        model_name="d10_split_probe",
        target_col="label_actual_temp_c",
        model_type="regression",
        params={"verbose": -1, "num_boost_round": 5},
        group_cols=GROUP_COLS,
    )
    df = featured[featured["label_actual_temp_c"].notna()].copy()
    if df[GROUP_COLS].astype(str).agg("|".join, axis=1).nunique() < 2:
        pytest.skip("D10: <2 resolution groups in valid rows")

    # time_split must be group-disjoint
    train_df, test_df = tr.time_split(df, split_ratio=0.7)
    overlap = _group_set(train_df) & _group_set(test_df)
    assert not overlap, f"time_split market OVERLAP must be 0, got {overlap}"
    assert len(train_df) and len(test_df)

    # every walk-forward fold must be group-disjoint too (purge works)
    folds = list(tr.walk_forward_splits(
        df, test_days=7, step_days=14, adaptive_window=True,
        min_train_days=7, max_train_days=60, min_train_rows=1, max_folds=3,
    ))
    assert folds, "walk_forward_splits yielded nothing"
    for i, (ftr, fte) in enumerate(folds):
        ov = _group_set(ftr) & _group_set(fte)
        assert not ov, f"WF fold {i} market OVERLAP must be 0, got {ov}"


# ───────────────────────────────────────────────────────────────────────────
# Invariants 1,2,4,5,6,7: full global pipeline plumbing (tiny params).
# ───────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def smoke_config(tmp_path_factory) -> dict:
    if not CONFIG_PATH.exists():
        pytest.skip(f"D10: config absent ({CONFIG_PATH})")
    cfg = copy.deepcopy(load_config(str(CONFIG_PATH)).to_dict())

    models_root = tmp_path_factory.mktemp("d10_models")
    cfg["paths"] = dict(cfg.get("paths", {}))
    cfg["paths"]["models"] = str(models_root)          # never touch real models/

    cfg["models"]["baseline_dir"] = "smoke"
    for k in cfg["models"]["enabled"]:
        cfg["models"]["enabled"][k] = True             # incl. m3
    # shrink every model so the whole zoo trains in seconds
    for mk, mc in cfg["models"].items():
        if isinstance(mc, dict) and "model_name" in mc:
            mc["num_boost_round"] = 20
            mc["early_stopping_rounds"] = 5
            mc["num_leaves"] = 7
            mc["max_depth"] = 3

    tr = cfg["training"]
    tr["model_scope"] = "global"
    tr["cv_strategy"] = "walk_forward"
    tr["group_split"] = True
    tr["group_split_cols"] = GROUP_COLS
    tr["adaptive_window"] = True
    tr["min_train_days"] = 7
    tr["max_train_days"] = 60
    tr["rolling_test_days"] = 7
    tr["rolling_step_days"] = 14
    tr["max_folds"] = 2
    return cfg


@pytest.fixture(scope="module")
def trained(featured, smoke_config):
    """Run the global training stage once; return (manifest, models_dir)."""
    multi = MultiTrainer(smoke_config)
    manifest = multi.train_all(featured)
    if not manifest:
        pytest.skip("D10: 0 models trained (data too thin even rescaled)")

    models_dir = (Path(smoke_config["paths"]["models"])
                  / smoke_config["models"]["baseline_dir"])
    registry_path = models_dir / "registry.json"
    reg = ModelRegistry(str(registry_path))
    metric_map = {"regression": ("test_rmse", False),
                  "binary": ("test_auc", True),
                  "multiclass": ("test_accuracy", True)}
    for it in manifest:
        reg.register(
            model_name=it["model_name"], model_version="v1",
            target_label=it["target_col"], metrics=it["metrics"],
            file_path=str(Path(it["artifact_dir"]) / f"{it['model_name']}.pkl"),
            feature_count=it.get("num_features", 0),
            model_type=it.get("model_type"),
        )
        mtype = it.get("model_type", "regression")
        mkey, hib = metric_map.get(mtype, ("test_rmse", False))
        reg.auto_promote(it["model_name"], metric_key=mkey, higher_is_better=hib)
    return manifest, models_dir, registry_path


def test_d10_models_trained_incl_m3(trained):
    manifest, _, _ = trained
    names = {it["model_key"] for it in manifest}
    # m1 is the spine — must exist
    assert "m1_temp_regression" in names, f"m1 missing; trained={names}"
    # m3 is the whole point of the >15d rescale — must train here
    assert "m3_return_2h" in names, (
        f"m3 did NOT train despite ~{int(RESCALE_DAYS)}d rescale; "
        f"trained={names} (regression in the n_days>=15 guard?)")
    assert len(manifest) >= 4, f"too few models trained: {names}"
    # walk-forward was requested → metrics must reflect it (folds>=1, no crash)
    m1 = next(it for it in manifest if it["model_key"] == "m1_temp_regression")
    assert m1["metrics"].get("cv_strategy") == "walk_forward"
    assert m1["metrics"].get("cv_folds", 0) >= 1


def test_d10_no_leak_or_price_cols_reach_models(trained, smoke_config):
    manifest, models_dir, _ = trained
    pe_models = set(smoke_config["training"]["price_exogenous_models"])
    target_map = {  # mirrors MultiTrainer._create_trainer
        "m1_temp_regression", "m2_winning_bin", "m6_is_winning",
        "m7_is_impossible",
    }
    checked = 0
    for it in manifest:
        fi = Path(it["artifact_dir"]) / f"{it['model_name']}_feature_importance.csv"
        if not fi.exists():
            continue
        used = set(pd.read_csv(fi)["feature"].tolist())
        checked += 1
        # LEAK_COLS must NEVER reach ANY model
        leak = used & LEAK_COLS
        assert not leak, f"{it['model_key']}: LEAK columns used: {leak}"
        # D18 scaffold must be INERT under the default pipeline: with
        # derived_signals_enabled=False, NO D18 derived column may reach
        # ANY model (proves the scaffold cannot silently leak breadth
        # before D6 — DEVELOPER_DEBT.md D18).
        d18 = used & derived_signal_columns()
        assert not d18, (
            f"{it['model_key']}: D18 derived columns reached the model "
            f"with the scaffold OFF: {d18}")
        # PRICE_FEATURE_COLS must not reach price-exogenous outcome models
        if it["model_key"] in pe_models or it["model_key"] in target_map:
            price = used & PRICE_FEATURE_COLS
            assert not price, (
                f"{it['model_key']} is price-exogenous but used price "
                f"features: {price}")
    assert checked >= 1, "no feature_importance.csv found to audit"


def test_d10_corr_guard_recorded(trained):
    manifest, _, _ = trained
    binaries = [it for it in manifest if it["model_type"] == "binary"]
    if not binaries:
        pytest.skip("D10: no binary model trained to carry the corr guard")
    # _evaluate records test_model_vs_market_corr per fold →
    # _aggregate_cv_metrics exposes it as cv_mean_/cv_*_ variants.
    found = False
    for it in binaries:
        ks = it["metrics"].keys()
        if any("test_model_vs_market_corr" in k for k in ks):
            found = True
            break
    assert found, (
        "D5 corr guard not recorded on any binary model "
        f"(keys e.g. {list(binaries[0]['metrics'].keys())[:8]})")


def test_d10_registry_and_artifacts(trained):
    manifest, models_dir, registry_path = trained
    assert registry_path.exists(), "registry.json not written"
    import json
    reg = json.loads(registry_path.read_text())
    entries = reg if isinstance(reg, list) else reg.get("models", [])
    assert entries, "registry has no entries"
    for it in manifest:
        pkl = Path(it["artifact_dir"]) / f"{it['model_name']}.pkl"
        assert pkl.exists(), f"missing artifact {pkl}"


def test_d10_inference_fusion_backtest(trained, featured, smoke_config):
    manifest, models_dir, registry_path = trained

    # ── inference: real models predict ───────────────────────────────
    multi = MultiModelInference(str(registry_path), str(models_dir))
    assert multi.list_models(), "no models loaded for inference"
    pred_df = multi.predict(featured.copy())
    pred_cols = [c for c in pred_df.columns if c.startswith("pred_")]
    assert pred_cols, "inference produced no pred_ columns"

    # ── fusion: must return the §9.2 schema (0 rows on edgeless data
    #    is HONEST, not a failure) ──────────────────────────────────────
    decisions = FusionEngine(smoke_config).generate_decisions(pred_df)
    for col in ("signal", "net_edge", "model_prob", "entry_price",
                "market_prob", "gross_edge"):
        assert col in decisions.columns, f"fusion schema missing {col}"

    # ── backtest via a FORCED BUY_YES block (D10 acceptance: a forced
    #    signal path so >=1 trade exercises the trade math). These rows
    #    are SYNTHETIC PLUMBING — never a performance statement. ────────
    n = 6
    forced = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="2h",
                                   tz="UTC"),
        "city": ["smoke"] * n,
        "bin": [20] * n,
        "signal": ["BUY_YES"] * n,
        "best_bid": [0.18] * n,
        "best_ask": [0.20] * n,
        "bid_depth": [250] * n,
        "ask_depth": [250] * n,
        "spread_pct": [0.10] * n,
        "net_edge": [0.15] * n,
        "label_realized_return_2h": [0.12, -0.05, 0.20, -0.08, 0.15, 0.03],
    })
    engine = BacktestEngine(initial_capital=10_000, max_position_size_usd=500,
                            gas_cost_pct=0.01, slippage_factor=0.5)
    trades = engine.run(forced)
    assert not trades.empty, "forced BUY_YES block produced 0 trades"
    summary = engine.summarize(trades)
    assert "error" not in summary, f"backtest summary errored: {summary}"
    for k in ("total_trades", "winrate", "avg_return", "total_pnl",
              "max_drawdown", "sharpe_approx"):
        assert k in summary, f"summary missing {k}"
        assert isinstance(summary[k], (int, float)), f"{k} not numeric"
        assert np.isfinite(summary[k]), f"{k} not finite ({summary[k]})"
    print(f"\nD10 backtest plumbing OK: {summary['total_trades']} forced "
          f"trades, numeric summary produced (PLUMBING ONLY, NOT performance)")
