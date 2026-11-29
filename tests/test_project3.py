"""Comprehensive unit, statistical, pipeline, and Streamlit UI tests for Project 3 (Option 3)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from cfquant.data import load_calendar, load_market
from cfquant.factors import REGISTRY, causal_check, compute, to_long
from cfquant.project3.factors import (
    P3_CANDIDATES,
    manual_formula_audit,
    preprocess_cross_section,
)
from cfquant.project3.stats import (
    benjamini_hochberg,
    block_bootstrap_mean,
    newey_west_mean_test,
    whites_reality_check,
)
from cfquant.project3.study import run_project3_study


ROOT = Path(__file__).resolve().parents[1]


def test_p3_factors_registered_and_causal():
    market = load_market(ROOT / "data/sample/market.csv")
    calendar = load_calendar(ROOT / "data/sample/calendar.csv")
    for name in ("p3_downside_vol_asym", "p3_pv_divergence", "p3_upside_vol_placebo"):
        assert name in REGISTRY
        scores = compute(market, calendar, name)
        assert scores.index.equals(calendar)
        long_df = to_long(scores, name)
        assert list(long_df.columns) == ["date", "asset", "factor", "value"]
        chk = causal_check(market, calendar, name)
        assert chk["passed"], f"Causal check failed for {name}: {chk['errors']}"


def test_manual_formula_hand_calculation_audit():
    audit = manual_formula_audit(window=3)
    assert audit["passed"]
    assert audit["max_abs_error"] < 1e-12
    assert len(audit["hand_calculation"]) == 4


def test_preprocessing_logs_insufficient_and_zero_variance():
    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    df = pd.DataFrame(
        {
            "A": [np.nan, 1.0, 1.0, 100.0],
            "B": [np.nan, 1.0, 2.0, 2.0],
            "C": [np.nan, 1.0, 3.0, 3.0],
            "D": [1.0, 1.0, 4.0, 4.0],
        },
        index=dates,
    )
    z, audit = preprocess_cross_section(df, mad_scale=3.0, min_valid=3)
    assert audit["insufficient_window_or_assets_days"] == 1
    assert audit["zero_variance_days"] == 1
    assert audit["winsorized_cells"] >= 1
    assert z.iloc[0].isna().all()
    assert z.iloc[1].isna().all()
    assert abs(float(z.iloc[2].mean())) < 1e-10


def test_statistical_rigor_functions():
    rng = np.random.default_rng(42)
    # Positively shifted AR(1) overlapping-like series
    eps = rng.normal(0.0, 0.05, size=120)
    x = np.zeros(120)
    for i in range(1, 120):
        x[i] = 0.6 * x[i - 1] + eps[i]
    x = x + 0.03
    nw = newey_west_mean_test(x, max_lag=5)
    assert nw["nw_se"] > 0
    assert abs(nw["nw_t"]) < abs(nw["naive_t"])  # Positive autocorrelation inflates SE

    boot = block_bootstrap_mean(x, block_length=8, n_boot=300, seed=123)
    assert boot["ci_low_95"] < boot["mean"] < boot["ci_high_95"]

    q = benjamini_hochberg([0.001, 0.02, 0.5, 0.8])
    assert q[0] <= q[1] <= q[2] <= q[3]

    mat = pd.DataFrame({"c1": x, "c2": rng.normal(0.0, 0.05, size=120)})
    wrc = whites_reality_check(mat, block_length=8, n_boot=200, seed=123)
    assert wrc["best_candidate"] == "c1"
    assert 0.0 <= wrc["wrc_p_value"] <= 1.0


def test_end_to_end_project3_study_sample(tmp_path):
    out = tmp_path / "p3_ev"
    summary = run_project3_study(ROOT, output_dir=out, mode="sample")
    assert summary["data_mode"] == "sample"
    assert summary["splits"]["p5_holdout_touched"] is False
    assert summary["audits"]["manual_formula_check"]["passed"] is True
    assert summary["audits"]["causal_check"]["passed"] is True
    assert len(summary["candidates"]) == len(P3_CANDIDATES)
    for fname in (
        "summary.json",
        "abc_comparison.csv",
        "candidate_ledger.csv",
        "robustness_summary.csv",
        "factors_long_eval.csv",
        "hypothesis_and_factor_card.md",
        "candidate_ledger.md",
        "project3_report.md",
    ):
        assert (out / fname).exists(), f"Missing output: {fname}"
    long_df = pd.read_csv(out / "factors_long_eval.csv")
    assert list(long_df.columns) == ["date", "asset", "factor", "value"]
    rob_df = pd.read_csv(out / "robustness_summary.csv")
    assert {"time_subperiod", "cost_scenario", "liquidity_regime", "window_sensitivity"}.issubset(set(rob_df["dimension"]))


def test_streamlit_project3_and_factor_ui():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    # Navigate to new Project 3 page
    app.sidebar.radio(key="workspace_page").set_value("因子创新 · P3").run(timeout=60)
    assert not app.exception
    # Navigate to upgraded Factor Lab page
    app.sidebar.radio(key="workspace_page").set_value("因子研发").run(timeout=60)
    assert not app.exception
    assert app.selectbox(key="lab_factor").value.startswith("p3_")
    # Navigate to Factor Diagnostics and test a newly registered P3 factor
    app.sidebar.radio(key="workspace_page").set_value("因子诊断").run(timeout=60)
    assert not app.exception
    app.radio(key="factor_mode").set_value("基础因子自由诊断").run(timeout=60)
    assert not app.exception
    diag_sel = next(s for s in app.selectbox if s.label == "诊断因子")
    diag_sel.set_value("p3_downside_vol_asym").run(timeout=60)
    assert not app.exception
