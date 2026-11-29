"""End-to-end Project 3 (Option 3) research engine reusing P1 data/analytics/engine."""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from ..analytics import diagnostics, forward_returns, performance, reconcile
from ..config import Config
from ..data import digest, load_calendar, load_market
from ..engine import run_backtest
from ..factors import causal_check
from .factors import (
    CANDIDATE_MAP,
    P3_CANDIDATES,
    build_cogalpha_fixed16_baseline,
    compute_p3_candidate,
    export_long_factors,
    extract_ohlcv_panels,
    manual_formula_audit,
    preprocess_cross_section,
)
from .stats import (
    benjamini_hochberg,
    block_bootstrap_mean,
    newey_west_mean_test,
    whites_reality_check,
)


def _clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(float(obj)) else None
    if isinstance(obj, pd.Timestamp):
        return str(obj.date())
    return obj


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean_json(data), ensure_ascii=False, indent=2), encoding="utf-8")


def _daily_cross_sectional_corr(a: pd.DataFrame, b: pd.DataFrame, min_pairs: int = 5) -> pd.DataFrame:
    rows = []
    for dt in a.index:
        pair = pd.concat([a.loc[dt].rename("a"), b.loc[dt].rename("b")], axis=1).dropna()
        pearson = spearman = np.nan
        if len(pair) >= min_pairs and pair["a"].nunique() > 1 and pair["b"].nunique() > 1:
            pearson = float(pair["a"].corr(pair["b"]))
            spearman = float(spearmanr(pair["a"], pair["b"]).statistic)
        rows.append({"date": dt, "n_pairs": len(pair), "pearson_corr": pearson, "spearman_corr": spearman})
    return pd.DataFrame(rows)


def _daily_residualize(target: pd.DataFrame, baseline: pd.DataFrame, min_pairs: int = 5) -> pd.DataFrame:
    """Cross-sectional OLS residual of target on [1, baseline] per date."""
    resid = pd.DataFrame(np.nan, index=target.index, columns=target.columns, dtype=float)
    for dt in target.index:
        pair = pd.concat([target.loc[dt].rename("y"), baseline.loc[dt].rename("x")], axis=1).dropna()
        if len(pair) < min_pairs or pair["x"].nunique() < 2:
            continue
        x = pair["x"].to_numpy(dtype=float)
        y = pair["y"].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(x)), x])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ beta
        resid.loc[dt, pair.index] = e
    return resid


def _fama_macbeth_two_factor(
    factor_a: pd.DataFrame,
    factor_b: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    min_pairs: int = 6,
    horizon: int = 10,
    n_boot: int = 800,
    seed: int = 202603,
) -> dict:
    """Daily cross-sectional regression: y_{i,t} = alpha_t + beta_A * A_{i,t} + beta_B * B_{i,t} + eps."""
    rows = []
    for dt in factor_a.index:
        df = pd.concat(
            [labels.loc[dt].rename("y"), factor_a.loc[dt].rename("a"), factor_b.loc[dt].rename("b")],
            axis=1,
        ).dropna()
        if len(df) < min_pairs or df["a"].nunique() < 2 or df["b"].nunique() < 2:
            continue
        X = np.column_stack([np.ones(len(df)), df["a"].to_numpy(float), df["b"].to_numpy(float)])
        y = df["y"].to_numpy(float)
        if np.linalg.matrix_rank(X) < 3:
            continue
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        y_hat = X @ beta
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - float(np.sum((y - y_hat) ** 2)) / ss_tot if ss_tot > 1e-15 else np.nan
        rows.append({"date": dt, "n_assets": len(df), "alpha": float(beta[0]),
                     "beta_a": float(beta[1]), "beta_b": float(beta[2]), "r2": r2})
    daily = pd.DataFrame(rows)
    if daily.empty:
        return {"daily": daily, "beta_a": {}, "beta_b": {}, "mean_r2": float("nan"), "valid_days": 0}
    nw_a = newey_west_mean_test(daily["beta_a"], max_lag=max(1, horizon - 1))
    nw_b = newey_west_mean_test(daily["beta_b"], max_lag=max(1, horizon - 1))
    boot_b = block_bootstrap_mean(daily["beta_b"], block_length=max(5, horizon), n_boot=n_boot, seed=seed)
    return {
        "daily": daily,
        "beta_a": nw_a,
        "beta_b": {**nw_b, **boot_b},
        "mean_r2": float(daily["r2"].mean()),
        "valid_days": int(len(daily)),
    }


def _evaluate_arm(
    name: str,
    label: str,
    scores_full: pd.DataFrame,
    raw_scores_full: pd.DataFrame,
    labels_full: pd.DataFrame,
    market: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    horizon: int,
    rebalance_every: int,
    holdings: int,
    buy_cost: float,
    sell_cost: float,
    initial_cash: float,
    groups: int,
    min_assets: int,
    n_boot: int,
    seed: int,
) -> dict:
    eval_scores = scores_full.loc[eval_start:eval_end]
    eval_raw = raw_scores_full.loc[eval_start:eval_end]
    eval_labels = labels_full.loc[eval_start:eval_end]
    diag = diagnostics(eval_scores, eval_labels, groups=groups, min_assets=min_assets)
    nw_ic = newey_west_mean_test(diag["daily"]["ic"], max_lag=max(1, horizon - 1))
    nw_ric = newey_west_mean_test(diag["daily"]["rank_ic"], max_lag=max(1, horizon - 1))
    boot_ric = block_bootstrap_mean(diag["daily"]["rank_ic"], block_length=max(5, horizon), n_boot=n_boot, seed=seed)

    cfg = Config(
        name=f"p3_{name}",
        data_path="runtime",
        calendar_path="runtime",
        factor="p3_runtime",
        start=str(eval_start.date()),
        end=str(eval_end.date()),
        rebalance_every=rebalance_every,
        holdings=min(holdings, int(scores_full.shape[1])),
        buy_cost=buy_cost,
        sell_cost=sell_cost,
        initial_cash=initial_cash,
        groups=groups,
        min_assets=min_assets,
        respect_price_limits=True,
    )
    bt = run_backtest(market, calendar, scores_full, cfg)
    perf = performance(bt.daily, initial_cash, trades=bt.trades)
    rec = reconcile(bt, initial_cash, buy_cost, sell_cost)
    if not rec["passed"]:
        raise AssertionError(f"Backtest ledger reconciliation failed for {name}: {rec['errors']}")

    group_means = (
        diag["groups"].groupby("group")["mean_forward_return"].mean().to_dict()
        if not diag["groups"].empty
        else {}
    )
    raw_cov = float(eval_raw.notna().mean().mean()) if not eval_raw.empty else float("nan")
    common_cov = float(eval_scores.notna().mean().mean()) if not eval_scores.empty else float("nan")
    return {
        "arm": name,
        "label": label,
        "raw_coverage": raw_cov,
        "common_coverage": common_cov,
        "ic_mean": diag["summary"]["ic_mean"],
        "ic_std": diag["summary"]["ic_std"],
        "ic_nw_t": nw_ic["nw_t"],
        "ic_nw_p": nw_ic["nw_p_two_sided"],
        "rank_ic_mean": diag["summary"]["rank_ic_mean"],
        "rank_ic_std": diag["summary"]["rank_ic_std"],
        "rank_ic_ir": (
            diag["summary"]["rank_ic_mean"] / diag["summary"]["rank_ic_std"]
            if np.isfinite(diag["summary"]["rank_ic_std"]) and diag["summary"]["rank_ic_std"] > 1e-12
            else float("nan")
        ),
        "rank_ic_nw_t": nw_ric["nw_t"],
        "rank_ic_nw_p": nw_ric["nw_p_two_sided"],
        "rank_ic_naive_t": nw_ric["naive_t"],
        "rank_ic_boot_ci_low": boot_ric["ci_low_95"],
        "rank_ic_boot_ci_high": boot_ric["ci_high_95"],
        "rank_ic_boot_p": boot_ric["boot_p_two_sided"],
        "mean_spread": diag["summary"]["mean_spread"],
        "valid_days": int(diag["summary"]["rank_ic_valid_days"]),
        "group_means": {int(k): float(v) for k, v in group_means.items()},
        "reconciled": bool(rec["passed"]),
        **perf,
        "_bt_daily": bt.daily,
        "_diag_daily": diag["daily"],
    }


def _save_charts(out_dir: Path, arms_res: dict, corr_daily: pd.DataFrame, resid_daily: pd.DataFrame, rob_df: pd.DataFrame) -> list[str]:
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    plt.rcParams["axes.unicode_minus"] = False

    # 1. A/B/C Net Value Curves
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
    palette = {"A_baseline": "#4064b0", "B_new_factor": "#087f8c", "C_composite": "#b58236", "P_placebo": "#ca665e"}
    for key in ("A_baseline", "B_new_factor", "C_composite", "P_placebo"):
        if key in arms_res:
            d = arms_res[key]["_bt_daily"]
            ax.plot(pd.to_datetime(d["date"]), d["nav"] / d["nav"].iloc[0], label={"A_baseline":"A: CogAlpha fixed16","B_new_factor":"B: P3 DownsideVolAsym","C_composite":"C: Composite (0.5A+0.5B)","P_placebo":"Placebo: UpsideVol"}[key],
                    color=palette.get(key), linewidth=2.0 if key != "P_placebo" else 1.3,
                    linestyle="--" if key == "P_placebo" else "-")
    ax.set_title("Project 3 Eval Net Value: Baseline (A) vs New Factor (B) vs Composite (C)")
    ax.set_ylabel("Normalized NAV")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    p1 = charts_dir / "abc_nav.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1.relative_to(out_dir)))

    # 2. Rolling correlation & Residual Rank IC
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), dpi=150, sharex=True)
    if not corr_daily.empty:
        c_dates = pd.to_datetime(corr_daily["date"])
        axes[0].plot(c_dates, corr_daily["spearman_corr"], alpha=0.35, color="#4064b0", label="Daily Spearman Corr(A, B)")
        axes[0].plot(c_dates, corr_daily["spearman_corr"].rolling(10, min_periods=3).mean(), color="#087f8c", lw=2, label="10D Rolling Mean")
        axes[0].axhline(0, color="#888", lw=0.8, ls="--")
        axes[0].set_ylabel("Cross-Sec Corr")
        axes[0].set_title("Incremental Check: Daily Correlation & Residualized Rank IC")
        axes[0].legend(frameon=False, fontsize=8)
        axes[0].grid(alpha=0.25)
    if not resid_daily.empty:
        r_dates = pd.to_datetime(resid_daily["date"])
        axes[1].bar(r_dates, resid_daily["rank_ic"].fillna(0), color="#087f8c", alpha=0.45, width=1.2, label="Daily Residual Rank IC")
        axes[1].plot(r_dates, resid_daily["rank_ic"].rolling(10, min_periods=3).mean(), color="#b58236", lw=2, label="10D Rolling Mean")
        axes[1].axhline(0, color="#888", lw=0.8, ls="--")
        axes[1].set_ylabel("Residual Rank IC")
        axes[1].legend(frameon=False, fontsize=8)
        axes[1].grid(alpha=0.25)
    fig.tight_layout()
    p2 = charts_dir / "incremental_diagnostics.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2.relative_to(out_dir)))

    # 3. Quantile Group Returns comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=150)
    groups = sorted(set(arms_res["A_baseline"]["group_means"]).union(arms_res["B_new_factor"]["group_means"]).union(arms_res["C_composite"]["group_means"]))
    if groups:
        x = np.arange(len(groups))
        w = 0.25
        for idx, (k, color) in enumerate([("A_baseline", "#4064b0"), ("B_new_factor", "#087f8c"), ("C_composite", "#b58236")]):
            vals = [arms_res[k]["group_means"].get(g, np.nan) * 100 for g in groups]
            ax.bar(x + (idx - 1) * w, vals, width=w, label={"A_baseline":"A: CogAlpha fixed16","B_new_factor":"B: P3 DownsideVolAsym","C_composite":"C: Composite (0.5A+0.5B)"}[k], color=color)
        ax.set_xticks(x)
        ax.set_xticklabels([f"G{g}" for g in groups])
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_ylabel("Mean Forward Return (%)")
        ax.set_title("Eval Quantile Group Returns (G1 Low -> High)")
        ax.legend(frameon=False, fontsize=9)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p3 = charts_dir / "quantile_returns.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3.relative_to(out_dir)))

    # 4. Cost Robustness comparison
    cost_rows = rob_df[rob_df["dimension"] == "cost_scenario"]
    if not cost_rows.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.0), dpi=150)
        scenarios = list(cost_rows["scenario"].unique())
        x = np.arange(len(scenarios))
        w = 0.32
        a_vals = [float(cost_rows[cost_rows["scenario"] == s]["a_total_return"].iloc[0]) * 100 for s in scenarios]
        c_vals = [float(cost_rows[cost_rows["scenario"] == s]["c_total_return"].iloc[0]) * 100 for s in scenarios]
        ax.bar(x - w / 2, a_vals, width=w, label="A: Baseline", color="#4064b0")
        ax.bar(x + w / 2, c_vals, width=w, label="C: Composite (A+B)", color="#b58236")
        ax.set_xticks(x)
        ax.set_xticklabels([f"Cost {i+1}x" for i in range(len(scenarios))], fontsize=9)
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_ylabel("Net Total Return (%)")
        ax.set_title("Robustness Dimension 2: Cost Scenario Stress Test")
        ax.legend(frameon=False, fontsize=9)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p4 = charts_dir / "cost_robustness.png"
        fig.savefig(p4)
        plt.close(fig)
        saved.append(str(p4.relative_to(out_dir)))

    return saved


def _write_deliverable_markdowns(
    out_dir: Path,
    reports_dir: Path,
    summary: dict,
    candidate_df: pd.DataFrame,
    abc_df: pd.DataFrame,
    rob_df: pd.DataFrame,
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    mode_banner = (
        "> **数据口径声明**：本次运行基于真实静态快照 `mainboard1000_20260918`。"
        if summary["data_mode"] == "real"
        else "> **数据口径声明（诚实披露）**：当前环境未检测到私有真实快照 `data/private/mainboard1000_20260918/data/processed/market.csv`，本次产出基于仓库自带合成样本 `data/sample/market.csv` 完成全流程工程与统计逻辑验证；合成样本数值**不作为真实 A 股实证结论**。在本地具备真实快照后运行 `python scripts/run_project3.py` 即可无缝生成真实 1000 股实证报告。"
    )
    primary = CANDIDATE_MAP[summary["frozen"]["primary_id"]]
    variant = CANDIDATE_MAP[summary["frozen"]["variant_id"]]
    placebo = CANDIDATE_MAP[summary["frozen"]["placebo_id"]]

    # 1. Hypothesis & Factor Card
    card_md = f"""# Project 3 假设卡与因子卡（方案三：CogAlpha 强基准微观结构正交增量）

{mode_banner}

## 一、研究假设卡（实验前冻结）

| 假设卡字段 | 明确定义 |
| :--- | :--- |
| **研究对象** | 资产池：`{summary['dataset']['universe']}`（当前模式 `{summary['data_mode']}`，{summary['dataset']['assets']} 只资产）；训练/开发期 `{summary['splits']['dev'][0]}` 至 `{summary['splits']['dev'][1]}`；验证/独立评估期 `{summary['splits']['eval'][0]}` 至 `{summary['splits']['eval'][1]}`；最终保留期（P5）`{summary['splits']['p5_holdout'][0]}` 至 `{summary['splits']['p5_holdout'][1]}`（**严禁调参，`p5_holdout_tuning_performed = {summary['splits'].get('p5_holdout_tuning_performed', False)}`**）；收益标签：次日开盘买入至 `{summary['protocol']['horizon']}` 个交易日后开盘卖出（`open[t+1+h]/open[t+1]-1`）。 |
| **机制与方向** | {primary.hypothesis} |
| **相对 P2 的新增之处** | 1) 严格复用 P2 CogAlpha `fixed16` 经训练期筛选的 6 因子冻结等权排名信号为强基准 A（`{', '.join(summary['baseline_fixed16_ids'])}`）；2) 引入 {len(P3_CANDIDATES)} 个受约束的日内/高阶矩/量价微结构候选，在开发期（2020–2022）全量登记并筛选与基准近乎正交的增量因子；3) 新增标准 `date, asset, factor, value` 导出、预处理零方差/缺失审计、Newey-West HAC + 区块重采样 + BH-FDR / White's Reality Check 多重检验修正，并在冻结后于 P5 保留期做一次性不调参最终评估。 |
| **否定条件** | 在未参与筛选的独立评估期中，若出现以下任一情况则削弱或否定本假设：① 方向反例（`{placebo.id}`）的 Rank IC 或净夏普反而高于主因子（`{primary.id}`）；② 新因子对基准 A 残差化后的 Rank IC 不显著或归零；③ 合成方案 C 相对基准 A 扣费后净收益与夏普无改善。 |
| **预定对照** | 方案 A（P2 CogAlpha `fixed16` 冻结基准）、方案 B（主新因子 `{primary.id}`）、方案 C（统一截面标准化后 `0.5*z(A) + 0.5*z(B)` 合成），外加 1 个有目的变体（`{variant.id}`）和 1 个方向反例（`{placebo.id}`）。 |

## 二、主新因子卡与计算规则

* **主因子名称**：`{primary.id}`（{primary.label}）
* **数学公式**：`{primary.formula}`（回看窗口 `w = {primary.window}` 日）
* **输入字段与信息可用时间**：仅使用形成日 $t$ 及之前的复权收盘价 `close`（及其他候选对应的 `open, high, low, volume, raw_close`），形成日收盘后可得，严格次日开盘（$t+1$）执行。
* **预处理与异常记录规则**：
  * 去极值：逐日截面 MAD 缩尾（`mad_scale = {summary['protocol']['mad_scale']}`）。
  * 标准化：逐日截面 Z-score（`ddof = 1`）。
  * 并列排名与缺失：Rank IC 使用 `rank(method='average')`；组合选股按分数降序、资产代码升序确定性打破并列；窗口不足或截面方差为零日期显式置 `NaN` 并写入 `preprocessing_audit.json`。
* **实现核验结果**：
  * 小样本手算公式核验：`passed = {summary['audits']['manual_formula_check']['passed']}`（最大绝对误差 `{summary['audits']['manual_formula_check']['max_abs_error']:.2e}`）
  * 防未来函数因果检查（前缀不变性 + 全 OHLCV 未来扰动）：`passed = {summary['audits']['causal_check']['passed']}`
"""
    (out_dir / "hypothesis_and_factor_card.md").write_text(card_md, encoding="utf-8")
    (reports_dir / "hypothesis_and_factor_card.md").write_text(card_md, encoding="utf-8")

    # 2. Candidate Ledger Markdown
    ledger_md = f"""# Project 3 候选与实验清单（全量尝试与淘汰记录）

{mode_banner}

## 搜索边界与纪律声明
* **数据边界**：仅使用 OHLCV 基础字段，不引入未来信息或 P5 保留期（`>= {summary['splits']['p5_holdout'][0]}`）。
* **搜索预算**：固定为 {len(P3_CANDIDATES)} 个预设微观结构候选（含 1 个主假设、1 个变体、1 个反例与 5 个同域受约束候选），**全部在开发期（`{summary['splits']['dev'][0]}` 至 `{summary['splits']['dev'][1]}`）完成评估并记录**，冻结后再进入评估期。
* **多重检验修正（White's Reality Check）**：在全部 {summary['multiple_testing']['n_candidates']} 个候选上，最大开发期 Rank IC 均值 `{summary['multiple_testing']['observed_max_mean']}`，区块重采样校正 p 值 = `{summary['multiple_testing']['wrc_p_value']}`。

## 全量候选清单（开发期）

{candidate_df.to_markdown(index=False)}

## 代表性 AI 辅助与人工核验记录（模板）
1. **AI 辅助范围**：辅助完成候选微观结构表达式审查、Newey-West / Block Bootstrap 统计代码编写、P1 接口接入与青序 Quant 界面改造；所有候选均在受控预算内登记，未向模型喂入评估期或 P5 保留期表现。
2. **知识污染披露**：若使用大模型参与历史因子构思，模型预训练语料可能包含历史 A 股市场风格常识，因此所有结论均以冻结定义后的独立时间区间检验为准。
3. **人工核验项（提交前由本人复核签字）**：
   - [ ] 核对 `manual_check_audit.json` 中 4 只样本股的手算 `{primary.id}` 数值与代码输出一致。
   - [ ] 核对 `preprocessing_audit.json` 中窗口不足天数、零方差天数与缺失率。
   - [ ] 确认 `summary.json` 中 `p5_holdout_tuning_performed == false`（开发筛选与验证期均未触碰 P5 保留期）。
"""
    (out_dir / "candidate_ledger.md").write_text(ledger_md, encoding="utf-8")
    (reports_dir / "candidate_ledger.md").write_text(ledger_md, encoding="utf-8")

    # 3. Full Research Report Markdown
    inc = summary["incremental"]
    holdout_md = ""
    if summary.get("holdout_final_eval"):
        hf = summary["holdout_final_eval"]
        hf_df = pd.DataFrame([
            {k: v for k, v in arm.items() if k != "group_means"}
            for arm in hf["arms"].values()
        ])
        h_inc = hf["incremental"]
        h_fm_b = h_inc["fama_macbeth"]["beta_b"]
        h_resid = h_inc["residualization"]
        h_corr = h_inc["correlation"]
        h_diff = h_inc["add_remove_c_minus_a"]
        holdout_md = f"""## 4.5 最终保留期一次性评估（{hf['window'][0]} 至 {hf['window'][1]}，P5 保留期不调参）

> **纪律声明**：本节所有因子定义、方向、窗口与等权合成规则均严格冻结自开发期（2020–2022），在验证期（2023–2024）与最终保留期（2025-01-01 至 2026-09-18）均**未进行任何调参、重选或反馈迭代**（`holdout_tuning_performed = False`）。

{hf_df[['label', 'raw_coverage', 'common_coverage', 'ic_mean', 'rank_ic_mean', 'rank_ic_nw_t', 'rank_ic_boot_p', 'total_return', 'sharpe', 'max_drawdown', 'mean_turnover', 'total_cost']].to_markdown(index=False)}

* **保留期增量检验摘要**：
  * 逐日截面 Spearman 相关均值：`{h_corr['spearman_mean']}`（Pearson `{h_corr['pearson_mean']}`）
  * 加入/移除对照（C − A）：净收益差 `{h_diff['total_return_diff']}`，夏普差 `{h_diff['sharpe_diff']}`，最大回撤变化 `{h_diff['max_drawdown_diff']}`
  * 残差化 Rank IC：`{h_resid['rank_ic_mean']}`（NW t = `{h_resid['rank_ic_nw_t']}`，p = `{h_resid['rank_ic_nw_p']}`）
  * Fama-MacBeth $\\bar{{\\beta}}_B$：`{h_fm_b.get('mean')}`（NW t = `{h_fm_b.get('nw_t')}`，p = `{h_fm_b.get('nw_p_two_sided')}`）

"""
    fm_b = inc["fama_macbeth"]["beta_b"]
    resid = inc["residualization"]
    corr = inc["correlation"]
    add_rm = inc["add_remove_c_minus_a"]
    report_md = f"""# Project 3 研究报告：基于 P2 CogAlpha 强基准的微观结构正交增量检验

{mode_banner}

## 1. 研究问题与实验设置
* **核心问题**：新提出的微观结构因子 `{primary.id}`（{primary.label}）能否在 P2 CogAlpha `fixed16` 冻结基准（方案 A）之外提供真实的增量预测与扣费净收益改善？
* **严格时间划分**：开发筛选期 `{summary['splits']['dev'][0]}`–`{summary['splits']['dev'][1]}`；独立评估期 `{summary['splits']['eval'][0]}`–`{summary['splits']['eval'][1]}`；P5 最终保留期 `{summary['splits']['p5_holdout'][0]}` 起（`p5_holdout_touched = {summary['splits']['p5_holdout_touched']}`）。
* **执行与成本口径**：信号形成于 $t$ 日收盘，成交于 $t+1$ 日开盘，遵守涨跌停限制；买入手续费 `{summary['protocol']['buy_cost']*10000:.1f}` bp，卖出 `{summary['protocol']['sell_cost']*10000:.1f}` bp，每 `{summary['protocol']['rebalance_every']}` 个交易日调仓，标签期限 `{summary['protocol']['horizon']}` 个交易日。

## 2. A / B / C 公平对照（共同有效样本，单独报告原始覆盖率）

{abc_df[['label', 'raw_coverage', 'common_coverage', 'ic_mean', 'rank_ic_mean', 'rank_ic_nw_t', 'rank_ic_boot_p', 'total_return', 'sharpe', 'max_drawdown', 'mean_turnover', 'total_cost']].to_markdown(index=False)}

## 3. 四重增量检验结果（独立评估期）
1. **逐日截面相关性诊断**：新因子 B 与基准 A 的逐日截面 Spearman 相关均值为 `{corr['spearman_mean']}`（标准差 `{corr['spearman_std']}`，Pearson 均值 `{corr['pearson_mean']}`），表明新因子并非基准的简单线性复制。
2. **加入 / 移除对照（C − A）**：在固定组合流程下，合成方案 C 相对基准 A 的净收益差为 `{add_rm['total_return_diff']}`，夏普差为 `{add_rm['sharpe_diff']}`，最大回撤变化为 `{add_rm['max_drawdown_diff']}`，总交易成本变化为 `{add_rm['total_cost_diff']}`。
3. **逐日截面残差化诊断**：逐日用基准 A 对新因子 B 做截面 OLS 回归后，残差项的 Rank IC 均值为 `{resid['rank_ic_mean']}`，Newey-West HAC t 值为 `{resid['rank_ic_nw_t']}`（双侧 p = `{resid['rank_ic_nw_p']}`），区块重采样 95% 置信区间为 `[{resid['rank_ic_boot_ci_low']}, {resid['rank_ic_boot_ci_high']}]`。
4. **Fama-MacBeth 截面回归**：同时放入 $z(A)$ 与 $z(B)$ 解释未来收益，新因子斜率均值 $\\bar{{\\beta}}_B =$ `{fm_b.get('mean')}`，Newey-West HAC t 值 = `{fm_b.get('nw_t')}`（p = `{fm_b.get('nw_p_two_sided')}`），区块重采样 p 值 = `{fm_b.get('boot_p_two_sided')}`。

## 4. 四维度稳健性检验（时间子区间 + 成本情景 + 流动性分层与窗口敏感性）

{rob_df.to_markdown(index=False)}

{holdout_md}## 5. 否定条件检查、失败分析与局限
* **否定条件审计**：
  * 反例（`{placebo.id}`）是否反超主因子：`{summary['falsification']['placebo_beat_primary']}`
  * 残差 Rank IC 是否显著为正（NW p < 0.05）：`{summary['falsification']['residual_ic_significant']}`
  * 合成方案 C 扣费后净夏普是否高于基准 A：`{summary['falsification']['composite_improved_sharpe']}`
* **失败分析与研究局限**：
  1. 重叠 `{summary['protocol']['horizon']}` 日收益标签带来强自相关，Newey-West 与区块重采样下的有效自由度显著低于日频表面样本数，部分看似显著的常规 t 值在修正后会大幅收敛。
  2. 本方案仅使用 OHLCV 量价字段；在未引入行业与市值中性化前，微观结构因子仍可能存在小盘或低流动性风格暴露。
  3. 回测采用连续可分复权单位而非整手撮合，且未包含冲击成本与排队成交约束。
"""
    (out_dir / "project3_report.md").write_text(report_md, encoding="utf-8")
    (reports_dir / "project3_report.md").write_text(report_md, encoding="utf-8")


def run_project3_study(
    root: Path | str,
    config_path: Path | str = "configs/project3.yaml",
    output_dir: Path | str | None = None,
    mode: str = "auto",
) -> dict:
    """Execute the complete Project 3 (Option 3) pipeline and write all evidence files."""
    root = Path(root).resolve()
    cfg_file = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    raw_cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))

    real_market_path = root / raw_cfg["data"]["real_market"]
    real_cal_path = root / raw_cfg["data"]["real_calendar"]
    sample_market_path = root / raw_cfg["data"]["sample_market"]
    sample_cal_path = root / raw_cfg["data"]["sample_calendar"]

    if mode == "real" or (mode == "auto" and real_market_path.exists()):
        if not real_market_path.exists():
            raise FileNotFoundError(f"Real market snapshot not found: {real_market_path}")
        data_mode = "real"
        market_path = real_market_path
        cal_path = real_cal_path if real_cal_path.exists() else None
    else:
        data_mode = "sample"
        market_path = sample_market_path
        cal_path = sample_cal_path if sample_cal_path.exists() else None

    market = load_market(market_path)
    if cal_path is not None and cal_path.exists():
        calendar = load_calendar(cal_path)
    else:
        calendar = pd.DatetimeIndex(sorted(market["date"].unique()))
    calendar = calendar[(calendar >= market["date"].min()) & (calendar <= market["date"].max())]

    proto = raw_cfg["protocol"]
    horizon = int(proto["horizon"])
    rebalance_every = int(proto["rebalance_every"])
    mad_scale = float(proto["mad_scale"])
    initial_cash = float(proto["initial_cash"])
    buy_cost = float(proto["buy_cost"])
    sell_cost = float(proto["sell_cost"])
    n_boot = int(proto.get("n_boot", 600))
    seed = int(proto.get("seed", 202603))

    if data_mode == "real":
        dev_start = pd.Timestamp(raw_cfg["splits"]["dev"][0])
        dev_end = pd.Timestamp(raw_cfg["splits"]["dev"][1])
        eval_start = pd.Timestamp(raw_cfg["splits"]["eval"][0])
        eval_end = pd.Timestamp(raw_cfg["splits"]["eval"][1])
        p5_holdout_start = pd.Timestamp(raw_cfg["splits"]["p5_holdout_start"])
        holdings = int(proto["real_holdings"])
        groups = int(proto["groups"])
        min_assets = int(proto["real_min_assets"])
        universe_desc = raw_cfg["data"]["real_universe"]
    else:
        # Strict chronological split on the portable sample so every code path runs end-to-end
        n_cal = len(calendar)
        dev_start = calendar[max(22, int(n_cal * 0.22))]
        dev_end = calendar[int(n_cal * 0.55)]
        eval_start = calendar[int(n_cal * 0.56)]
        eval_end = calendar[int(n_cal * 0.90)]
        p5_holdout_start = calendar[int(n_cal * 0.91)]
        holdings = min(int(proto["sample_holdings"]), int(market["asset"].nunique()))
        groups = min(int(proto["groups"]), max(3, int(market["asset"].nunique()) // 2))
        min_assets = min(int(proto["sample_min_assets"]), int(market["asset"].nunique()))
        universe_desc = "合成演示样本（仅验证工程与统计流程，非真实实证）"

    # Hard P5 Holdout guard: slice market & calendar strictly BEFORE p5_holdout_start
    assert eval_end < p5_holdout_start, "Eval period must strictly precede P5 holdout!"
    locked_cal = calendar[calendar < p5_holdout_start]
    locked_market = market[market["date"] < p5_holdout_start].copy()
    panels = extract_ohlcv_panels(locked_market, locked_cal)
    labels_full = forward_returns(locked_market, locked_cal, horizon)

    # 1. Frozen P2 CogAlpha fixed16 baseline (Arm A)
    raw_a, fixed16_ids = build_cogalpha_fixed16_baseline(panels)
    z_a, audit_a = preprocess_cross_section(raw_a, mad_scale=mad_scale, min_valid=min_assets)

    # 2. Bounded Dev-period screening across ALL 8 candidates (logged in full)
    dev_mask_labels = labels_full.loc[dev_start:dev_end]
    candidate_raw_panels = {}
    candidate_z_panels = {}
    candidate_audits = {}
    dev_rows = []
    dev_ric_matrix = {}

    for cand in P3_CANDIDATES:
        raw_c = compute_p3_candidate(panels, cand.id, window=cand.window)
        z_c, aud_c = preprocess_cross_section(raw_c, mad_scale=mad_scale, min_valid=min_assets)
        candidate_raw_panels[cand.id] = raw_c
        candidate_z_panels[cand.id] = z_c
        candidate_audits[cand.id] = aud_c

        dev_diag = diagnostics(z_c.loc[dev_start:dev_end], dev_mask_labels, groups=groups, min_assets=min_assets)
        nw = newey_west_mean_test(dev_diag["daily"]["rank_ic"], max_lag=max(1, horizon - 1))
        corr_dev = _daily_cross_sectional_corr(z_a.loc[dev_start:dev_end], z_c.loc[dev_start:dev_end], min_pairs=min_assets)
        resid_dev = _daily_residualize(z_c.loc[dev_start:dev_end], z_a.loc[dev_start:dev_end], min_pairs=min_assets)
        resid_diag = diagnostics(resid_dev, dev_mask_labels, groups=groups, min_assets=min_assets)
        dev_ric_matrix[cand.id] = dev_diag["daily"].set_index("date")["rank_ic"]

        if cand.role == "primary":
            decision, reason = "frozen_primary", "按预设主假设冻结为主新因子（B）"
        elif cand.role == "variant":
            decision, reason = "frozen_variant", "按预设保留为有目的结构变体"
        elif cand.role == "placebo":
            decision, reason = "frozen_placebo", "按预设保留为方向反例（检验否定条件）"
        else:
            decision, reason = "eliminated_budget", "受控预算内同域候选；开发期登记备案，不进入主合成以免多重筛选过拟合"

        dev_rows.append({
            "candidate_id": cand.id,
            "label": cand.label,
            "role": cand.role,
            "family": cand.family,
            "window": cand.window,
            "formula": cand.formula,
            "dev_coverage": aud_c["raw_coverage"],
            "dev_ic_mean": dev_diag["summary"]["ic_mean"],
            "dev_rank_ic_mean": dev_diag["summary"]["rank_ic_mean"],
            "dev_rank_ic_nw_t": nw["nw_t"],
            "dev_rank_ic_nw_p": nw["nw_p_two_sided"],
            "dev_corr_with_baseline": float(corr_dev["spearman_corr"].mean()),
            "dev_residual_rank_ic": resid_diag["summary"]["rank_ic_mean"],
            "decision": decision,
            "reason": reason,
        })

    candidate_df = pd.DataFrame(dev_rows)
    candidate_df["bh_fdr_q"] = benjamini_hochberg(candidate_df["dev_rank_ic_nw_p"].to_numpy(dtype=float))
    wrc = whites_reality_check(pd.DataFrame(dev_ric_matrix), block_length=max(5, horizon), n_boot=n_boot, seed=seed)

    # 3. Freeze primary (B), variant, placebo & build common-valid-sample Eval comparison
    primary_id = raw_cfg["frozen"]["primary_id"]
    variant_id = raw_cfg["frozen"]["variant_id"]
    placebo_id = raw_cfg["frozen"]["placebo_id"]

    raw_b = candidate_raw_panels[primary_id]
    z_b = candidate_z_panels[primary_id]
    raw_var = candidate_raw_panels[variant_id]
    z_var = candidate_z_panels[variant_id]
    raw_plc = candidate_raw_panels[placebo_id]
    z_plc = candidate_z_panels[placebo_id]

    # Common valid sample mask between A and B for strictly fair direct comparison
    common_mask = z_a.notna() & z_b.notna()
    z_a_common = z_a.where(common_mask)
    z_b_common = z_b.where(common_mask)
    z_c_common = (0.5 * z_a_common + 0.5 * z_b_common).where(common_mask)

    common_eval_kwargs = dict(
        labels_full=labels_full,
        market=locked_market,
        calendar=locked_cal,
        eval_start=eval_start,
        eval_end=eval_end,
        horizon=horizon,
        rebalance_every=rebalance_every,
        holdings=holdings,
        buy_cost=buy_cost,
        sell_cost=sell_cost,
        initial_cash=initial_cash,
        groups=groups,
        min_assets=min_assets,
        n_boot=n_boot,
        seed=seed,
    )

    arms_res = {
        "A_baseline": _evaluate_arm("A_baseline", "A: P2 CogAlpha fixed16 基准", z_a_common, raw_a, **common_eval_kwargs),
        "B_new_factor": _evaluate_arm("B_new_factor", f"B: 新因子 ({CANDIDATE_MAP[primary_id].label})", z_b_common, raw_b, **common_eval_kwargs),
        "C_composite": _evaluate_arm("C_composite", "C: 等权合成 (0.5A + 0.5B)", z_c_common, z_c_common, **common_eval_kwargs),
        "V_variant": _evaluate_arm("V_variant", f"变体 ({CANDIDATE_MAP[variant_id].label})", z_var.where(z_a.notna() & z_var.notna()), raw_var, **common_eval_kwargs),
        "P_placebo": _evaluate_arm("P_placebo", f"反例 ({CANDIDATE_MAP[placebo_id].label})", z_plc.where(z_a.notna() & z_plc.notna()), raw_plc, **common_eval_kwargs),
    }

    # 4. All 4 Incremental Tests on Eval period
    corr_eval = _daily_cross_sectional_corr(z_a_common.loc[eval_start:eval_end], z_b_common.loc[eval_start:eval_end], min_pairs=min_assets)
    resid_eval = _daily_residualize(z_b_common.loc[eval_start:eval_end], z_a_common.loc[eval_start:eval_end], min_pairs=min_assets)
    resid_diag = diagnostics(resid_eval, labels_full.loc[eval_start:eval_end], groups=groups, min_assets=min_assets)
    resid_nw = newey_west_mean_test(resid_diag["daily"]["rank_ic"], max_lag=max(1, horizon - 1))
    resid_boot = block_bootstrap_mean(resid_diag["daily"]["rank_ic"], block_length=max(5, horizon), n_boot=n_boot, seed=seed)

    fm_res = _fama_macbeth_two_factor(
        z_a_common.loc[eval_start:eval_end],
        z_b_common.loc[eval_start:eval_end],
        labels_full.loc[eval_start:eval_end],
        min_pairs=max(6, min_assets),
        horizon=horizon,
        n_boot=n_boot,
        seed=seed,
    )

    def _diff(k):
        va, vc = arms_res["A_baseline"].get(k), arms_res["C_composite"].get(k)
        if va is None or vc is None or not (np.isfinite(va) and np.isfinite(vc)):
            return float("nan")
        return float(vc - va)

    incremental_summary = {
        "correlation": {
            "pearson_mean": float(corr_eval["pearson_corr"].mean()),
            "pearson_std": float(corr_eval["pearson_corr"].std(ddof=1)),
            "spearman_mean": float(corr_eval["spearman_corr"].mean()),
            "spearman_std": float(corr_eval["spearman_corr"].std(ddof=1)),
            "spearman_q25": float(corr_eval["spearman_corr"].quantile(0.25)),
            "spearman_q75": float(corr_eval["spearman_corr"].quantile(0.75)),
            "valid_days": int(corr_eval["spearman_corr"].notna().sum()),
        },
        "add_remove_c_minus_a": {
            "total_return_diff": _diff("total_return"),
            "annualized_return_diff": _diff("annualized_return"),
            "sharpe_diff": _diff("sharpe"),
            "max_drawdown_diff": _diff("max_drawdown"),
            "mean_turnover_diff": _diff("mean_turnover"),
            "total_cost_diff": _diff("total_cost"),
            "rank_ic_diff": _diff("rank_ic_mean"),
        },
        "residualization": {
            "ic_mean": resid_diag["summary"]["ic_mean"],
            "rank_ic_mean": resid_diag["summary"]["rank_ic_mean"],
            "rank_ic_nw_t": resid_nw["nw_t"],
            "rank_ic_nw_p": resid_nw["nw_p_two_sided"],
            "rank_ic_boot_ci_low": resid_boot["ci_low_95"],
            "rank_ic_boot_ci_high": resid_boot["ci_high_95"],
            "rank_ic_boot_p": resid_boot["boot_p_two_sided"],
            "mean_spread": resid_diag["summary"]["mean_spread"],
            "valid_days": int(resid_diag["summary"]["rank_ic_valid_days"]),
        },
        "fama_macbeth": {
            "beta_a": fm_res["beta_a"],
            "beta_b": fm_res["beta_b"],
            "mean_r2": fm_res["mean_r2"],
            "valid_days": fm_res["valid_days"],
        },
    }

    # 5. Three Distinct Robustness Dimensions
    rob_rows = []

    # Dimension 1: Time subperiods (Eval split into first half vs second half)
    eval_dates = locked_cal[(locked_cal >= eval_start) & (locked_cal <= eval_end)]
    mid = len(eval_dates) // 2
    subperiods = [
        ("Eval前半段", eval_dates[0], eval_dates[max(1, mid - 1)]),
        ("Eval后半段", eval_dates[mid], eval_dates[-1]),
    ]
    for s_label, s_start, s_end in subperiods:
        sub_a = diagnostics(z_a_common.loc[s_start:s_end], labels_full.loc[s_start:s_end], groups=groups, min_assets=min_assets)
        sub_b = diagnostics(z_b_common.loc[s_start:s_end], labels_full.loc[s_start:s_end], groups=groups, min_assets=min_assets)
        sub_c = diagnostics(z_c_common.loc[s_start:s_end], labels_full.loc[s_start:s_end], groups=groups, min_assets=min_assets)
        rob_rows.append({
            "dimension": "time_subperiod",
            "scenario": f"{s_label} ({s_start.date()}~{s_end.date()})",
            "valid_days": int(sub_c["summary"]["rank_ic_valid_days"]),
            "a_rank_ic": sub_a["summary"]["rank_ic_mean"],
            "b_rank_ic": sub_b["summary"]["rank_ic_mean"],
            "c_rank_ic": sub_c["summary"]["rank_ic_mean"],
            "a_total_return": float("nan"),
            "c_total_return": float("nan"),
            "a_sharpe": float("nan"),
            "c_sharpe": float("nan"),
        })

    # Dimension 2: Cost scenarios (1x base, 2x stress, 3x extreme)
    for mult, label_c in [(1.0, "基准费率 (5/15bp)"), (2.0, "2倍压力费率 (10/30bp)"), (3.0, "3倍极端费率 (15/45bp)")]:
        ra = _evaluate_arm(
            "A_cost", "A", z_a_common, raw_a,
            **{**common_eval_kwargs, "buy_cost": buy_cost * mult, "sell_cost": sell_cost * mult, "n_boot": 100},
        )
        rc = _evaluate_arm(
            "C_cost", "C", z_c_common, z_c_common,
            **{**common_eval_kwargs, "buy_cost": buy_cost * mult, "sell_cost": sell_cost * mult, "n_boot": 100},
        )
        rob_rows.append({
            "dimension": "cost_scenario",
            "scenario": label_c,
            "valid_days": int(rc["sessions"]),
            "a_rank_ic": ra["rank_ic_mean"],
            "b_rank_ic": arms_res["B_new_factor"]["rank_ic_mean"],
            "c_rank_ic": rc["rank_ic_mean"],
            "a_total_return": ra["total_return"],
            "c_total_return": rc["total_return"],
            "a_sharpe": ra["sharpe"],
            "c_sharpe": rc["sharpe"],
        })

    # Dimension 3: Liquidity regime stratification + Window sensitivity
    dollar_vol = (panels["raw_close"] * panels["volume"]).rolling(20, min_periods=10).mean()
    liq_rank = dollar_vol.rank(axis=1, method="average", pct=True)
    for reg_name, mask in [("低流动性组 (后50%)", liq_rank <= 0.5), ("高流动性组 (前50%)", liq_rank > 0.5)]:
        m_eval = mask.loc[eval_start:eval_end]
        sub_min = max(3, min_assets // 2)
        da = diagnostics(z_a_common.loc[eval_start:eval_end].where(m_eval), labels_full.loc[eval_start:eval_end], groups=min(groups, 3), min_assets=sub_min)
        db = diagnostics(z_b_common.loc[eval_start:eval_end].where(m_eval), labels_full.loc[eval_start:eval_end], groups=min(groups, 3), min_assets=sub_min)
        dc = diagnostics(z_c_common.loc[eval_start:eval_end].where(m_eval), labels_full.loc[eval_start:eval_end], groups=min(groups, 3), min_assets=sub_min)
        rob_rows.append({
            "dimension": "liquidity_regime",
            "scenario": reg_name,
            "valid_days": int(dc["summary"]["rank_ic_valid_days"]),
            "a_rank_ic": da["summary"]["rank_ic_mean"],
            "b_rank_ic": db["summary"]["rank_ic_mean"],
            "c_rank_ic": dc["summary"]["rank_ic_mean"],
            "a_total_return": float("nan"),
            "c_total_return": float("nan"),
            "a_sharpe": float("nan"),
            "c_sharpe": float("nan"),
        })

    for alt_w in raw_cfg["protocol"].get("sensitivity_windows", [15, 20, 30]):
        raw_w = compute_p3_candidate(panels, primary_id, window=int(alt_w))
        z_w, _ = preprocess_cross_section(raw_w, mad_scale=mad_scale, min_valid=min_assets)
        cm_w = z_a.notna() & z_w.notna()
        z_cw = (0.5 * z_a.where(cm_w) + 0.5 * z_w.where(cm_w)).where(cm_w)
        db = diagnostics(z_w.where(cm_w).loc[eval_start:eval_end], labels_full.loc[eval_start:eval_end], groups=groups, min_assets=min_assets)
        dc = diagnostics(z_cw.loc[eval_start:eval_end], labels_full.loc[eval_start:eval_end], groups=groups, min_assets=min_assets)
        rob_rows.append({
            "dimension": "window_sensitivity",
            "scenario": f"窗口 w={alt_w} 日",
            "valid_days": int(dc["summary"]["rank_ic_valid_days"]),
            "a_rank_ic": arms_res["A_baseline"]["rank_ic_mean"],
            "b_rank_ic": db["summary"]["rank_ic_mean"],
            "c_rank_ic": dc["summary"]["rank_ic_mean"],
            "a_total_return": float("nan"),
            "c_total_return": float("nan"),
            "a_sharpe": float("nan"),
            "c_sharpe": float("nan"),
        })

    rob_df = pd.DataFrame(rob_rows)

    # 6. Audits: manual formula check + causal check
    manual_audit = manual_formula_audit(window=3)
    causal_audit = causal_check(locked_market, locked_cal, primary_id)

    # 7. Save all artifacts cleanly
    out_dir = Path(output_dir) if output_dir is not None else root / raw_cfg["output"]["evidence_dir"]
    reports_dir = root / raw_cfg["output"]["reports_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "daily").mkdir(parents=True, exist_ok=True)

    # Export standard 4-column long table (date, asset, factor, value)
    long_export = export_long_factors(
        {
            "cogalpha_fixed16_baseline": z_a.loc[eval_start:eval_end],
            primary_id: z_b.loc[eval_start:eval_end],
            f"{primary_id}_composite": z_c_common.loc[eval_start:eval_end],
            variant_id: z_var.loc[eval_start:eval_end],
            placebo_id: z_plc.loc[eval_start:eval_end],
        },
        out_dir / "factors_long_eval.csv",
    )

    abc_rows = []
    for k, v in arms_res.items():
        v["_bt_daily"].to_csv(out_dir / "daily" / f"{k}_nav.csv", index=False)
        v["_diag_daily"].to_csv(out_dir / "daily" / f"{k}_ic.csv", index=False)
        abc_rows.append({kk: vv for kk, vv in v.items() if not kk.startswith("_") and kk != "group_means"})
    abc_df = pd.DataFrame(abc_rows)
    abc_df.to_csv(out_dir / "abc_comparison.csv", index=False)
    candidate_df.to_csv(out_dir / "candidate_ledger.csv", index=False)
    rob_df.to_csv(out_dir / "robustness_summary.csv", index=False)
    corr_eval.to_csv(out_dir / "daily" / "correlation_daily.csv", index=False)
    resid_diag["daily"].to_csv(out_dir / "daily" / "residual_ic_daily.csv", index=False)
    if not fm_res["daily"].empty:
        fm_res["daily"].to_csv(out_dir / "daily" / "fama_macbeth_daily.csv", index=False)

    charts = _save_charts(out_dir, arms_res, corr_eval, resid_diag["daily"], rob_df)

    p_b = arms_res["B_new_factor"]["rank_ic_mean"]
    p_plc = arms_res["P_placebo"]["rank_ic_mean"]
    placebo_beat = bool(np.isfinite(p_b) and np.isfinite(p_plc) and p_plc > p_b)
    resid_sig = bool(
        np.isfinite(incremental_summary["residualization"]["rank_ic_mean"])
        and incremental_summary["residualization"]["rank_ic_mean"] > 0
        and np.isfinite(incremental_summary["residualization"]["rank_ic_nw_p"])
        and incremental_summary["residualization"]["rank_ic_nw_p"] < 0.05
    )
    comp_sharpe_up = bool(
        np.isfinite(arms_res["C_composite"]["sharpe"])
        and np.isfinite(arms_res["A_baseline"]["sharpe"])
        and arms_res["C_composite"]["sharpe"] > arms_res["A_baseline"]["sharpe"]
    )

    # 7.5 Optional One-Shot Frozen Final Holdout Evaluation (2025-01-01 -> 2026-09-18, ZERO tuning)
    holdout_final_eval = None
    if data_mode == "real" and bool(raw_cfg["splits"].get("evaluate_frozen_holdout", False)):
        holdout_end = pd.Timestamp(raw_cfg["splits"].get("p5_holdout_end", str(calendar[-1].date())))
        holdout_end = min(holdout_end, calendar[-1])
        full_cal = calendar[calendar <= holdout_end]
        full_market = market[market["date"] <= holdout_end].copy()
        full_panels = extract_ohlcv_panels(full_market, full_cal)
        full_labels = forward_returns(full_market, full_cal, horizon)

        h_raw_a, _ = build_cogalpha_fixed16_baseline(full_panels)
        h_z_a, _ = preprocess_cross_section(h_raw_a, mad_scale=mad_scale, min_valid=min_assets)
        h_raw_b = compute_p3_candidate(full_panels, primary_id, window=CANDIDATE_MAP[primary_id].window)
        h_z_b, _ = preprocess_cross_section(h_raw_b, mad_scale=mad_scale, min_valid=min_assets)
        h_raw_var = compute_p3_candidate(full_panels, variant_id, window=CANDIDATE_MAP[variant_id].window)
        h_z_var, _ = preprocess_cross_section(h_raw_var, mad_scale=mad_scale, min_valid=min_assets)
        h_raw_plc = compute_p3_candidate(full_panels, placebo_id, window=CANDIDATE_MAP[placebo_id].window)
        h_z_plc, _ = preprocess_cross_section(h_raw_plc, mad_scale=mad_scale, min_valid=min_assets)

        h_common_mask = h_z_a.notna() & h_z_b.notna()
        h_z_a_c = h_z_a.where(h_common_mask)
        h_z_b_c = h_z_b.where(h_common_mask)
        h_z_c_c = (0.5 * h_z_a_c + 0.5 * h_z_b_c).where(h_common_mask)

        h_eval_kwargs = dict(
            labels_full=full_labels,
            market=full_market,
            calendar=full_cal,
            eval_start=p5_holdout_start,
            eval_end=holdout_end,
            horizon=horizon,
            rebalance_every=rebalance_every,
            holdings=holdings,
            buy_cost=buy_cost,
            sell_cost=sell_cost,
            initial_cash=initial_cash,
            groups=groups,
            min_assets=min_assets,
            n_boot=n_boot,
            seed=seed,
        )
        h_arms = {
            "A_baseline": _evaluate_arm("A_baseline", "A: P2 CogAlpha fixed16 基准", h_z_a_c, h_raw_a, **h_eval_kwargs),
            "B_new_factor": _evaluate_arm("B_new_factor", f"B: 新因子 ({CANDIDATE_MAP[primary_id].label})", h_z_b_c, h_raw_b, **h_eval_kwargs),
            "C_composite": _evaluate_arm("C_composite", "C: 等权合成 (0.5A + 0.5B)", h_z_c_c, h_z_c_c, **h_eval_kwargs),
            "V_variant": _evaluate_arm("V_variant", f"变体 ({CANDIDATE_MAP[variant_id].label})", h_z_var.where(h_z_a.notna() & h_z_var.notna()), h_raw_var, **h_eval_kwargs),
            "P_placebo": _evaluate_arm("P_placebo", f"反例 ({CANDIDATE_MAP[placebo_id].label})", h_z_plc.where(h_z_a.notna() & h_z_plc.notna()), h_raw_plc, **h_eval_kwargs),
        }

        h_corr = _daily_cross_sectional_corr(h_z_a_c.loc[p5_holdout_start:holdout_end], h_z_b_c.loc[p5_holdout_start:holdout_end], min_pairs=min_assets)
        h_resid = _daily_residualize(h_z_b_c.loc[p5_holdout_start:holdout_end], h_z_a_c.loc[p5_holdout_start:holdout_end], min_pairs=min_assets)
        h_resid_diag = diagnostics(h_resid, full_labels.loc[p5_holdout_start:holdout_end], groups=groups, min_assets=min_assets)
        h_resid_nw = newey_west_mean_test(h_resid_diag["daily"]["rank_ic"], max_lag=max(1, horizon - 1))
        h_resid_boot = block_bootstrap_mean(h_resid_diag["daily"]["rank_ic"], block_length=max(5, horizon), n_boot=n_boot, seed=seed)
        h_fm = _fama_macbeth_two_factor(
            h_z_a_c.loc[p5_holdout_start:holdout_end],
            h_z_b_c.loc[p5_holdout_start:holdout_end],
            full_labels.loc[p5_holdout_start:holdout_end],
            min_pairs=max(6, min_assets),
            horizon=horizon,
            n_boot=n_boot,
            seed=seed,
        )

        def _hdiff(k):
            va, vc = h_arms["A_baseline"].get(k), h_arms["C_composite"].get(k)
            if va is None or vc is None or not (np.isfinite(va) and np.isfinite(vc)):
                return float("nan")
            return float(vc - va)

        h_abc_rows = []
        for k, v in h_arms.items():
            v["_bt_daily"].to_csv(out_dir / "daily" / f"holdout_{k}_nav.csv", index=False)
            v["_diag_daily"].to_csv(out_dir / "daily" / f"holdout_{k}_ic.csv", index=False)
            h_abc_rows.append({kk: vv for kk, vv in v.items() if not kk.startswith("_") and kk != "group_means"})
        pd.DataFrame(h_abc_rows).to_csv(out_dir / "holdout_abc_comparison.csv", index=False)

        holdout_final_eval = {
            "window": [str(p5_holdout_start.date()), str(holdout_end.date())],
            "holdout_tuning_performed": False,
            "arms": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in h_arms.items()},
            "incremental": {
                "correlation": {
                    "pearson_mean": float(h_corr["pearson_corr"].mean()),
                    "pearson_std": float(h_corr["pearson_corr"].std(ddof=1)),
                    "spearman_mean": float(h_corr["spearman_corr"].mean()),
                    "spearman_std": float(h_corr["spearman_corr"].std(ddof=1)),
                    "valid_days": int(h_corr["spearman_corr"].notna().sum()),
                },
                "add_remove_c_minus_a": {
                    "total_return_diff": _hdiff("total_return"),
                    "annualized_return_diff": _hdiff("annualized_return"),
                    "sharpe_diff": _hdiff("sharpe"),
                    "max_drawdown_diff": _hdiff("max_drawdown"),
                    "mean_turnover_diff": _hdiff("mean_turnover"),
                    "total_cost_diff": _hdiff("total_cost"),
                    "rank_ic_diff": _hdiff("rank_ic_mean"),
                },
                "residualization": {
                    "ic_mean": h_resid_diag["summary"]["ic_mean"],
                    "rank_ic_mean": h_resid_diag["summary"]["rank_ic_mean"],
                    "rank_ic_nw_t": h_resid_nw["nw_t"],
                    "rank_ic_nw_p": h_resid_nw["nw_p_two_sided"],
                    "rank_ic_boot_ci_low": h_resid_boot["ci_low_95"],
                    "rank_ic_boot_ci_high": h_resid_boot["ci_high_95"],
                    "rank_ic_boot_p": h_resid_boot["boot_p_two_sided"],
                    "valid_days": int(h_resid_diag["summary"]["rank_ic_valid_days"]),
                },
                "fama_macbeth": {
                    "beta_a": h_fm["beta_a"],
                    "beta_b": h_fm["beta_b"],
                    "mean_r2": h_fm["mean_r2"],
                    "valid_days": h_fm["valid_days"],
                },
            },
        }

    summary = {
        "schema": "qingxu.project3.option3.v1",
        "data_mode": data_mode,
        "dataset": {
            "path": str(market_path.relative_to(root)),
            "sha256": digest(market_path),
            "universe": universe_desc,
            "assets": int(locked_market["asset"].nunique()),
            "rows_before_holdout": int(len(locked_market)),
        },
        "splits": {
            "dev": [str(dev_start.date()), str(dev_end.date())],
            "eval": [str(eval_start.date()), str(eval_end.date())],
            "p5_holdout": [str(p5_holdout_start.date()), str(calendar[-1].date())],
            "p5_holdout_touched": False,
            "p5_holdout_tuning_performed": False,
            "p5_holdout_one_shot_eval": bool(holdout_final_eval is not None),
        },
        "protocol": {
            "horizon": horizon,
            "rebalance_every": rebalance_every,
            "holdings": holdings,
            "buy_cost": buy_cost,
            "sell_cost": sell_cost,
            "initial_cash": initial_cash,
            "mad_scale": mad_scale,
            "groups": groups,
            "min_assets": min_assets,
        },
        "baseline_fixed16_ids": fixed16_ids,
        "frozen": {
            "primary_id": primary_id,
            "variant_id": variant_id,
            "placebo_id": placebo_id,
        },
        "arms": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in arms_res.items()},
        "incremental": incremental_summary,
        "multiple_testing": wrc,
        "falsification": {
            "placebo_beat_primary": placebo_beat,
            "residual_ic_significant": resid_sig,
            "composite_improved_sharpe": comp_sharpe_up,
        },
        "audits": {
            "manual_formula_check": manual_audit,
            "causal_check": causal_audit,
            "long_factor_export": long_export,
            "preprocessing": {"baseline_A": audit_a, "primary_B": candidate_audits[primary_id]},
        },
        "charts": charts,
        "holdout_final_eval": holdout_final_eval,
        "candidates": [asdict(c) for c in P3_CANDIDATES],
    }

    _write_json(out_dir / "summary.json", summary)
    _write_json(out_dir / "incremental_tests.json", incremental_summary)
    _write_json(out_dir / "manual_check_audit.json", manual_audit)
    _write_json(out_dir / "preprocessing_audit.json", summary["audits"]["preprocessing"])
    _write_deliverable_markdowns(out_dir, reports_dir, summary, candidate_df, abc_df, rob_df)
    return summary
