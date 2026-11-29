"""Project 3 (Option 3) interactive workbench page for 青序 Quant."""
from __future__ import annotations

import json
import math
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from .ui_design import COLORS, chart, heading, note


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _fmt_pct(val) -> str:
    return f"{val:.2%}" if val is not None and math.isfinite(val) else "—"


def _fmt_num(val, digits: int = 4) -> str:
    return f"{val:.{digits}f}" if val is not None and math.isfinite(val) else "—"


def render(root: Path | str) -> None:
    root = Path(root)
    ev_dir = root / "evidence" / "project3"
    summary = _read_json(ev_dir / "summary.json")

    heading(
        "因子创新与增量检验 · P3",
        "方案三：以 P2 CogAlpha fixed16 训练期入选 6 因子为强基准，检验量价背离衰减等受控微观结构候选是否提供真实增量信息。",
        "PROJECT 3 / INCREMENTAL FACTOR STUDY",
    )

    if summary is None:
        st.warning("尚未生成 Project 3 证据产物。点击下方按钮可在当前数据集上立即运行完整流程。")
        if st.button("立即运行 Project 3（自动检测本地快照）", type="primary", key="p3_bootstrap_run"):
            from .project3.study import run_project3_study
            with st.spinner("正在执行 Dev 筛选、Eval 公平对照、四重增量检验与三维度稳健性检验…"):
                summary = run_project3_study(root, mode="auto")
            st.success("Project 3 流程运行完成！")
            st.rerun()
        return

    if summary["data_mode"] == "real":
        note(
            f"真实快照模式：{summary['dataset']['universe']}（{summary['dataset']['assets']} 只资产，"
            f"SHA-256: {summary['dataset']['sha256'][:12]}…）。"
            f"开发期 {summary['splits']['dev'][0]}–{summary['splits']['dev'][1]}，"
            f"独立评估期 {summary['splits']['eval'][0]}–{summary['splits']['eval'][1]}，"
            f"最终保留期（{summary['splits']['p5_holdout'][0]}–{summary['splits']['p5_holdout'][1]}）仅做冻结后一次性不调参评估。"
        )
    else:
        st.warning(
            "当前展示为【合成样本工程验证结果】（本地未检测到 `data/private/mainboard1000_20260918/data/processed/market.csv`）。"
            "页面结构、统计检验与防泄漏逻辑均已实跑通过；在本地放入真实快照后点击「候选与运行」标签页中的运行按钮或执行 `python scripts/run_project3.py` 即可刷新为真实 1000 股实证结果。"
        )

    tab_card, tab_abc, tab_inc, tab_rob, tab_ledger = st.tabs(
        ["假设卡与因子卡", "A / B / C 公平对照", "四重增量与统计修正", "三维度稳健性", "候选台账与运行"]
    )

    with tab_card:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("受控候选预算", f"{len(summary['candidates'])} 个")
        c2.metric("小样本手算核验", "通过" if summary["audits"]["manual_formula_check"]["passed"] else "未通过")
        c3.metric("防未来函数因果检", "通过" if summary["audits"]["causal_check"]["passed"] else "未通过")
        c4.metric("P5 保留期状态", "严格锁死" if not summary["splits"]["p5_holdout_touched"] else "已触碰")

        primary_id = summary["frozen"]["primary_id"]
        primary = next(c for c in summary["candidates"] if c["id"] == primary_id)
        st.subheader(f"主新因子：{primary['label']}（{primary['id']}）")
        st.code(primary["formula"], language="text")
        st.write(f"**经济机制**：{primary['hypothesis']}")
        st.write(f"**可能失效与否定线索**：{primary['failure_mode']}")
        st.caption(
            f"标准长表导出：`{summary['audits']['long_factor_export']['columns']}`，"
            f"共 {summary['audits']['long_factor_export']['rows']:,} 行；"
            f"预处理规则：逐日截面 MAD({summary['protocol']['mad_scale']}) 缩尾 + Z-score 标准化。"
        )

        with st.expander("查看小样本手算公式核验明细与预处理审计"):
            st.json(summary["audits"]["manual_formula_check"], expanded=False)
            st.json(summary["audits"]["preprocessing"], expanded=False)

    with tab_abc:
        arm_a = summary["arms"]["A_baseline"]
        arm_b = summary["arms"]["B_new_factor"]
        arm_c = summary["arms"]["C_composite"]
        arm_p = summary["arms"]["P_placebo"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("基准 A · Rank IC", _fmt_num(arm_a["rank_ic_mean"]), f"夏普 {_fmt_num(arm_a['sharpe'], 3)}")
        m2.metric("新因子 B · Rank IC", _fmt_num(arm_b["rank_ic_mean"]), f"NW t = {_fmt_num(arm_b['rank_ic_nw_t'], 2)}")
        m3.metric("合成 C · Rank IC", _fmt_num(arm_c["rank_ic_mean"]), f"夏普 {_fmt_num(arm_c['sharpe'], 3)}")
        m4.metric("反例 Placebo · Rank IC", _fmt_num(arm_p["rank_ic_mean"]), f"夏普 {_fmt_num(arm_p['sharpe'], 3)}")

        abc_path = ev_dir / "abc_comparison.csv"
        if abc_path.exists():
            abc_df = pd.read_csv(abc_path)
            show_cols = [
                "label", "raw_coverage", "common_coverage", "ic_mean", "rank_ic_mean",
                "rank_ic_nw_t", "rank_ic_boot_p", "total_return", "sharpe", "max_drawdown",
                "mean_turnover", "total_cost",
            ]
            disp = abc_df[show_cols].copy()
            for col in ("raw_coverage", "common_coverage", "total_return", "max_drawdown", "mean_turnover"):
                disp[col] = disp[col] * 100.0
            st.dataframe(
                disp,
                hide_index=True,
                width="stretch",
                column_config={
                    "label": "方案",
                    "raw_coverage": st.column_config.NumberColumn("原始覆盖率(%)", format="%.1f"),
                    "common_coverage": st.column_config.NumberColumn("共同样本覆盖率(%)", format="%.1f"),
                    "ic_mean": st.column_config.NumberColumn("IC 均值", format="%.4f"),
                    "rank_ic_mean": st.column_config.NumberColumn("Rank IC 均值", format="%.4f"),
                    "rank_ic_nw_t": st.column_config.NumberColumn("NW HAC t", format="%.2f"),
                    "rank_ic_boot_p": st.column_config.NumberColumn("Block Boot p", format="%.3f"),
                    "total_return": st.column_config.NumberColumn("累计净收益(%)", format="%.2f"),
                    "sharpe": st.column_config.NumberColumn("年化夏普", format="%.3f"),
                    "max_drawdown": st.column_config.NumberColumn("最大回撤(%)", format="%.2f"),
                    "mean_turnover": st.column_config.NumberColumn("日均换手(%)", format="%.2f"),
                    "total_cost": st.column_config.NumberColumn("累计成本(元)", format="%.1f"),
                },
            )

        curves = []
        for k in ("A_baseline", "B_new_factor", "C_composite", "P_placebo"):
            p = ev_dir / "daily" / f"{k}_nav.csv"
            if p.exists():
                f = pd.read_csv(p, parse_dates=["date"])
                f["净值"] = f["nav"] / f["nav"].iloc[0]
                f["方案"] = summary["arms"][k]["label"]
                curves.append(f[["date", "净值", "方案"]])
        if curves:
            chart(px.line(pd.concat(curves), x="date", y="净值", color="方案", title="独立评估期扣费净值曲线（A / B / C / 反例）"), 390, key="p3_abc_nav")

        g_rows = []
        for k in ("A_baseline", "B_new_factor", "C_composite"):
            for grp, val in summary["arms"][k].get("group_means", {}).items():
                g_rows.append({"分组": f"G{grp}", "方案": summary["arms"][k]["label"], "平均前瞻收益(%)": val * 100.0})
        if g_rows:
            chart(px.bar(pd.DataFrame(g_rows), x="分组", y="平均前瞻收益(%)", color="方案", barmode="group", title="评估期分组单调性对比"), 340, key="p3_groups")


        if summary.get("holdout_final_eval"):
            hf = summary["holdout_final_eval"]
            st.divider()
            st.subheader(f"最终保留期一次性评估（{hf['window'][0]} 至 {hf['window'][1]} · P5 不调参）")
            h_a = hf["arms"]["A_baseline"]
            h_b = hf["arms"]["B_new_factor"]
            h_c = hf["arms"]["C_composite"]
            h_p = hf["arms"]["P_placebo"]
            hm1, hm2, hm3, hm4 = st.columns(4)
            hm1.metric("保留期 A · Rank IC", _fmt_num(h_a["rank_ic_mean"]), f"夏普 {_fmt_num(h_a['sharpe'], 3)}")
            hm2.metric("保留期 B · Rank IC", _fmt_num(h_b["rank_ic_mean"]), f"NW t = {_fmt_num(h_b['rank_ic_nw_t'], 2)}")
            hm3.metric("保留期 C · Rank IC", _fmt_num(h_c["rank_ic_mean"]), f"夏普 {_fmt_num(h_c['sharpe'], 3)}")
            hm4.metric("保留期反例 · Rank IC", _fmt_num(h_p["rank_ic_mean"]), f"夏普 {_fmt_num(h_p['sharpe'], 3)}")
            h_csv = ev_dir / "holdout_abc_comparison.csv"
            if h_csv.exists():
                h_df = pd.read_csv(h_csv)
                h_cols = [
                    "label", "raw_coverage", "common_coverage", "ic_mean", "rank_ic_mean",
                    "rank_ic_nw_t", "rank_ic_boot_p", "total_return", "sharpe", "max_drawdown",
                    "mean_turnover", "total_cost",
                ]
                h_disp = h_df[h_cols].copy()
                for col in ("raw_coverage", "common_coverage", "total_return", "max_drawdown", "mean_turnover"):
                    h_disp[col] = h_disp[col] * 100.0
                st.dataframe(h_disp, hide_index=True, width="stretch")

    with tab_inc:
        inc = summary["incremental"]
        corr = inc["correlation"]
        resid = inc["residualization"]
        fm_b = inc["fama_macbeth"]["beta_b"]
        wrc = summary["multiple_testing"]

        i1, i2, i3, i4 = st.columns(4)
        i1.metric("截面 Spearman 相关", _fmt_num(corr["spearman_mean"], 3), f"std {_fmt_num(corr['spearman_std'], 3)}")
        i2.metric("残差化 Rank IC", _fmt_num(resid["rank_ic_mean"]), f"NW t = {_fmt_num(resid['rank_ic_nw_t'], 2)}")
        i3.metric("Fama-MacBeth β_B", _fmt_num(fm_b.get("mean"), 5), f"NW t = {_fmt_num(fm_b.get('nw_t'), 2)}")
        i4.metric("White Reality Check p", _fmt_num(wrc.get("wrc_p_value"), 3), f"{wrc.get('n_candidates', 0)} 个候选校正")

        corr_p = ev_dir / "daily" / "correlation_daily.csv"
        if corr_p.exists():
            cdf = pd.read_csv(corr_p, parse_dates=["date"])
            cdf["10日滚动均值"] = cdf["spearman_corr"].rolling(10, min_periods=3).mean()
            fig_c = go.Figure()
            fig_c.add_trace(go.Scatter(x=cdf["date"], y=cdf["spearman_corr"], name="逐日截面相关", line=dict(color=COLORS[1], width=1), opacity=0.4))
            fig_c.add_trace(go.Scatter(x=cdf["date"], y=cdf["10日滚动均值"], name="10日滚动均值", line=dict(color=COLORS[0], width=2.2)))
            fig_c.update_layout(title="增量检验 1：新因子 B 与基准 A 逐日截面相关性")
            chart(fig_c, 330, key="p3_corr_chart")

        res_p = ev_dir / "daily" / "residual_ic_daily.csv"
        if res_p.exists():
            rdf = pd.read_csv(res_p, parse_dates=["date"])
            rdf["10日滚动均值"] = rdf["rank_ic"].rolling(10, min_periods=3).mean()
            fig_r = go.Figure()
            fig_r.add_trace(go.Bar(x=rdf["date"], y=rdf["rank_ic"], name="逐日残差 Rank IC", marker_color=COLORS[0], opacity=0.45))
            fig_r.add_trace(go.Scatter(x=rdf["date"], y=rdf["10日滚动均值"], name="10日滚动均值", line=dict(color=COLORS[2], width=2.2)))
            fig_r.update_layout(title="增量检验 3：剔除基准 A 线性暴露后的残差 Rank IC")
            chart(fig_r, 330, key="p3_resid_chart")

        with st.expander("展开完整增量检验与重叠收益统计修正明细（JSON）"):
            st.json(inc, expanded=False)

    with tab_rob:
        rob_path = ev_dir / "robustness_summary.csv"
        if rob_path.exists():
            rob_df = pd.read_csv(rob_path)
            st.dataframe(rob_df, hide_index=True, width="stretch")
            cost_df = rob_df[rob_df["dimension"] == "cost_scenario"]
            if not cost_df.empty:
                melted = cost_df.melt(
                    id_vars=["scenario"], value_vars=["a_total_return", "c_total_return"],
                    var_name="方案", value_name="净收益",
                )
                melted["方案"] = melted["方案"].map({"a_total_return": "A: 基准", "c_total_return": "C: 合成 (A+B)"})
                melted["净收益(%)"] = melted["净收益"] * 100.0
                chart(px.bar(melted, x="scenario", y="净收益(%)", color="方案", barmode="group", title="稳健性维度 2：不同成本情景下的净收益对照"), 340, key="p3_cost_chart")

        fals = summary["falsification"]
        st.subheader("否定条件与失败分析清单")
        st.write(f"- 反例（Placebo）是否反超主因子：**{'是（触发警示）' if fals['placebo_beat_primary'] else '否'}**")
        st.write(f"- 残差化 Rank IC 是否在 Newey-West 修正后显著为正（p < 0.05）：**{'是' if fals['residual_ic_significant'] else '否（未达显著门槛，需如实披露）'}**")
        st.write(f"- 合成方案 C 扣费后年化夏普是否优于基准 A：**{'是' if fals['composite_improved_sharpe'] else '否（未实现扣费净夏普改善）'}**")

    with tab_ledger:
        cand_path = ev_dir / "candidate_ledger.csv"
        if cand_path.exists():
            cdf = pd.read_csv(cand_path)
            st.dataframe(cdf, hide_index=True, width="stretch")
            st.download_button(
                "下载完整候选与淘汰台账 CSV",
                cdf.to_csv(index=False).encode("utf-8-sig"),
                "project3_candidate_ledger.csv",
                "text/csv",
                key="p3_dl_ledger",
            )

        col_btn1, col_btn2 = st.columns(2)
        real_exists = (root / "data/private/mainboard1000_20260918/data/processed/market.csv").exists()
        if col_btn1.button("用本地真实快照重跑 Project 3", disabled=not real_exists, key="p3_run_real"):
            from .project3.study import run_project3_study
            with st.spinner("正在真实 1000 股快照上执行 Project 3 全流程…"):
                run_project3_study(root, mode="real")
            st.success("真实快照实验已完成并刷新证据！")
            st.rerun()
        if col_btn2.button("运行合成样本流程冒烟测试", key="p3_run_sample"):
            from .project3.study import run_project3_study
            with st.spinner("正在合成样本上验证 Project 3 流程…"):
                run_project3_study(root, mode="sample")
            st.success("合成样本流程验证完成！")
            st.rerun()
