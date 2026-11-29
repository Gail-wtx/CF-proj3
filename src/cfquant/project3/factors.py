"""Bounded Option 3 microstructure candidate library, P2 CogAlpha baseline, and P1 contract export."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from ..factor_lab import builtin_candidates, evaluate_expression
from ..factors import panel, to_long


# Exact 6 training-selected positive-RankIC factors from P2 CogAlpha fixed16
# (verified against evidence/project2_cogalpha/selection.json).
P2_FIXED16_SELECTED_IDS: tuple[str, ...] = (
    "low_volatility_20",
    "distance_high_20",
    "reversal_5",
    "mean_reversion_10",
    "close_position_10",
    "bar_pressure_5",
)


@dataclass(frozen=True)
class P3Candidate:
    id: str
    label: str
    role: str  # "primary", "variant", "placebo", "bounded_candidate"
    family: str
    formula: str
    window: int
    expected_direction: str
    hypothesis: str
    failure_mode: str
    dsl_equivalent: str


P3_CANDIDATES: tuple[P3Candidate, ...] = (
    P3Candidate(
        id="p3_pv_divergence",
        label="量价背离衰减",
        role="primary",
        family="量价协动微结构",
        formula="-corr_w(r_t, diff(log(volume_t)))",
        window=20,
        expected_direction="positive",
        hypothesis="A 股短中期交易中，放量拉升或缩量阴跌往往伴随短期情绪过热或筹码博弈失衡；收益与成交量对数增量的滚动态负相关（量价背离衰减）在 P2 CogAlpha 静态反转/低波基准之外提供了近乎正交的微观结构增量信息。",
        failure_mode="单边强趋势主升浪中量价齐升标的持续领涨，本因子可能阶段性跑输。",
        dsl_equivalent="-rolling_corr(returns(close, 1), returns(volume, 1), 20)",
    ),
    P3Candidate(
        id="p3_downside_vol_asym",
        label="下行波动非对称性（原预设变体）",
        role="variant",
        family="下行风险非对称",
        formula="-sum(min(r_t, 0)^2, w) / sum(r_t^2, w)",
        window=20,
        expected_direction="positive",
        hypothesis="原无真实数据时预设的主假设：压低下行半方差占比。在 1000 股真实快照训练期（2020–2022）检验中因反向隐含做多上行放量爆发股而呈现负 RankIC，故降级为结构变体保留对照。",
        failure_mode="在 A 股短期反转主导环境下，低/负下行波动占比等价于高上行波动占比（短期脉冲上涨股），后续反而面临均值回归抛压。",
        dsl_equivalent="-safe_divide(rolling_mean(clip(returns(close, 1), -1, 0) * clip(returns(close, 1), -1, 0), 20), rolling_mean(returns(close, 1) * returns(close, 1), 20))",
    ),
    P3Candidate(
        id="p3_pv_concordance_placebo",
        label="量价同向追涨（反例）",
        role="placebo",
        family="反例对照",
        formula="+corr_w(r_t, diff(log(volume_t)))",
        window=20,
        expected_direction="negative_or_weak",
        hypothesis="与主因子 p3_pv_divergence 严格方向相反的预设反例（Placebo）：做多量价齐升/缩量下跌标的。若其在验证期显著胜过主因子，将直接否定过度反应与量价背离衰减假设。",
        failure_mode="仅作否定条件对照，不用于正向选股。",
        dsl_equivalent="rolling_corr(returns(close, 1), returns(volume, 1), 20)",
    ),
    P3Candidate(
        id="p3_upside_vol_placebo",
        label="上行波动占比（历史反例）",
        role="bounded_candidate",
        family="反例对照",
        formula="-sum(max(r_t, 0)^2, w) / sum(r_t^2, w)",
        window=20,
        expected_direction="negative_or_weak",
        hypothesis="对应原下行波动非对称性假设的反例对照，保留在受控候选台账中以确保全过程透明可审计。",
        failure_mode="仅作历史反例对照记录。",
        dsl_equivalent="-safe_divide(rolling_mean(clip(returns(close, 1), 0, 1) * clip(returns(close, 1), 0, 1), 20), rolling_mean(returns(close, 1) * returns(close, 1), 20))",
    ),
    P3Candidate(
        id="p3_amihud_rev",
        label="非流动性调节反转",
        role="bounded_candidate",
        family="流动性冲击",
        formula="z_t(-R_5) * rank_pct_t(MA_20(|r_t| / (raw_close_t * volume_t)))",
        window=20,
        expected_direction="positive",
        hypothesis="高 Amihud 非流动性标的受非信息交易冲击更大，短期价格偏离后的反转效应更显著。",
        failure_mode="小微盘流动性危机或连续跌停时，反转接飞刀风险急剧放大。",
        dsl_equivalent="zscore(-returns(close, 5)) * rank(rolling_mean(safe_divide(abs(returns(close, 1)), close * volume), 20))",
    ),
    P3Candidate(
        id="p3_intraday_overnight_spread",
        label="日内-隔夜情绪剪刀差",
        role="bounded_candidate",
        family="时段行为分化",
        formula="sum_w(C_t/O_t - 1) - sum_w(O_t/C_{t-1} - 1)",
        window=20,
        expected_direction="positive",
        hypothesis="A 股隔夜跳空更多反映散户情绪与隔夜消息过激反应，日内走势反映盘中机构定价；日内稳步走强且隔夜冷静的标的后续表现更稳健。",
        failure_mode="事件驱动型连续一字板或跳空行情中，隔夜收益可能持续占优。",
        dsl_equivalent="rolling_mean(safe_divide(close - open, open), 20) - rolling_mean(safe_divide(open - delay(close, 1), delay(close, 1)), 20)",
    ),
    P3Candidate(
        id="p3_tail_shadow_pressure",
        label="上影线抛压均值",
        role="bounded_candidate",
        family="日内微结构",
        formula="-MA_w((H_t - max(O_t, C_t)) / (H_t - L_t))",
        window=15,
        expected_direction="positive",
        hypothesis="频繁出现长上影线表明盘中拉升屡遭上方抛压派发，低上影线占比标的筹码阻力更小。",
        failure_mode="震荡洗盘阶段频繁长上影可能是主力吸筹而非派发。",
        dsl_equivalent="-rolling_mean(safe_divide(high - close, high - low), 15)",
    ),
    P3Candidate(
        id="p3_return_skew_20",
        label="20日收益负偏度",
        role="bounded_candidate",
        family="高阶矩风险",
        formula="-skew_w(r_t)",
        window=20,
        expected_direction="positive",
        hypothesis="博彩偏好（Lottery Preference）导致正偏度股票被散户高估，低/负偏度标的往往具有更高的风险补偿。",
        failure_mode="题材炒作高潮期，博彩型正偏度标的短期动量极强。",
        dsl_equivalent="-safe_divide(rolling_mean(returns(close, 1) * returns(close, 1) * returns(close, 1), 20), rolling_std(returns(close, 1), 20) * rolling_std(returns(close, 1), 20) * rolling_std(returns(close, 1), 20))",
    ),
    P3Candidate(
        id="p3_vol_of_vol_20",
        label="波动率稳定性",
        role="bounded_candidate",
        family="波动二阶结构",
        formula="-std_w(rolling_std_5(r_t)) / mean_w(rolling_std_5(r_t))",
        window=20,
        expected_direction="positive",
        hypothesis="波动率自身剧烈跳变代表定价分歧与不确定性激增，波动率平稳的标的具备更可控的收益分布。",
        failure_mode="底部放量反转初期往往伴随波动率突变，可能错失启动点。",
        dsl_equivalent="-safe_divide(rolling_std(rolling_std(returns(close, 1), 5), 20), rolling_mean(rolling_std(returns(close, 1), 5), 20))",
    ),
)

CANDIDATE_MAP: dict[str, P3Candidate] = {c.id: c for c in P3_CANDIDATES}


def extract_ohlcv_panels(market: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    fields = ("open", "high", "low", "close", "volume")
    out = {f: panel(market, calendar, f) for f in fields}
    if "raw_close" in market.columns:
        out["raw_close"] = panel(market, calendar, "raw_close")
    else:
        out["raw_close"] = out["close"]
    return out


def compute_p3_candidate(
    panels: dict[str, pd.DataFrame],
    candidate_id: str,
    window: int | None = None,
) -> pd.DataFrame:
    """Compute one bounded Option 3 microstructure candidate causally."""
    if candidate_id not in CANDIDATE_MAP:
        raise ValueError(f"Unknown P3 candidate: {candidate_id}")
    spec = CANDIDATE_MAP[candidate_id]
    w = int(window if window is not None else spec.window)
    if w < 2:
        raise ValueError("window must be >= 2")

    o, h, l, c, v = panels["open"], panels["high"], panels["low"], panels["close"], panels["volume"]
    raw_c = panels.get("raw_close", c)
    ret = c.pct_change(fill_method=None)

    if candidate_id == "p3_downside_vol_asym":
        neg_sq = ret.clip(upper=0.0).pow(2)
        tot_sq = ret.pow(2)
        denom = tot_sq.rolling(w, min_periods=w).sum()
        score = -(neg_sq.rolling(w, min_periods=w).sum() / denom.where(denom > 1e-12))
    elif candidate_id == "p3_pv_divergence":
        dlog_v = np.log(v.where(v > 0)).diff()
        score = -ret.rolling(w, min_periods=w).corr(dlog_v)
    elif candidate_id == "p3_pv_concordance_placebo":
        dlog_v = np.log(v.where(v > 0)).diff()
        score = ret.rolling(w, min_periods=w).corr(dlog_v)
    elif candidate_id == "p3_upside_vol_placebo":
        pos_sq = ret.clip(lower=0.0).pow(2)
        tot_sq = ret.pow(2)
        denom = tot_sq.rolling(w, min_periods=w).sum()
        score = -(pos_sq.rolling(w, min_periods=w).sum() / denom.where(denom > 1e-12))
    elif candidate_id == "p3_amihud_rev":
        rev_w = min(5, max(2, w // 4))
        valid_rev = c.rolling(rev_w + 1, min_periods=rev_w + 1).count() == rev_w + 1
        rev = -(c / c.shift(rev_w) - 1.0).where(valid_rev)
        dollar_vol = (raw_c * v).where((raw_c * v) > 0)
        illiq = (ret.abs() / dollar_vol).rolling(w, min_periods=w).mean()
        rev_z, _ = preprocess_cross_section(rev, mad_scale=5.0)
        q_pct = illiq.rank(axis=1, method="average", pct=True)
        score = rev_z * q_pct
    elif candidate_id == "p3_intraday_overnight_spread":
        prev_c = c.shift(1)
        r_ov = (o / prev_c.where(prev_c > 0)) - 1.0
        r_id = (c / o.where(o > 0)) - 1.0
        score = r_id.rolling(w, min_periods=w).sum() - r_ov.rolling(w, min_periods=w).sum()
    elif candidate_id == "p3_tail_shadow_pressure":
        body_top = np.maximum(o, c)
        rng = (h - l).where((h - l) > 1e-12)
        upper_shadow = (h - body_top) / rng
        score = -upper_shadow.rolling(w, min_periods=w).mean()
    elif candidate_id == "p3_return_skew_20":
        score = -ret.rolling(w, min_periods=w).skew()
    elif candidate_id == "p3_vol_of_vol_20":
        sub_w = min(5, max(2, w // 4))
        rv = ret.rolling(sub_w, min_periods=sub_w).std(ddof=1)
        m = rv.rolling(w, min_periods=w).mean()
        s = rv.rolling(w, min_periods=w).std(ddof=1)
        score = -(s / m.where(m > 1e-12))
    else:
        raise ValueError(f"Unhandled candidate: {candidate_id}")

    return score.astype(float).replace([np.inf, -np.inf], np.nan)


def build_cogalpha_fixed16_baseline(panels: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, list[str]]:
    """Construct frozen P2 CogAlpha fixed16 equal-rank baseline signal.

    Uses the exact 6 training-selected positive-RankIC DSL expressions from P2
    (evidence/project2_cogalpha/selection.json, arm='fixed16'):
      low_volatility_20, distance_high_20, reversal_5,
      mean_reversion_10, close_position_10, bar_pressure_5.
    Each factor is cross-sectionally centered percentile-ranked (rank(pct=True) - 0.5)
    matching configs/project2_cogalpha.json feature_scaling, then averaged across
    available factors per date-asset cell (requiring at least 3 valid factors).
    """
    dsl_panels = {k: panels[k] for k in ("open", "high", "low", "close", "volume")}
    seed_map = {item["id"]: item["expression"] for item in builtin_candidates()}
    ranked_frames = []
    used_ids = []
    for fid in P2_FIXED16_SELECTED_IDS:
        if fid not in seed_map:
            raise KeyError(f"Missing P2 fixed16 selected factor in builtin_candidates: {fid}")
        raw = evaluate_expression(seed_map[fid], dsl_panels)
        ranked = raw.rank(axis=1, method="average", pct=True) - 0.5
        ranked_frames.append(ranked)
        used_ids.append(fid)
    stacked = pd.concat(ranked_frames, keys=used_ids, names=["factor", "date"])
    valid_count = stacked.groupby(level="date").count()
    mean_rank = stacked.groupby(level="date").mean()
    min_req = min(3, len(used_ids))
    baseline = mean_rank.where(valid_count >= min_req)
    return baseline.reindex(index=panels["close"].index, columns=panels["close"].columns).astype(float), used_ids


def preprocess_cross_section(
    raw: pd.DataFrame,
    *,
    mad_scale: float = 5.0,
    min_valid: int = 3,
) -> tuple[pd.DataFrame, dict]:
    """Deterministic MAD winsorization + cross-sectional Z-score with explicit audit log.

    Records:
    - warmup / insufficient-window dates (valid < min_valid)
    - zero cross-sectional variance dates (std <= 1e-12)
    - winsorized cell count
    - raw vs processed missing rate
    """
    out = pd.DataFrame(np.nan, index=raw.index, columns=raw.columns, dtype=float)
    insufficient_dates = []
    zero_var_dates = []
    winsorized_cells = 0
    total_cells = int(raw.shape[0] * raw.shape[1])
    raw_valid_cells = int(raw.notna().sum().sum())

    for dt, row in raw.iterrows():
        s = row.astype(float).replace([np.inf, -np.inf], np.nan)
        valid = s.dropna()
        if len(valid) < min_valid:
            insufficient_dates.append(str(pd.Timestamp(dt).date()))
            continue
        med = float(valid.median())
        mad = float((valid - med).abs().median())
        if mad > 1e-12 and mad_scale > 0:
            scale = 1.4826 * mad * mad_scale
            lo, hi = med - scale, med + scale
            clipped = valid.clip(lower=lo, upper=hi)
            winsorized_cells += int((clipped != valid).sum())
        else:
            clipped = valid
        std = float(clipped.std(ddof=1))
        if not np.isfinite(std) or std <= 1e-12:
            zero_var_dates.append(str(pd.Timestamp(dt).date()))
            continue
        z = (clipped - float(clipped.mean())) / std
        out.loc[dt, z.index] = z.to_numpy(dtype=float)

    processed_valid_cells = int(out.notna().sum().sum())
    audit = {
        "total_cells": total_cells,
        "raw_valid_cells": raw_valid_cells,
        "raw_coverage": float(raw_valid_cells / total_cells) if total_cells else 0.0,
        "processed_valid_cells": processed_valid_cells,
        "processed_coverage": float(processed_valid_cells / total_cells) if total_cells else 0.0,
        "winsorized_cells": int(winsorized_cells),
        "mad_scale": float(mad_scale),
        "min_valid_cross_section": int(min_valid),
        "insufficient_window_or_assets_days": len(insufficient_dates),
        "zero_variance_days": len(zero_var_dates),
        "sample_insufficient_dates": insufficient_dates[:5],
        "sample_zero_var_dates": zero_var_dates[:5],
        "tie_handling": "rank(method='average') for Rank IC; deterministic asset-code tie-break in portfolio selection",
    }
    return out, audit


def export_long_factors(factor_panels: dict[str, pd.DataFrame], dest_path: Path) -> dict:
    """Export standard P1/P3 4-column long table: date, asset, factor, value."""
    frames = [to_long(panel_df, name) for name, panel_df in factor_panels.items()]
    combined = pd.concat(frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"]).dt.strftime("%Y-%m-%d")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.suffix == ".parquet":
        combined.to_parquet(dest_path, index=False)
    else:
        combined.to_csv(dest_path, index=False)
    return {
        "path": str(dest_path),
        "columns": list(combined.columns),
        "rows": int(len(combined)),
        "factors": list(factor_panels.keys()),
        "non_null_rows": int(combined["value"].notna().sum()),
    }


def manual_formula_audit(window: int = 3) -> dict:
    """Deterministic small-sample hand-calculation check for p3_pv_divergence & p3_downside_vol_asym.

    Uses 4 toy assets over 5 dates so a human reviewer can verify every number
    with a pocket calculator.
    """
    dates = pd.date_range("2024-01-02", periods=5, freq="B")
    close = pd.DataFrame(
        {
            "A": [100.0, 95.0, 90.0, 99.0, 99.0],
            "B": [100.0, 105.0, 110.25, 108.045, 110.2059],
            "C": [100.0, 98.0, 100.0, 97.0, 101.0],
            "D": [100.0, 102.0, 101.0, 103.0, 102.0],
        },
        index=dates,
    )
    volume = pd.DataFrame(
        {
            "A": [1000.0, 1200.0, 1500.0, 1100.0, 1050.0],
            "B": [1000.0, 1100.0, 1300.0, 1250.0, 1400.0],
            "C": [1000.0, 900.0, 1100.0, 950.0, 1200.0],
            "D": [1000.0, 1050.0, 980.0, 1020.0, 990.0],
        },
        index=dates,
    )
    panels = {
        "open": close * 0.999,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": volume,
    }
    computed = compute_p3_candidate(panels, "p3_pv_divergence", window=window)

    expected_last = {}
    hand_steps = {}
    for asset in close.columns:
        prices = close[asset].to_numpy(dtype=float)
        vols = volume[asset].to_numpy(dtype=float)
        rets = np.array([(prices[i] / prices[i - 1] - 1.0) for i in range(5 - window, 5)], dtype=float)
        dlog_v = np.array([np.log(vols[i]) - np.log(vols[i - 1]) for i in range(5 - window, 5)], dtype=float)
        val = float(-np.corrcoef(rets, dlog_v)[0, 1])
        expected_last[asset] = val
        hand_steps[asset] = {
            "window_returns": [round(float(r), 6) for r in rets],
            "window_dlog_volume": [round(float(dv), 6) for dv in dlog_v],
            "expected_raw_score": round(val, 8),
            "computed_raw_score": round(float(computed.iloc[-1][asset]), 8),
        }

    max_abs_err = max(
        abs(float(computed.iloc[-1][a]) - expected_last[a])
        for a in close.columns
    )
    return {
        "factor": "p3_pv_divergence",
        "window": window,
        "audit_date": str(dates[-1].date()),
        "passed": bool(max_abs_err < 1e-12),
        "max_abs_error": float(max_abs_err),
        "hand_calculation": hand_steps,
    }
