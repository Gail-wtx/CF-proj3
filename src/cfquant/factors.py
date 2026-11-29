"""Factor plugins consume a calendar-aligned panel and return date x asset scores."""
from dataclasses import dataclass
from typing import Callable
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FactorSpec:
    name: str
    label: str
    formula: str
    hypothesis: str
    default_window: int
    failure_mode: str
    function: Callable
    needs_ohlcv: bool = False


REGISTRY: dict[str, FactorSpec] = {}


def register(spec: FactorSpec) -> None:
    if spec.name in REGISTRY:
        raise ValueError(f"Factor already registered: {spec.name}")
    REGISTRY[spec.name] = spec


def panel(market: pd.DataFrame, calendar: pd.DatetimeIndex, field: str) -> pd.DataFrame:
    return market.pivot(index="date", columns="asset", values=field).reindex(calendar).sort_index(axis=1)


def momentum(close, window):
    # Requiring the whole window prevents treating gaps as adjacent sessions.
    valid = close.rolling(window + 1, min_periods=window + 1).count() == window + 1
    return (close / close.shift(window) - 1).where(valid)


def reversal(close, window):
    return -momentum(close, window)


def low_volatility(close, window):
    return -close.pct_change(fill_method=None).rolling(window, min_periods=window).std(ddof=1)


def downside_vol_asymmetry(panels: dict[str, pd.DataFrame], window: int) -> pd.DataFrame:
    """Negative downside semi-variance share: favors mild downside vs panic selling."""
    ret = panels["close"].pct_change(fill_method=None)
    neg_sq = ret.clip(upper=0.0).pow(2)
    tot_sq = ret.pow(2)
    down_sum = neg_sq.rolling(window, min_periods=window).sum()
    tot_sum = tot_sq.rolling(window, min_periods=window).sum()
    share = down_sum / tot_sum.where(tot_sum > 1e-12)
    return -share


def pv_divergence_decay(panels: dict[str, pd.DataFrame], window: int) -> pd.DataFrame:
    """Negative return-volume-change correlation: favors quiet stabilization over panic volume spikes."""
    ret = panels["close"].pct_change(fill_method=None)
    vol = panels["volume"].where(panels["volume"] > 0)
    dlog_vol = np.log(vol).diff()
    corr = ret.rolling(window, min_periods=window).corr(dlog_vol)
    return -corr


def pv_concordance_placebo(ohlcv, window=20):
    """Project 3 directional placebo: +corr(r_t, diff(log(volume_t))) over window."""
    ret = ohlcv["close"].pct_change(fill_method=None)
    dlog_v = np.log(ohlcv["volume"].where(ohlcv["volume"] > 0)).diff()
    return ret.rolling(window, min_periods=window).corr(dlog_v)


def upside_vol_placebo(panels: dict[str, pd.DataFrame], window: int) -> pd.DataFrame:
    """Deliberate counterexample (placebo): negative upside semi-variance share."""
    ret = panels["close"].pct_change(fill_method=None)
    pos_sq = ret.clip(lower=0.0).pow(2)
    tot_sq = ret.pow(2)
    up_sum = pos_sq.rolling(window, min_periods=window).sum()
    tot_sum = tot_sq.rolling(window, min_periods=window).sum()
    share = up_sum / tot_sum.where(tot_sum > 1e-12)
    return -share


register(FactorSpec("momentum", "20日动量", "C(t)/C(t-w)-1",
                    "近期相对强势可能持续；高分优先。", 20, "震荡反转和趋势突变可能使动量失效。", momentum))
register(FactorSpec("reversal", "5日反转", "-(C(t)/C(t-w)-1)",
                    "短期下跌后可能反弹；高分优先。", 5, "持续趋势或基本面恶化可能使反转失效。", reversal))
register(FactorSpec("low_volatility", "20日低波动", "-std(r[t-w+1:t], ddof=1)",
                    "负波动率将低风险暴露统一到高分方向。", 20, "快速上涨阶段可能落后，行业暴露可能混淆结论。", low_volatility))
register(FactorSpec(
    "p3_downside_vol_asym",
    "P3 · 下行波动非对称性",
    "-sum(min(r,0)^2, w) / sum(r^2, w)",
    "温和下行、低恐慌抛压的标的筹码更稳定，在 CogAlpha 常规量价基准之外提供增量排序信息；高分优先。",
    20,
    "全面单边牛市或极端流动性枯竭阶段，下行波动占比区分度可能收窄甚至反转。",
    downside_vol_asymmetry,
    needs_ohlcv=True,
))
register(FactorSpec(
    "p3_pv_divergence",
    "P3 · 量价背离衰减（主因子）",
    "-corr(r, diff(log(volume)), w)",
    "放量杀跌或无量虚涨代表筹码松动，缩量企稳或温和价量负相关结构可能蕴含修复收益；高分优先。",
    20,
    "强趋势放量主升浪中，价量正相关股票持续领涨会导致本变体阶段性失效。",
    pv_divergence_decay,
    needs_ohlcv=True,
))
register(FactorSpec(
    "p3_upside_vol_placebo",
    "P3 · 上行波动占比（反例）",
    "-sum(max(r,0)^2, w) / sum(r^2, w)",
    "方向反例（Placebo）：故意惩罚上行波动占比高者，用于检验主假设否定条件。",
    20,
    "若此反例在独立评估期反而显著优于主因子，则否定下行恐慌非对称性假设。",
    upside_vol_placebo,
    needs_ohlcv=True,
))
register(FactorSpec(
    "p3_pv_concordance_placebo",
    "P3 · 量价同向追涨（反例）",
    "+corr(r, diff(log(volume)), w)",
    "方向反例（Placebo）：做多量价齐升/缩量下跌标的，与主因子 p3_pv_divergence 严格方向相反，用于检验否定条件。",
    20,
    "若此反例在独立评估期反而显著优于主因子，则否定量价背离衰减假设。",
    pv_concordance_placebo,
    needs_ohlcv=True,
))


def compute(market, calendar, name, params=None) -> pd.DataFrame:
    if name not in REGISTRY:
        raise ValueError(f"Unknown factor {name}; available: {list(REGISTRY)}")
    spec = REGISTRY[name]
    params = dict(params or {})
    window = params.pop("window", spec.default_window)
    if params:
        raise ValueError(f"Unknown factor parameters: {list(params)}")
    if not isinstance(window, int) or isinstance(window, bool) or window < 2:
        raise ValueError("window must be an integer >= 2")
    close = panel(market, calendar, "close")
    if spec.needs_ohlcv:
        ohlcv = {field: panel(market, calendar, field) for field in ("open", "high", "low", "close", "volume")}
        scores = spec.function(ohlcv, window)
    else:
        scores = spec.function(close.copy(), window)
    if not isinstance(scores, pd.DataFrame) or not scores.index.equals(close.index) or not scores.columns.equals(close.columns):
        raise ValueError("Factor must preserve the date/asset axes")
    return scores.astype(float).replace([np.inf, -np.inf], np.nan)


def to_long(scores, name):
    # Retain warm-up / unavailable rows as explicit NaN.
    result = scores.rename_axis(index="date", columns="asset").stack(future_stack=True).rename("value").reset_index()
    result["factor"] = name
    return result[["date", "asset", "factor", "value"]]


def causal_check(market, calendar, name, params=None, cutoffs=None) -> dict:
    """Prefix invariance and future perturbation catch implemented look-ahead."""
    full = compute(market, calendar, name, params)
    cutoffs = cutoffs or [calendar[len(calendar)//3], calendar[2*len(calendar)//3]]
    errors = []
    for date in cutoffs:
        prefix = compute(market.loc[market.date <= date], calendar[calendar <= date], name, params)
        expected = full.loc[prefix.index]
        if not np.allclose(prefix, expected, equal_nan=True, atol=1e-12, rtol=1e-12):
            errors.append(f"prefix:{date.date()}")
        perturbed = market.copy()
        for col, mult in (("open", 1.731), ("high", 1.842), ("low", 1.623), ("close", 1.987), ("volume", 2.345)):
            if col in perturbed.columns:
                perturbed[col] = perturbed[col].astype(float)
                perturbed.loc[perturbed.date > date, col] *= mult
        changed = compute(perturbed, calendar, name, params).loc[:date]
        if not np.allclose(changed, full.loc[:date], equal_nan=True, atol=1e-12, rtol=1e-12):
            errors.append(f"future:{date.date()}")
    return {"factor": name, "passed": not errors, "errors": errors,
            "scope": "Empirical checks at selected cutoffs, not a proof for arbitrary plugins."}
