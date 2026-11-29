"""Statistical rigor for overlapping-return factor tests (Project 3 extension).

Addresses time-series dependence from overlapping forward-return labels via:
1. Newey-West (HAC) Bartlett-kernel standard errors and t-statistics;
2. Circular Block Bootstrap confidence intervals and empirical p-values;
3. Benjamini-Hochberg FDR and White's Reality Check across bounded candidates.
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy.stats import norm


def newey_west_mean_test(series: pd.Series | np.ndarray, *, max_lag: int | None = None) -> dict:
    """Test H0: E[x_t] = 0 with Newey-West HAC variance estimator."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return {
            "n": n, "mean": float(np.mean(x)) if n else float("nan"),
            "std": float(np.std(x, ddof=1)) if n > 1 else float("nan"),
            "nw_se": float("nan"), "nw_t": float("nan"), "nw_p_two_sided": float("nan"),
            "naive_t": float("nan"), "max_lag": 0,
        }
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1))
    naive_se = std / math.sqrt(n)
    naive_t = mean / naive_se if naive_se > 1e-15 else float("nan")

    if max_lag is None:
        max_lag = max(1, int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    max_lag = min(max(0, int(max_lag)), n - 2)

    demeaned = x - mean
    gamma0 = float(np.dot(demeaned, demeaned) / n)
    lrv = gamma0
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        cov = float(np.dot(demeaned[lag:], demeaned[:-lag]) / n)
        lrv += 2.0 * weight * cov
    # Floor at naive variance / 1000 only if numerical cancellation makes lrv <= 0
    lrv = max(lrv, 0.0)
    nw_se = math.sqrt(lrv / n) if lrv > 0 else float("nan")
    nw_t = mean / nw_se if np.isfinite(nw_se) and nw_se > 1e-15 else float("nan")
    p_val = float(2.0 * norm.sf(abs(nw_t))) if np.isfinite(nw_t) else float("nan")
    return {
        "n": n, "mean": mean, "std": std,
        "nw_se": nw_se, "nw_t": nw_t, "nw_p_two_sided": p_val,
        "naive_t": naive_t, "max_lag": max_lag,
    }


def block_bootstrap_mean(
    series: pd.Series | np.ndarray,
    *,
    block_length: int = 10,
    n_boot: int = 1000,
    seed: int = 202603,
) -> dict:
    """Circular block bootstrap CI and two-sided empirical p-value for the mean."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return {
            "n": n, "mean": float(np.mean(x)) if n else float("nan"),
            "ci_low_95": float("nan"), "ci_high_95": float("nan"),
            "boot_se": float("nan"), "boot_p_two_sided": float("nan"),
            "block_length": int(block_length), "n_boot": int(n_boot),
        }
    obs_mean = float(np.mean(x))
    b = min(max(2, int(block_length)), max(2, n // 2))
    n_blocks = int(math.ceil(n / b))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(b)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    idx = idx.reshape(n_boot, -1)[:, :n]
    samples = x[idx]
    boot_means = samples.mean(axis=1)
    # Centered bootstrap distribution under H0: mean == 0
    centered = boot_means - obs_mean
    p_two = float(np.mean(np.abs(centered) >= abs(obs_mean)))
    return {
        "n": n,
        "mean": obs_mean,
        "ci_low_95": float(np.quantile(boot_means, 0.025)),
        "ci_high_95": float(np.quantile(boot_means, 0.975)),
        "boot_se": float(np.std(boot_means, ddof=1)),
        "boot_p_two_sided": p_two,
        "block_length": b,
        "n_boot": int(n_boot),
    }


def benjamini_hochberg(p_values: list[float] | np.ndarray) -> list[float]:
    """Benjamini-Hochberg FDR-adjusted q-values preserving original order."""
    arr = np.asarray(p_values, dtype=float)
    m = len(arr)
    out = np.full(m, np.nan, dtype=float)
    valid_idx = np.flatnonzero(np.isfinite(arr))
    if len(valid_idx) == 0:
        return [float("nan")] * m
    p_valid = arr[valid_idx]
    order = np.argsort(p_valid)
    ranked = p_valid[order]
    k = len(ranked)
    q = ranked * k / np.arange(1, k + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    restored = np.empty(k, dtype=float)
    restored[order] = q
    out[valid_idx] = restored
    return [float(v) if np.isfinite(v) else float("nan") for v in out]


def whites_reality_check(
    candidate_daily_matrix: pd.DataFrame,
    *,
    block_length: int = 10,
    n_boot: int = 1000,
    seed: int = 202603,
) -> dict:
    """White's Reality Check (circular block bootstrap) for max mean across candidates.

    Tests H0: max_k E[metric_{k,t}] <= 0 across all tried candidates simultaneously.
    """
    mat = candidate_daily_matrix.dropna(how="all")
    if mat.empty or len(mat) < 5:
        return {"n_candidates": int(mat.shape[1]), "n_days": len(mat),
                "observed_max_mean": float("nan"), "wrc_p_value": float("nan"),
                "best_candidate": None}
    arr = mat.to_numpy(dtype=float)
    # Fill sporadic NaNs with column mean so block bootstrap preserves cross-candidate alignment
    has_any = np.isfinite(arr).any(axis=0)
    col_means = np.where(has_any, np.nanmean(np.where(has_any[None, :], arr, 0.0), axis=0), np.nan)
    valid_cols = np.isfinite(col_means)
    if not valid_cols.any():
        return {"n_candidates": int(mat.shape[1]), "n_days": len(mat),
                "observed_max_mean": float("nan"), "wrc_p_value": float("nan"),
                "best_candidate": None}
    arr = arr[:, valid_cols]
    names = list(mat.columns[valid_cols])
    col_means = col_means[valid_cols]
    nan_mask = ~np.isfinite(arr)
    if nan_mask.any():
        arr = np.where(nan_mask, np.broadcast_to(col_means, arr.shape), arr)

    n, k = arr.shape
    obs_max = float(np.max(col_means))
    best_name = names[int(np.argmax(col_means))]
    centered = arr - col_means[None, :]

    b = min(max(2, int(block_length)), max(2, n // 2))
    n_blocks = int(math.ceil(n / b))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(b)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    idx = idx.reshape(n_boot, -1)[:, :n]
    boot_max = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        boot_max[i] = float(np.max(centered[idx[i]].mean(axis=0)))
    p_val = float(np.mean(boot_max >= obs_max))
    return {
        "n_candidates": k,
        "n_days": n,
        "observed_max_mean": obs_max,
        "best_candidate": best_name,
        "wrc_p_value": p_val,
        "block_length": b,
        "n_boot": int(n_boot),
    }
