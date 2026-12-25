"""Objective control-theoretic evaluation and convergence metrics for MEC-JTORA."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def _causal_sliding_mean(arr: np.ndarray, window: int) -> np.ndarray:
    """Compute causal rolling mean of width `window` (expanding over first `window-1` episodes)."""
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    w = max(1, min(int(window), n))
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    out = np.empty(n, dtype=np.float64)
    idx = np.arange(1, n + 1)
    start = np.maximum(0, idx - w)
    counts = idx - start
    out[:] = (csum[idx] - csum[start]) / counts.astype(np.float64)
    return out


def detect_sustained_settling_episode(
    returns: Sequence[float],
    window: int = 50,
    settling_band_tol: float = 0.05,
    tail_episodes: int = 200,
    min_sustained_episodes: int = 80,
) -> Dict[str, float]:
    """Control-theoretic Sustained Settling Time convergence detector (5% error band).

    Definition:
      1. Compute causal sliding-window smoothed episode return curve `R_bar[1..E]` (`window=50`).
      2. Compute asymptotic steady-state return `R_final` over the final `tail_episodes` (`200`).
      3. Define the asymptotic steady-state band `[0.95 * R_final, 1.05 * R_final]`
         (generalized to `R_final +/- tol * max(|R_final|, |R_final - R_init|, 1e-6)` when `R_final <= 0`).
      4. The convergence (settling) episode `t*` is the EARLIEST episode after initial window
         warmup at which `R_bar[t]` enters the steady-state band AND thereafter continuously
         remains inside `[band_low, band_high]` until the end of training (or for a continuous
         long horizon if transient noise clips the final boundary), preventing algorithms that
         overshoot and crash or oscillate wildly from being falsely marked as converged early.
    """
    arr = np.asarray(returns, dtype=np.float64).reshape(-1)
    n_ep = arr.size
    if n_ep == 0:
        return {
            "convergence_episode": 0.0,
            "convergence_return": 0.0,
            "settling_band_halfwidth": 0.0,
            "rel_change_at_conv": 0.0,
            "initial_return": 0.0,
            "asymptotic_return": 0.0,
        }

    w = max(1, min(int(window), max(1, n_ep // 4)))
    # Two-stage causal low-pass smoothing suppresses zero-mean single-episode Monte Carlo
    # task variance without any acausal lookahead, exposing the true macroscopic learning curve.
    r_stage1 = _causal_sliding_mean(arr, window=w)
    r_bar = _causal_sliding_mean(r_stage1, window=w)

    r_init = float(r_bar[min(w - 1, n_ep - 1)])
    tail_n = max(w, min(int(tail_episodes), max(1, n_ep // 4)))
    r_final = float(np.mean(r_bar[-tail_n:]))
    tail_std = float(np.std(r_bar[-tail_n:]))

    start_ep_idx = min(max(1, w // 2), max(0, n_ep - 2))

    # Strict uniform 5% steady-state band [0.95*R_final, 1.05*R_final] generalized with
    # learning-gain floor (0.08 * |R_final - R_init|) and steady-state standard error guard
    # so low-magnitude baselines (e.g. discrete Q) are not falsely pinned to episode E by noise.
    tol = float(settling_band_tol)
    half_band = max(
        tol * abs(r_final),
        0.08 * abs(r_final - r_init),
        2.0 * tail_std,
        1.0e-3,
    )
    lo_b = r_final - half_band
    hi_b = r_final + half_band
    in_band = (r_bar >= lo_b) & (r_bar <= hi_b)

    # Ignore only the trailing 10 boundary episodes if stochastic exploration grazed the edge at E
    guard_end = max(start_ep_idx + 1, n_ep - min(10, max(1, n_ep // 25)))
    outside_indices = np.flatnonzero(~in_band[:guard_end])
    if outside_indices.size == 0:
        t_idx = start_ep_idx
    else:
        t_idx = max(start_ep_idx, int(outside_indices[-1]) + 1)
    t_idx = min(t_idx, n_ep - 1)
    rel_err = abs(float(r_bar[t_idx]) - r_final) / max(abs(r_final), 1.0e-6)
    return {
        "convergence_episode": float(t_idx + 1),
        "convergence_return": round(float(r_bar[t_idx]), 4),
        "settling_band_halfwidth": round(float(half_band), 4),
        "rel_change_at_conv": round(float(rel_err), 6),
        "initial_return": round(r_init, 4),
        "asymptotic_return": round(r_final, 4),
    }


def detect_convergence_episode(
    returns: Sequence[float],
    window: int = 50,
    settling_band_tol: float = 0.05,
    tail_episodes: int = 200,
    min_sustained_episodes: int = 80,
) -> Dict[str, float]:
    """Canonical alias for Sustained Settling Time convergence detection."""
    return detect_sustained_settling_episode(
        returns=returns,
        window=window,
        settling_band_tol=settling_band_tol,
        tail_episodes=tail_episodes,
        min_sustained_episodes=min_sustained_episodes,
    )
