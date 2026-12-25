r"""Closed-form feasible region projection operator \Pi_{A_{n,m}} and mandatory admission rule.

Addresses Reviewer R2.3, R2.5~2.7, R3.2, and R5.4:
  - Maps continuous policy outputs \tilde{a}_{n,m} = [\tilde{x}, \tilde{P}, \tilde{f}] in [0, 1]^3
    onto the physically feasible action set A_{n,m}(\bar{E}_{n,m}) via parameterized convex
    interval mapping:
        P_{n,m} = P_{n,m}^{min} + \tilde{P}_{n,m} * (P_{n,m}^{max}(\bar{E}_{n,m}) - P_{n,m}^{min})
        f_{n,m} = f_{n,m}^{min} + \tilde{f}_{n,m} * (f_{n,m}^{max}(\bar{E}_{n,m}) - f_{n,m}^{min})
    so loose budgets \bar{E}_{n,m} expose wide [min, max(\bar{E}_{n,m})] intervals whereas tight
    ECECM budgets physically compress the upper bound without granting unlearned policies a free
    optimal boundary via zero-clipping.
  - Strictly enforces discrete hardware quantization when `discrete_power_levels_w` and
    `discrete_freq_levels_hz` are supplied (MADDQN / MADQN), preventing discrete baselines from
    cheating with continuous real-valued P_{min} or f_{min}.
  - Supports protected fallback (\eta = 0.25, \zeta = 0.20), plus "unbounded_fallback"
    and "no_fallback" switches for R3.2 ablation studies and strict baseline boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

from mec_jtora.constants import BISECTION_ITERS, EPS

FallbackMode = Literal["protected", "unbounded_fallback", "no_fallback"]
VALID_FALLBACK_MODES = ("protected", "unbounded_fallback", "no_fallback")


@dataclass
class ProjectionResult:
    r"""Structured output of the closed-form feasible region projection \Pi_{A_{n,m}}."""

    admitted: np.ndarray            # bool (N,): True iff feasible set A_{n,m} is non-empty
    x_exec: np.ndarray              # int64 (N,): 1 for local, 0 for MEC offload (1 if unadmitted)
    p_exec_w: np.ndarray            # float64 (N,): projected transmit power P_{n,m} (W)
    f_exec_hz: np.ndarray           # float64 (N,): projected local CPU frequency f_{n,m} (Hz)
    effective_budget_j: np.ndarray  # float64 (N,): effective energy budget \bar{E}_{n,m} (J)
    min_task_energy_j: np.ndarray   # float64 (N,): physical minimum energy e_{n,m}^{min} (J)
    local_feasible: np.ndarray      # bool (N,): feasibility of local mode under \bar{E}_{n,m}
    offload_feasible: np.ndarray    # bool (N,): feasibility of offload mode under \bar{E}_{n,m}
    mode_switched: np.ndarray       # bool (N,): True if preferred mode was infeasible & switched
    fallback_triggered: np.ndarray  # bool (N,): True if fallback raised \bar{E}_{n,m} above E_{n,m}
    p_bounds_w: np.ndarray          # float64 (N, 2): [P_{min}, P_{max}] for offloading
    f_bounds_hz: np.ndarray         # float64 (N, 2): [f_{min}, f_{max}] for local computing


def compute_uplink_rate_bps(
    power_w: np.ndarray,
    channel_gain: np.ndarray,
    bandwidth_hz: np.ndarray,
    noise_psd_w_per_hz: float,
) -> np.ndarray:
    """Compute Shannon uplink data rate R = B * log2(1 + P * h / (B * N_0)) in bits/s."""
    b = np.maximum(bandwidth_hz, EPS)
    noise_power = np.maximum(b * noise_psd_w_per_hz, 1.0e-30)
    snr = np.maximum(0.0, power_w) * np.maximum(0.0, channel_gain) / noise_power
    return b * np.log2(1.0 + snr)


def compute_comm_delay_and_energy(
    power_w: np.ndarray,
    data_bits: np.ndarray,
    channel_gain: np.ndarray,
    bandwidth_hz: np.ndarray,
    noise_psd_w_per_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (rate_bps, comm_delay_s, comm_energy_j) for offloading power P > 0."""
    rate_bps = compute_uplink_rate_bps(power_w, channel_gain, bandwidth_hz, noise_psd_w_per_hz)
    valid = rate_bps > EPS
    safe_rate = np.where(valid, rate_bps, 1.0)
    t_comm_finite = data_bits / safe_rate
    t_comm = np.where(valid, t_comm_finite, np.inf)
    e_comm = np.where(valid, power_w * t_comm_finite, np.inf)
    return rate_bps, t_comm, e_comm


def _snap_to_feasible_discrete_levels(
    continuous_target: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    mode_feasible: np.ndarray,
    levels: np.ndarray,
    tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Snap target values onto discrete hardware levels strictly within [lb, ub]."""
    grid = np.asarray(levels, dtype=np.float64).reshape(1, -1)  # (1, M)
    in_bounds = (
        mode_feasible[:, None]
        & (grid >= lb[:, None] - tol)
        & (grid <= ub[:, None] + tol)
    )  # (N, M)
    any_valid = np.any(in_bounds, axis=1)  # (N,)
    dist = np.where(in_bounds, np.abs(grid - continuous_target[:, None]), np.inf)
    best_idx = np.argmin(dist, axis=1)
    snapped = np.where(any_valid, grid[0, best_idx], 0.0)
    return snapped, any_valid


class FeasibilityProjector:
    r"""Closed-form feasible region projection operator \Pi_{A_{n,m}}."""

    def __init__(
        self,
        k_chip: float = 1.0e-28,
        f_max_hz: float = 2.5e9,
        f_min_floor_hz: float = 1.0e7,
        p_max_w: float = 0.2,
        p_min_floor_w: float = 1.0e-6,
        noise_psd_w_per_hz: float = 5.0e-17,
        snr_gap_linear: float = 1.0,
        nlos_gain_threshold: float = 0.0,
        nlos_gain_multiplier: float = 1.0,
        fallback_mode: FallbackMode = "protected",
        safety_margin_eta: float = 0.25,
        rem_energy_cap_zeta: float = 0.20,
        bisection_iters: int = BISECTION_ITERS,
        mode_aware_fallback: bool = True,
    ) -> None:
        if fallback_mode not in VALID_FALLBACK_MODES:
            raise ValueError(
                f"fallback_mode must be one of {VALID_FALLBACK_MODES}, got {fallback_mode!r}"
            )
        if bisection_iters < 12:
            raise ValueError(f"bisection_iters must be >= 12 for <1e-7 accuracy, got {bisection_iters}")

        self.k_chip = float(k_chip)
        self.f_max_hz = float(f_max_hz)
        self.f_min_floor_hz = float(f_min_floor_hz)
        self.p_max_w = float(p_max_w)
        self.p_min_floor_w = float(p_min_floor_w)
        self.noise_psd_w_per_hz = float(noise_psd_w_per_hz)
        self.snr_gap_linear = max(1.0, float(snr_gap_linear))
        self.eff_noise_psd_w_per_hz = self.noise_psd_w_per_hz * self.snr_gap_linear
        self.nlos_gain_threshold = max(0.0, float(nlos_gain_threshold))
        self.nlos_gain_multiplier = float(nlos_gain_multiplier)
        self.fallback_mode: FallbackMode = fallback_mode
        self.safety_margin_eta = float(safety_margin_eta)
        self.rem_energy_cap_zeta = float(rem_energy_cap_zeta)
        self.bisection_iters = int(bisection_iters)
        self.mode_aware_fallback = bool(mode_aware_fallback)

    def compute_effective_budget(
        self,
        pred_budget_j: np.ndarray,
        rem_energy_j: np.ndarray,
        min_task_energy_j: np.ndarray,
        fallback_mode: Optional[FallbackMode] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""Compute effective energy upper bound \bar{E}_{n,m} and fallback_triggered flag."""
        mode = fallback_mode or self.fallback_mode
        if mode not in VALID_FALLBACK_MODES:
            raise ValueError(f"Invalid fallback_mode: {mode!r}")

        rem_e = np.maximum(0.0, np.asarray(rem_energy_j, dtype=np.float64))
        pred_e = np.maximum(0.0, np.asarray(pred_budget_j, dtype=np.float64))
        e_min = np.asarray(min_task_energy_j, dtype=np.float64)

        base_e = np.minimum(pred_e, rem_e)
        need_fb = np.isfinite(e_min) & (pred_e < e_min) & (rem_e > 0.0)

        if mode == "no_fallback":
            e_bar = base_e
        elif mode == "protected":
            # Controlled fallback within safety margin \eta and remaining battery share \zeta
            e_fb = np.minimum(
                (1.0 + self.safety_margin_eta) * np.where(np.isfinite(e_min), e_min, 0.0),
                self.rem_energy_cap_zeta * rem_e,
            )
            e_bar = np.where(need_fb, np.minimum(rem_e, np.maximum(pred_e, e_fb)), base_e)
        else:  # "unbounded_fallback"
            e_bar = np.where(need_fb, rem_e, base_e)

        fallback_triggered = need_fb & (e_bar > base_e + EPS)
        return e_bar, fallback_triggered

    def project(
        self,
        raw_actions: np.ndarray,
        data_bits: np.ndarray,
        cycles_per_bit: np.ndarray,
        max_delay_s: np.ndarray,
        channel_gain: np.ndarray,
        rem_energy_j: np.ndarray,
        pred_budget_j: np.ndarray,
        est_bandwidth_hz: np.ndarray,
        est_edge_delay_s: np.ndarray,
        fallback_mode: Optional[FallbackMode] = None,
        discrete_power_levels_w: Optional[np.ndarray] = None,
        discrete_freq_levels_hz: Optional[np.ndarray] = None,
    ) -> ProjectionResult:
        r"""Project normalized continuous actions \tilde{a} in [0, 1]^3 onto feasible set A_{n,m}."""
        act = np.asarray(raw_actions, dtype=np.float64)
        single_input = act.ndim == 1
        if single_input:
            act = act[None, :]
        if act.ndim != 2 or act.shape[1] != 3:
            raise ValueError(f"Expected raw_actions shape (N, 3) or (3,), got {act.shape}")

        n = act.shape[0]
        act_clipped = np.clip(act, 0.0, 1.0)
        tilde_x = act_clipped[:, 0]
        tilde_p = act_clipped[:, 1]
        tilde_f = act_clipped[:, 2]

        L_bits = np.broadcast_to(np.asarray(data_bits, dtype=np.float64), (n,))
        c_cpb = np.broadcast_to(np.asarray(cycles_per_bit, dtype=np.float64), (n,))
        T_hat = np.broadcast_to(np.asarray(max_delay_s, dtype=np.float64), (n,))
        h_raw = np.broadcast_to(np.asarray(channel_gain, dtype=np.float64), (n,))
        if self.nlos_gain_threshold > 0.0 and self.nlos_gain_multiplier != 1.0:
            h_gain = np.where(
                h_raw < self.nlos_gain_threshold,
                h_raw * self.nlos_gain_multiplier,
                h_raw,
            )
        else:
            h_gain = h_raw
        rem_e = np.maximum(0.0, np.broadcast_to(np.asarray(rem_energy_j, dtype=np.float64), (n,)))
        pred_e = np.maximum(0.0, np.broadcast_to(np.asarray(pred_budget_j, dtype=np.float64), (n,)))
        B_est = np.broadcast_to(np.asarray(est_bandwidth_hz, dtype=np.float64), (n,))
        T_proc_est = np.broadcast_to(np.asarray(est_edge_delay_s, dtype=np.float64), (n,))

        total_cycles = L_bits * c_cpb
        has_battery = rem_e > 0.0

        # ------------------------------------------------------------------
        # 1. Hardware + deadline physical bounds & minimum task energy e^{min}
        # ------------------------------------------------------------------
        # Local mode (x = 1): T^{local} = L * c / f <= \hat{T}  <=>  f >= L * c / \hat{T}
        f_min = np.maximum(self.f_min_floor_hz, total_cycles / np.maximum(T_hat, EPS))
        f_min = np.where(total_cycles / f_min > T_hat, f_min * (1.0 + 1.0e-14), f_min)
        local_hw_ok = has_battery & (T_hat > 0.0) & (f_min <= self.f_max_hz)
        e_local_min = np.where(local_hw_ok, self.k_chip * total_cycles * (f_min**2), np.inf)

        # Offloading mode (x = 0): T^{comm}(P) <= \hat{T} - T^{proc,est}
        t_comm_budget = T_hat - T_proc_est
        comm_time_ok = has_battery & (t_comm_budget > EPS) & (B_est > EPS) & (h_gain > 0.0)
        safe_denom = np.where(comm_time_ok, B_est * t_comm_budget, 1.0)
        req_spec_eff = np.where(comm_time_ok, L_bits / safe_denom, np.inf)

        # Guard exp2 overflow: 2^60 - 1 >> P_{max}, so req_spec_eff > 60 is guaranteed infeasible
        spec_eff_bounded = np.minimum(req_spec_eff, 60.0)
        noise_power = np.maximum(B_est * self.eff_noise_psd_w_per_hz, 1.0e-30)
        cnr = np.maximum(h_gain / noise_power, 1.0e-30)
        p_delay_lb = (np.exp2(spec_eff_bounded) - 1.0) / cnr

        p_min = np.where(
            comm_time_ok & (req_spec_eff <= 60.0),
            np.maximum(self.p_min_floor_w, p_delay_lb),
            np.inf,
        )
        # Guard 1-ULP floating-point rounding on delay constraint at p_min
        p_min_eval = np.where(np.isfinite(p_min), p_min, self.p_max_w)
        _, t_comm_pmin, _ = compute_comm_delay_and_energy(
            p_min_eval, L_bits, h_gain, B_est, self.eff_noise_psd_w_per_hz
        )
        p_min = np.where(
            np.isfinite(p_min) & (t_comm_pmin + T_proc_est > T_hat),
            p_min * (1.0 + 1.0e-12),
            p_min,
        )

        offload_hw_ok = comm_time_ok & np.isfinite(p_min) & (p_min <= self.p_max_w)
        p_min_safe = np.where(offload_hw_ok, p_min, self.p_max_w)
        _, _, e_offload_min_raw = compute_comm_delay_and_energy(
            p_min_safe, L_bits, h_gain, B_est, self.eff_noise_psd_w_per_hz
        )
        e_offload_min = np.where(offload_hw_ok, e_offload_min_raw, np.inf)

        e_local_min_eff = e_local_min
        if discrete_freq_levels_hz is not None:
            f_grid = np.asarray(discrete_freq_levels_hz, dtype=np.float64).reshape(1, -1)
            f_hw_valid = local_hw_ok[:, None] & (f_grid >= f_min[:, None] - 1.0e-3)
            has_f_disc = np.any(f_hw_valid, axis=1)
            f_min_disc = np.min(np.where(f_hw_valid, f_grid, np.inf), axis=1)
            e_local_min_eff = np.where(
                has_f_disc, self.k_chip * total_cycles * (f_min_disc**2), np.inf
            )

        e_offload_min_eff = e_offload_min
        if discrete_power_levels_w is not None:
            p_grid = np.asarray(discrete_power_levels_w, dtype=np.float64).reshape(1, -1)
            p_hw_valid = offload_hw_ok[:, None] & (p_grid >= p_min[:, None] - 1.0e-11)
            has_p_disc = np.any(p_hw_valid, axis=1)
            p_min_disc_safe = np.where(
                has_p_disc, np.min(np.where(p_hw_valid, p_grid, np.inf), axis=1), self.p_max_w
            )
            _, _, e_off_disc_raw = compute_comm_delay_and_energy(
                p_min_disc_safe, L_bits, h_gain, B_est, self.eff_noise_psd_w_per_hz
            )
            e_offload_min_eff = np.where(has_p_disc, e_off_disc_raw, np.inf)

        e_task_min = np.minimum(e_local_min_eff, e_offload_min_eff)
        prefer_local_pre = tilde_x >= 0.5
        e_selected_min = np.where(
            prefer_local_pre & np.isfinite(e_local_min_eff),
            e_local_min_eff,
            np.where(
                (~prefer_local_pre) & np.isfinite(e_offload_min_eff),
                e_offload_min_eff,
                e_task_min,
            ),
        )

        e_fb_ref = e_selected_min if self.mode_aware_fallback else e_task_min

        # ------------------------------------------------------------------
        # 2. Effective energy budget \bar{E}_{n,m} with fallback control
        # ------------------------------------------------------------------
        e_bar, fallback_triggered = self.compute_effective_budget(
            pred_budget_j=pred_e,
            rem_energy_j=rem_e,
            min_task_energy_j=e_fb_ref,
            fallback_mode=fallback_mode,
        )

        # ------------------------------------------------------------------
        # 3. Closed-form local frequency interval [f_{min}, f_{max}(\bar{E}_{n,m})]
        #    Parameterized linear mapping: f = f_{min} + \tilde{f} * (f_{max} - f_{min})
        # ------------------------------------------------------------------
        f_energy_ub = np.sqrt(np.maximum(0.0, e_bar) / np.maximum(self.k_chip * total_cycles, 1.0e-35))
        f_energy_ub = np.where(
            self.k_chip * total_cycles * (f_energy_ub**2) > e_bar,
            f_energy_ub * (1.0 - 1.0e-14),
            f_energy_ub,
        )
        f_max = np.minimum(self.f_max_hz, f_energy_ub)
        local_feasible = local_hw_ok & (e_local_min <= e_bar) & (f_min <= f_max)

        f_span = np.maximum(0.0, f_max - f_min)
        f_cand = np.where(
            local_feasible,
            f_min + tilde_f * f_span,
            0.0,
        )
        if discrete_freq_levels_hz is not None:
            f_cand, local_feasible = _snap_to_feasible_discrete_levels(
                continuous_target=f_cand,
                lb=f_min,
                ub=f_max,
                mode_feasible=local_feasible,
                levels=discrete_freq_levels_hz,
                tol=1.0e-3,
            )

        # ------------------------------------------------------------------
        # 4. Vectorized bisection for offloading power upper bound P_{max}(\bar{E}_{n,m})
        #    Parameterized linear mapping: P = P_{min} + \tilde{P} * (P_{max} - P_{min})
        # ------------------------------------------------------------------
        offload_feasible = offload_hw_ok & (e_offload_min <= e_bar)
        full_pmax = np.full(n, self.p_max_w, dtype=np.float64)
        _, _, e_at_pmax = compute_comm_delay_and_energy(
            full_pmax, L_bits, h_gain, B_est, self.eff_noise_psd_w_per_hz
        )

        needs_bisect = offload_feasible & (e_at_pmax > e_bar)
        lo = np.where(offload_feasible, p_min_safe, 0.0)
        hi = np.where(offload_feasible, full_pmax, 0.0)

        if np.any(needs_bisect):
            nb_idx = np.flatnonzero(needs_bisect)
            lo_nb = p_min_safe[nb_idx].copy()
            hi_nb = full_pmax[nb_idx].copy()
            L_nb = L_bits[nb_idx]
            b_nb = np.maximum(B_est[nb_idx], EPS)
            cnr_nb = cnr[nb_idx]
            ebar_nb = e_bar[nb_idx]
            for _ in range(self.bisection_iters):
                mid_nb = 0.5 * (lo_nb + hi_nb)
                ok_nb = (mid_nb * L_nb) <= (ebar_nb * b_nb * np.log2(1.0 + mid_nb * cnr_nb))
                lo_nb = np.where(ok_nb, mid_nb, lo_nb)
                hi_nb = np.where(ok_nb, hi_nb, mid_nb)
            _, _, e_lo = compute_comm_delay_and_energy(
                lo_nb, L_nb, h_gain[nb_idx], B_est[nb_idx], self.eff_noise_psd_w_per_hz
            )
            lo[nb_idx] = np.where(
                e_lo > ebar_nb,
                np.maximum(p_min_safe[nb_idx], lo_nb * (1.0 - 1.0e-14)),
                lo_nb,
            )

        p_max = np.where(
            ~offload_feasible,
            0.0,
            np.where(e_at_pmax <= e_bar, full_pmax, lo),
        )
        p_span = np.maximum(0.0, p_max - p_min_safe)
        p_cand = np.where(
            offload_feasible,
            p_min_safe + tilde_p * p_span,
            0.0,
        )
        if discrete_power_levels_w is not None:
            p_cand, offload_feasible = _snap_to_feasible_discrete_levels(
                continuous_target=p_cand,
                lb=p_min_safe,
                ub=p_max,
                mode_feasible=offload_feasible,
                levels=discrete_power_levels_w,
                tol=1.0e-11,
            )

        # ------------------------------------------------------------------
        # 5. Mode resolution & mandatory admission (no strategic dropping)
        # ------------------------------------------------------------------
        prefer_local = tilde_x >= 0.5
        choose_local = (prefer_local & local_feasible) | (
            (~prefer_local) & (~offload_feasible) & local_feasible
        )
        choose_offload = ((~prefer_local) & offload_feasible) | (
            prefer_local & (~local_hw_ok) & offload_feasible
        )

        admitted = choose_local | choose_offload
        mode_switched = (prefer_local & (~local_hw_ok) & choose_offload) | (
            (~prefer_local) & (~offload_feasible) & choose_local
        )

        # x_exec = 1 for local (and idle/unadmitted), 0 strictly for admitted MEC offloading
        x_exec = np.where(choose_offload, 0, 1).astype(np.int64)
        p_exec = np.where(choose_offload, p_cand, 0.0)
        f_exec = np.where(choose_local, f_cand, 0.0)

        p_bounds = np.stack(
            [np.where(offload_feasible, p_min_safe, 0.0), np.where(offload_feasible, p_max, 0.0)],
            axis=-1,
        )
        f_bounds = np.stack(
            [np.where(local_feasible, f_min, 0.0), np.where(local_feasible, f_max, 0.0)],
            axis=-1,
        )

        if single_input:
            return ProjectionResult(
                admitted=admitted[0:1],
                x_exec=x_exec[0:1],
                p_exec_w=p_exec[0:1],
                f_exec_hz=f_exec[0:1],
                effective_budget_j=e_bar[0:1],
                min_task_energy_j=e_task_min[0:1],
                local_feasible=local_feasible[0:1],
                offload_feasible=offload_feasible[0:1],
                mode_switched=mode_switched[0:1],
                fallback_triggered=fallback_triggered[0:1],
                p_bounds_w=p_bounds[0:1],
                f_bounds_hz=f_bounds[0:1],
            )

        return ProjectionResult(
            admitted=admitted,
            x_exec=x_exec,
            p_exec_w=p_exec,
            f_exec_hz=f_exec,
            effective_budget_j=e_bar,
            min_task_energy_j=e_task_min,
            local_feasible=local_feasible,
            offload_feasible=offload_feasible,
            mode_switched=mode_switched,
            fallback_triggered=fallback_triggered,
            p_bounds_w=p_bounds,
            f_bounds_hz=f_bounds,
        )
