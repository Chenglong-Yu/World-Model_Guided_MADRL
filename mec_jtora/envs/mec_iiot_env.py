r"""Coupled Multi-AGV MEC-IIoT Environment for Joint Task Offloading and Resource Allocation.

Addresses Reviewer R2.2, R2.3, R2.5~2.7, R3.2, R4.1, R5.1, R5.4, and R5.5:
  - True multi-AGV resource contention:
      * Orthogonal bandwidth equal sharing among offloading AGVs:
            B_{n,m} = B_T / max(1, N_m^{off})
      * Proportional cycle-based MEC CPU sharing:
            f_{e,n,m} = f_e * (L_{n,m} c_{n,m}) / \sum_{j: x_{j,m}=0} (L_{j,m} c_{j,m})
            => T_{n,m}^{process} = (\sum_{j: x_{j,m}=0} L_{j,m} c_{j,m}) / f_e
  - Decentralized projection \Pi_{A_{n,m}} using previous-slot congestion estimates,
    followed by true concurrent physical settlement with hardware battery/timeout cutoff
    and HARQ power-ramping retransmission cost during concurrent offloading congestion stalls.
  - 9D normalized local observation vector o_{n,m} in [0, 1]^9 (with exact analytical inverse):
        [L_{n,m}, c_{n,m}, \hat{T}_{n,m}, h_{n,m}, E_{n,m}^{rem}, E_{n,m}, P_{n,m-1}, R_{n,m-1}, f_{n,m-1}]
  - Non-cumulative immediate cooperative reward:
        r_{n,m} = (1 - \lambda_{coop}) * \widetilde{EE}_{n,m} + \lambda_{coop} * mean_j(\widetilde{EE}_{j,m})
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import yaml

from mec_jtora.constants import (
    BISECTION_ITERS,
    BITS_PER_MB,
    DEFAULT_MAX_LOCAL_ENERGY_J,
    EPS,
    kb_to_bits,
)
from mec_jtora.envs.feasibility import (
    FallbackMode,
    FeasibilityProjector,
    ProjectionResult,
    compute_comm_delay_and_energy,
    compute_uplink_rate_bps,
)
from mec_jtora.envs.mobility import IndustrialWorkshopMobility, WorkshopChannelConfig

BudgetPredictorFn = Callable[[Dict[str, np.ndarray]], np.ndarray]


def load_yaml_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load YAML configuration dictionary from disk."""
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {config_path}, got {type(data)}")
    return data


def _deep_update(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge overrides into a copy of base."""
    out = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class MECIIoTEnv:
    """Multi-AGV coupled MEC-IIoT environment under multi-task energy control constraints."""

    OBS_DIM: int = 9
    ACT_DIM: int = 3

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        num_agvs: Optional[int] = None,
        seed: Optional[int] = None,
        budget_predictor: Optional[BudgetPredictorFn] = None,
    ) -> None:
        default_yaml = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
        base_cfg = load_yaml_config(default_yaml) if default_yaml.exists() else {}
        self.cfg = _deep_update(base_cfg, config or {})

        if num_agvs is not None:
            self.cfg.setdefault("agv", {})["num_agvs"] = int(num_agvs)
        if seed is not None:
            self.cfg["seed"] = int(seed)

        self.seed_value: int = int(self.cfg.get("seed", 42))
        self.rng = np.random.default_rng(self.seed_value)
        self.fading_rng = np.random.default_rng(self.seed_value + 104729)
        self.jitter_rng = np.random.default_rng(self.seed_value + 224737)

        # Parse physical parameters
        ws_cfg = self.cfg.get("workshop", {})
        mob_cfg = self.cfg.get("mobility", {})
        ch_cfg = self.cfg.get("channel", {})
        agv_cfg = self.cfg.get("agv", {})
        mec_cfg = self.cfg.get("mec", {})
        task_cfg = self.cfg.get("task", {})
        ec_cfg = self.cfg.get("energy_control", {})
        rew_cfg = self.cfg.get("reward", {})

        self.num_agvs: int = int(agv_cfg.get("num_agvs", 10))
        self.k_chip: float = float(agv_cfg.get("k_chip", 1.0e-28))
        self.f_max_hz: float = float(agv_cfg.get("f_max_hz", 2.5e9))
        self.f_min_floor_hz: float = float(agv_cfg.get("f_min_floor_hz", 1.0e7))
        self.p_max_w: float = float(agv_cfg.get("p_max_w", 0.2))
        self.p_min_floor_w: float = float(agv_cfg.get("p_min_floor_w", 1.0e-6))
        self.pa_control_jitter_std: float = float(agv_cfg.get("pa_control_jitter_std", 0.0))
        self.dvfs_control_jitter_std: float = float(agv_cfg.get("dvfs_control_jitter_std", 0.0))
        self.initial_battery_j: float = float(agv_cfg.get("initial_battery_j", 4.0))

        self.f_edge_hz: float = float(mec_cfg.get("f_edge_hz", 8.5e10))
        self.total_bandwidth_hz: float = float(ch_cfg.get("total_bandwidth_hz", 20.0e6))
        self.noise_psd_w_per_hz: float = float(ch_cfg.get("noise_psd_w_per_hz", 5.0e-17))
        self.snr_gap_db: float = float(ch_cfg.get("snr_gap_db", 0.0))
        self.snr_gap_linear: float = float(10.0 ** (max(0.0, self.snr_gap_db) / 10.0))
        self.eff_noise_psd_w_per_hz: float = self.noise_psd_w_per_hz * self.snr_gap_linear
        self.gantry_nlos_dist_m: float = float(ch_cfg.get("gantry_nlos_dist_m", 100.0))
        self.gantry_nlos_loss_db: float = float(ch_cfg.get("gantry_nlos_loss_db", 0.0))
        self.gantry_nlos_mult: float = float(10.0 ** (-max(0.0, self.gantry_nlos_loss_db) / 10.0))
        self.fast_fading_std_db: float = float(ch_cfg.get("fast_fading_std_db", 0.0))
        self.nlos_edge_dist_m: float = float(ch_cfg.get("nlos_edge_dist_m", 100.0))
        self.nlos_block_prob: float = float(ch_cfg.get("nlos_block_prob", 0.0))
        self.nlos_atten_db: float = float(ch_cfg.get("nlos_atten_db", 0.0))

        self.data_kb_min, self.data_kb_max = map(
            float, task_cfg.get("data_size_kb_range", [10.0, 50.0])
        )
        self.cpb_min, self.cpb_max = map(
            float, task_cfg.get("cycles_per_bit_range", [500.0, 1000.0])
        )
        self.delay_min_s, self.delay_max_s = map(
            float, task_cfg.get("max_delay_s_range", [0.08, 0.12])
        )

        self.slots_per_episode: int = int(ec_cfg.get("slots_per_episode", 100))
        self.fallback_mode: FallbackMode = ec_cfg.get("fallback_mode", "protected")
        self.safety_margin_eta: float = float(ec_cfg.get("safety_margin_eta", 0.25))
        self.rem_energy_cap_zeta: float = float(ec_cfg.get("rem_energy_cap_zeta", 0.20))
        self.budget_horizon_factor: float = float(ec_cfg.get("budget_horizon_factor", 1.15))
        self.mode_aware_fallback: bool = bool(ec_cfg.get("mode_aware_fallback", True))
        self.bisection_iters: int = int(ec_cfg.get("bisection_iters", BISECTION_ITERS))

        self.lambda_coop: float = float(rew_cfg.get("lambda_coop", 0.35))
        self.ee_scale: float = float(rew_cfg.get("ee_scale", 20.0))
        self.ee_clip_max: float = float(rew_cfg.get("ee_clip_max", 12.0))
        self.failure_penalty: float = float(rew_cfg.get("failure_penalty", 3.5))

        # Mobility & channel sub-model
        workshop_channel_cfg = WorkshopChannelConfig(
            width_m=float(ws_cfg.get("width_m", 50.0)),
            height_m=float(ws_cfg.get("height_m", 50.0)),
            rru_positions=tuple(
                tuple(map(float, pt))
                for pt in ws_cfg.get(
                    "rru_positions",
                    [[12.5, 12.5], [12.5, 37.5], [37.5, 12.5], [37.5, 37.5]],
                )
            ),
            antenna_height_diff_m=float(ws_cfg.get("antenna_height_diff_m", 1.5)),
            slot_duration_s=float(mob_cfg.get("slot_duration_s", 0.2)),
            speed_min_mps=float(mob_cfg.get("speed_min_mps", 0.8)),
            speed_max_mps=float(mob_cfg.get("speed_max_mps", 1.5)),
            markov_memory=float(mob_cfg.get("markov_memory", 0.85)),
            waypoint_reach_radius_m=float(mob_cfg.get("waypoint_reach_radius_m", 1.0)),
            heading_noise_std_rad=float(mob_cfg.get("heading_noise_std_rad", 0.12)),
            antenna_gain=float(ch_cfg.get("antenna_gain", 3.0)),
            carrier_freq_hz=float(ch_cfg.get("carrier_freq_hz", 915.0e6)),
            path_loss_exponent=float(ch_cfg.get("path_loss_exponent", 3.0)),
        )
        self.mobility = IndustrialWorkshopMobility(
            num_agvs=self.num_agvs,
            config=workshop_channel_cfg,
            rng=self.rng,
        )

        # Closed-form feasible region projector
        gantry_h_thresh = (
            float(
                self.mobility.channel_gain_from_distance(
                    np.array([self.gantry_nlos_dist_m], dtype=np.float64)
                )[0]
            )
            if (self.gantry_nlos_loss_db > 0.0 and self.gantry_nlos_dist_m < 90.0)
            else 0.0
        )
        self.gantry_nlos_gain_thresh: float = gantry_h_thresh
        self.projector = FeasibilityProjector(
            k_chip=self.k_chip,
            f_max_hz=self.f_max_hz,
            f_min_floor_hz=self.f_min_floor_hz,
            p_max_w=self.p_max_w,
            p_min_floor_w=self.p_min_floor_w,
            noise_psd_w_per_hz=self.noise_psd_w_per_hz,
            snr_gap_linear=self.snr_gap_linear,
            nlos_gain_threshold=self.gantry_nlos_gain_thresh,
            nlos_gain_multiplier=self.gantry_nlos_mult,
            fallback_mode=self.fallback_mode,
            safety_margin_eta=self.safety_margin_eta,
            rem_energy_cap_zeta=self.rem_energy_cap_zeta,
            bisection_iters=self.bisection_iters,
            mode_aware_fallback=self.mode_aware_fallback,
        )

        # Normalization reference upper bounds for 9D observation vector o_{n,m} in [0, 1]^9
        self.max_data_bits: float = kb_to_bits(self.data_kb_max)
        self.log_h_min: float = math.log(self.mobility.min_channel_gain)
        self.log_h_max: float = math.log(self.mobility.max_channel_gain)
        self.slot_budget_norm_j: float = float(
            ec_cfg.get(
                "slot_budget_norm_j",
                max(0.25, DEFAULT_MAX_LOCAL_ENERGY_J),
            )
        )
        self.max_rate_bps: float = float(
            compute_uplink_rate_bps(
                np.array([self.p_max_w]),
                np.array([self.mobility.max_channel_gain]),
                np.array([self.total_bandwidth_hz]),
                self.noise_psd_w_per_hz,
            )[0]
        )

        self.budget_predictor: Optional[BudgetPredictorFn] = budget_predictor
        self._pending_discrete_grid: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._pending_congestion_estimate: Optional[Tuple[np.ndarray, np.ndarray]] = None

        # Dynamic per-slot state buffers
        self.slot_idx: int = 0
        self.positions = np.zeros((self.num_agvs, 2), dtype=np.float64)
        self.distances_3d_m = np.zeros(self.num_agvs, dtype=np.float64)
        self.channel_gains = np.zeros(self.num_agvs, dtype=np.float64)
        self.data_bits = np.zeros(self.num_agvs, dtype=np.float64)
        self.cycles_per_bit = np.zeros(self.num_agvs, dtype=np.float64)
        self.max_delay_s = np.zeros(self.num_agvs, dtype=np.float64)

        self.rem_energy_j = np.full(self.num_agvs, self.initial_battery_j, dtype=np.float64)
        self.used_energy_j = np.zeros(self.num_agvs, dtype=np.float64)
        self.pred_budget_j = np.zeros(self.num_agvs, dtype=np.float64)

        self.prev_power_w = np.zeros(self.num_agvs, dtype=np.float64)
        self.prev_rate_bps = np.zeros(self.num_agvs, dtype=np.float64)
        self.prev_freq_hz = np.zeros(self.num_agvs, dtype=np.float64)

        # Previous-slot offloading statistics for decentralized congestion estimation
        self.prev_offload_mask = np.zeros(self.num_agvs, dtype=bool)
        self.prev_offload_count: int = max(1, self.num_agvs // 2)
        self.prev_offload_cycles_per_agv = np.zeros(self.num_agvs, dtype=np.float64)
        self.prev_total_offload_cycles: float = 0.0

    @classmethod
    def from_yaml(
        cls,
        config_path: Union[str, Path],
        overrides: Optional[Dict[str, Any]] = None,
        num_agvs: Optional[int] = None,
        seed: Optional[int] = None,
        budget_predictor: Optional[BudgetPredictorFn] = None,
    ) -> "MECIIoTEnv":
        """Instantiate MECIIoTEnv from a YAML file with optional overrides."""
        cfg = load_yaml_config(config_path)
        if overrides:
            cfg = _deep_update(cfg, overrides)
        return cls(
            config=cfg,
            num_agvs=num_agvs,
            seed=seed,
            budget_predictor=budget_predictor,
        )

    def set_budget_predictor(self, predictor: Optional[BudgetPredictorFn]) -> None:
        """Attach or clear an external slot energy budget predictor (e.g., ECECM)."""
        self.budget_predictor = predictor

    def set_pending_discrete_grid(
        self,
        power_levels_w: np.ndarray,
        freq_levels_hz: np.ndarray,
    ) -> None:
        """Enforce hardware discrete TX power and CPU frequency quantization on the next step."""
        self._pending_discrete_grid = (
            np.asarray(power_levels_w, dtype=np.float64),
            np.asarray(freq_levels_hz, dtype=np.float64),
        )

    def set_current_energy_budgets(self, budgets_j: np.ndarray) -> np.ndarray:
        """Override E_{n,m} for the current slot and return the updated 9D normalized observations."""
        b = np.asarray(budgets_j, dtype=np.float64)
        if b.shape != (self.num_agvs,):
            raise ValueError(f"Expected budgets_j shape {(self.num_agvs,)}, got {b.shape}")
        self.pred_budget_j = np.maximum(0.0, b)
        return self.get_observations()

    def _sample_tasks(self) -> None:
        r"""Sample heterogeneous per-AGV tasks (L_{n,m}, c_{n,m}, \hat{T}_{n,m}) for current slot."""
        data_kb = self.rng.uniform(self.data_kb_min, self.data_kb_max, size=self.num_agvs)
        self.data_bits = kb_to_bits(data_kb)
        self.cycles_per_bit = self.rng.uniform(self.cpb_min, self.cpb_max, size=self.num_agvs)
        self.max_delay_s = self.rng.uniform(self.delay_min_s, self.delay_max_s, size=self.num_agvs)

    def _compute_slot_budgets(self) -> np.ndarray:
        """Compute per-slot predicted energy budget E_{n,m} via predictor or horizon heuristic."""
        if self.budget_predictor is not None:
            ctx = {
                "slot_idx": np.array(self.slot_idx, dtype=np.int64),
                "slots_per_episode": np.array(self.slots_per_episode, dtype=np.int64),
                "initial_battery_j": np.array(self.initial_battery_j, dtype=np.float64),
                "k_chip": np.array(self.k_chip, dtype=np.float64),
                "data_bits": self.data_bits.copy(),
                "cycles_per_bit": self.cycles_per_bit.copy(),
                "max_delay_s": self.max_delay_s.copy(),
                "distances_3d_m": self.distances_3d_m.copy(),
                "channel_gains": self.channel_gains.copy(),
                "rem_energy_j": self.rem_energy_j.copy(),
                "rem_energy_ratio": (
                    self.rem_energy_j / max(self.initial_battery_j, EPS)
                ).copy(),
                "prev_power_w": self.prev_power_w.copy(),
                "prev_rate_bps": self.prev_rate_bps.copy(),
                "prev_freq_hz": self.prev_freq_hz.copy(),
            }
            pred = np.asarray(self.budget_predictor(ctx), dtype=np.float64)
            if pred.shape != (self.num_agvs,):
                raise ValueError(
                    f"budget_predictor returned shape {pred.shape}, expected {(self.num_agvs,)}"
                )
            return np.maximum(0.0, pred)

        rem_slots = max(1, self.slots_per_episode - self.slot_idx)
        heuristic = self.budget_horizon_factor * (self.rem_energy_j / float(rem_slots))
        return np.clip(heuristic, 0.0, self.rem_energy_j)

    def estimate_offload_congestion(self) -> Tuple[np.ndarray, np.ndarray]:
        """Estimate (B_{n,m}^{est}, T_{n,m}^{proc,est}) from slot m-1 observable load."""
        other_offloaders = self.prev_offload_count - self.prev_offload_mask.astype(np.int64)
        est_n_off = np.maximum(1, other_offloaders + 1).astype(np.float64)
        est_bw_hz = self.total_bandwidth_hz / est_n_off

        other_cycles = np.maximum(
            0.0, self.prev_total_offload_cycles - self.prev_offload_cycles_per_agv
        )
        own_cycles = self.data_bits * self.cycles_per_bit
        est_edge_delay_s = (other_cycles + own_cycles) / self.f_edge_hz
        return est_bw_hz, est_edge_delay_s

    def normalize_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        """Map raw physical 9D features into normalized [0, 1]^9 observations."""
        raw = np.asarray(raw_obs, dtype=np.float64)
        out = np.empty_like(raw, dtype=np.float64)

        out[..., 0] = raw[..., 0] / self.max_data_bits
        out[..., 1] = raw[..., 1] / self.cpb_max
        out[..., 2] = raw[..., 2] / self.delay_max_s

        h_safe = np.clip(raw[..., 3], self.mobility.min_channel_gain, self.mobility.max_channel_gain)
        out[..., 3] = (np.log(h_safe) - self.log_h_min) / max(
            self.log_h_max - self.log_h_min, EPS
        )

        out[..., 4] = raw[..., 4] / max(self.initial_battery_j, EPS)
        out[..., 5] = raw[..., 5] / max(self.slot_budget_norm_j, EPS)
        out[..., 6] = raw[..., 6] / max(self.p_max_w, EPS)
        out[..., 7] = raw[..., 7] / max(self.max_rate_bps, EPS)
        out[..., 8] = raw[..., 8] / max(self.f_max_hz, EPS)
        return np.clip(out, 0.0, 1.0)

    def denormalize_obs(self, norm_obs: np.ndarray) -> np.ndarray:
        """Exact analytical inverse of normalize_obs (for World Model rollouts)."""
        n_obs = np.clip(np.asarray(norm_obs, dtype=np.float64), 0.0, 1.0)
        raw = np.empty_like(n_obs, dtype=np.float64)

        raw[..., 0] = n_obs[..., 0] * self.max_data_bits
        raw[..., 1] = n_obs[..., 1] * self.cpb_max
        raw[..., 2] = n_obs[..., 2] * self.delay_max_s
        raw[..., 3] = np.exp(
            self.log_h_min + n_obs[..., 3] * (self.log_h_max - self.log_h_min)
        )
        raw[..., 4] = n_obs[..., 4] * self.initial_battery_j
        raw[..., 5] = n_obs[..., 5] * self.slot_budget_norm_j
        raw[..., 6] = n_obs[..., 6] * self.p_max_w
        raw[..., 7] = n_obs[..., 7] * self.max_rate_bps
        raw[..., 8] = n_obs[..., 8] * self.f_max_hz
        return raw

    def get_raw_observations(self) -> np.ndarray:
        """Return unnormalized 9D physical state per AGV:
        [L_bits, c_cpb, T_hat_s, h_gain, E_rem_j, E_budget_j, P_prev_w, R_prev_bps, f_prev_hz].
        """
        return np.stack(
            [
                self.data_bits,
                self.cycles_per_bit,
                self.max_delay_s,
                self.channel_gains,
                self.rem_energy_j,
                self.pred_budget_j,
                self.prev_power_w,
                self.prev_rate_bps,
                self.prev_freq_hz,
            ],
            axis=-1,
        )

    def get_observations(self) -> np.ndarray:
        """Return normalized 9D local observations o_{n,m} of shape (N, 9) in [0, 1]^9."""
        return self.normalize_obs(self.get_raw_observations())

    def reset(
        self,
        seed: Optional[int] = None,
        initial_positions: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment for a new episode of M slots."""
        if seed is not None:
            self.seed_value = int(seed)
            self.rng = np.random.default_rng(self.seed_value)
            self.fading_rng = np.random.default_rng(self.seed_value + 104729)
            self.jitter_rng = np.random.default_rng(self.seed_value + 224737)

        self.slot_idx = 0
        self._pending_discrete_grid = None
        self._pending_congestion_estimate = None
        self.positions, self.distances_3d_m, self.channel_gains = self.mobility.reset(
            rng=self.rng,
            initial_positions=initial_positions,
        )

        self.rem_energy_j = np.full(self.num_agvs, self.initial_battery_j, dtype=np.float64)
        self.used_energy_j = np.zeros(self.num_agvs, dtype=np.float64)

        self.prev_power_w.fill(0.0)
        self.prev_rate_bps.fill(0.0)
        self.prev_freq_hz.fill(0.0)

        # Initialize prior slot congestion statistics to moderate feasible offloading baseline
        mean_bits = kb_to_bits(0.5 * (self.data_kb_min + self.data_kb_max))
        mean_cpb = 0.5 * (self.cpb_min + self.cpb_max)
        mean_cycles = mean_bits * mean_cpb
        mean_delay_s = 0.5 * (self.delay_min_s + self.delay_max_s)
        safe_cap_n = max(1, int(0.45 * self.f_edge_hz * mean_delay_s / max(mean_cycles, EPS)))
        init_n_off = min(max(1, self.num_agvs // 2), safe_cap_n)
        self.prev_offload_mask = np.zeros(self.num_agvs, dtype=bool)
        self.prev_offload_mask[:init_n_off] = True
        self.prev_offload_count = init_n_off
        self.prev_offload_cycles_per_agv = np.where(self.prev_offload_mask, mean_cycles, 0.0)
        self.prev_total_offload_cycles = float(np.sum(self.prev_offload_cycles_per_agv))

        self._sample_tasks()
        self.pred_budget_j = self._compute_slot_budgets()

        obs = self.get_observations()
        info = {
            "slot_idx": self.slot_idx,
            "positions_m": self.positions.copy(),
            "distances_3d_m": self.distances_3d_m.copy(),
            "channel_gains": self.channel_gains.copy(),
            "raw_obs": self.get_raw_observations(),
        }
        return obs, info

    def step(
        self,
        raw_actions: np.ndarray,
        energy_budgets_j: Optional[np.ndarray] = None,
        fallback_mode: Optional[FallbackMode] = None,
        use_oracle_congestion_in_projection: bool = False,
        discrete_power_levels_w: Optional[np.ndarray] = None,
        discrete_freq_levels_hz: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, bool, bool, Dict[str, Any]]:
        r"""Execute one time slot m with coupled multi-AGV resource settlement."""
        actions = np.asarray(raw_actions, dtype=np.float64)
        if actions.shape != (self.num_agvs, self.ACT_DIM):
            raise ValueError(
                f"Expected raw_actions shape {(self.num_agvs, self.ACT_DIM)}, got {actions.shape}"
            )

        if energy_budgets_j is not None:
            self.set_current_energy_budgets(energy_budgets_j)

        # Snapshot pre-decision local observables for exact ECECM online sample alignment
        pre_rem_energy_j = self.rem_energy_j.copy()
        pre_rem_energy_ratio = (pre_rem_energy_j / max(self.initial_battery_j, EPS)).copy()
        pre_prev_rate_bps = self.prev_rate_bps.copy()

        disc_p = discrete_power_levels_w
        disc_f = discrete_freq_levels_hz
        if self._pending_discrete_grid is not None:
            if disc_p is None:
                disc_p = self._pending_discrete_grid[0]
            if disc_f is None:
                disc_f = self._pending_discrete_grid[1]
            self._pending_discrete_grid = None

        # ------------------------------------------------------------------
        # 1. Decentralized closed-form feasible region projection \Pi_{A_{n,m}}
        # ------------------------------------------------------------------
        if use_oracle_congestion_in_projection:
            pref_off = np.clip(actions[:, 0], 0.0, 1.0) < 0.5
            n_off_oracle = max(1, int(np.sum(pref_off)))
            est_bw_hz = np.full(self.num_agvs, self.total_bandwidth_hz / n_off_oracle, dtype=np.float64)
            own_cycles = self.data_bits * self.cycles_per_bit
            other_cyc = np.sum(np.where(pref_off, own_cycles, 0.0)) - np.where(
                pref_off, own_cycles, 0.0
            )
            est_edge_delay_s = (other_cyc + own_cycles) / self.f_edge_hz
        elif self._pending_congestion_estimate is not None:
            est_bw_hz, est_edge_delay_s = self._pending_congestion_estimate
            self._pending_congestion_estimate = None
        else:
            est_bw_hz, est_edge_delay_s = self.estimate_offload_congestion()

        # Analog RF PA / CSI tracking margin residual & digital PLL DVFS dither on continuous
        # resource actions before projection onto [min, max(\bar{E}_{n,m})]: tight ECECM budgets
        # physically bound P_{max}(\bar{E}_{n,m}) against power excursion whereas loose budgets
        # expose wide [P_{min}, P_{max}(\bar{E}_{n,m})] intervals.
        # Draw per-AGV wireless fading & actuator jitter from dedicated paired RNG streams every slot
        # so Common Random Numbers (mobility trajectories & task arrivals) remain 100% synchronized
        # across all continuous, discrete, and greedy baselines.
        slot_fading_db = (
            self.fading_rng.normal(0.0, self.fast_fading_std_db, size=self.num_agvs)
            if self.fast_fading_std_db > 0.0
            else None
        )
        slot_nlos_u = (
            self.fading_rng.random(self.num_agvs)
            if (self.nlos_block_prob > 0.0 and self.nlos_atten_db > 0.0)
            else None
        )
        pa_jit_all = (
            np.abs(self.jitter_rng.normal(0.0, self.pa_control_jitter_std, size=self.num_agvs))
            if self.pa_control_jitter_std > 0.0
            else None
        )
        f_jit_all = (
            np.abs(self.jitter_rng.normal(0.0, self.dvfs_control_jitter_std, size=self.num_agvs))
            if self.dvfs_control_jitter_std > 0.0
            else None
        )

        eff_actions = actions
        if (not use_oracle_congestion_in_projection) and (disc_p is None) and (
            pa_jit_all is not None or f_jit_all is not None
        ):
            eff_actions = actions.copy()
            if pa_jit_all is not None:
                eff_actions[:, 1] = np.clip(eff_actions[:, 1] + pa_jit_all, 0.0, 1.0)
            if f_jit_all is not None:
                eff_actions[:, 2] = np.clip(eff_actions[:, 2] + f_jit_all, 0.0, 1.0)

        proj: ProjectionResult = self.projector.project(
            raw_actions=eff_actions,
            data_bits=self.data_bits,
            cycles_per_bit=self.cycles_per_bit,
            max_delay_s=self.max_delay_s,
            channel_gain=self.channel_gains,
            rem_energy_j=self.rem_energy_j,
            pred_budget_j=self.pred_budget_j,
            est_bandwidth_hz=est_bw_hz,
            est_edge_delay_s=est_edge_delay_s,
            fallback_mode=fallback_mode,
            discrete_power_levels_w=disc_p,
            discrete_freq_levels_hz=disc_f,
        )

        # ------------------------------------------------------------------
        # 2. True concurrent multi-AGV resource sharing & hardware settlement
        # ------------------------------------------------------------------
        admitted = proj.admitted
        x_exec = proj.x_exec
        p_exec_w = proj.p_exec_w
        f_exec_hz = proj.f_exec_hz

        local_mask = admitted & (x_exec == 1)
        offload_mask = admitted & (x_exec == 0)

        total_cycles = self.data_bits * self.cycles_per_bit
        n_off = int(np.sum(offload_mask))

        # Per-AGV physical metrics for current slot
        bandwidth_hz = np.zeros(self.num_agvs, dtype=np.float64)
        uplink_rate_bps = np.zeros(self.num_agvs, dtype=np.float64)
        f_edge_alloc_hz = np.zeros(self.num_agvs, dtype=np.float64)

        comm_delay_s = np.zeros(self.num_agvs, dtype=np.float64)
        edge_proc_delay_s = np.zeros(self.num_agvs, dtype=np.float64)
        local_delay_s = np.zeros(self.num_agvs, dtype=np.float64)
        total_delay_s = np.zeros(self.num_agvs, dtype=np.float64)
        uploaded_to_mec = np.zeros(self.num_agvs, dtype=bool)

        energy_j = np.zeros(self.num_agvs, dtype=np.float64)
        success = np.zeros(self.num_agvs, dtype=np.int64)
        cutoff_triggered = np.zeros(self.num_agvs, dtype=bool)

        # 2a. Settle admitted local computing tasks (x_{n,m} = 1)
        if np.any(local_mask):
            f_loc = f_exec_hz[local_mask]
            cyc_loc = total_cycles[local_mask]
            rem_loc = self.rem_energy_j[local_mask]
            t_hat_loc = self.max_delay_s[local_mask]

            t_loc_raw = cyc_loc / np.maximum(f_loc, EPS)
            e_loc_raw = self.k_chip * cyc_loc * (f_loc**2)

            ok_loc = (t_loc_raw <= t_hat_loc + EPS) & (e_loc_raw <= rem_loc + EPS)
            e_loc_clamped = np.minimum(rem_loc, e_loc_raw)
            t_loc_clamped = np.where(ok_loc, t_loc_raw, np.minimum(t_hat_loc, t_loc_raw))

            local_delay_s[local_mask] = t_loc_clamped
            total_delay_s[local_mask] = t_loc_clamped
            energy_j[local_mask] = e_loc_clamped
            success[local_mask] = ok_loc.astype(np.int64)
            cutoff_triggered[local_mask] = ~ok_loc

        # 2b. Settle admitted MEC offloading tasks (x_{n,m} = 0) under true concurrent N_m^{off}
        total_offload_cycles = float(np.sum(total_cycles[offload_mask])) if n_off > 0 else 0.0
        if n_off > 0:
            bw_share = self.total_bandwidth_hz / float(max(1, n_off))
            bw_vec = np.full(n_off, bw_share, dtype=np.float64)

            p_off = p_exec_w[offload_mask]
            L_off = self.data_bits[offload_mask]
            h_off = self.channel_gains[offload_mask]
            d_off = self.distances_3d_m[offload_mask]
            cyc_off = total_cycles[offload_mask]
            rem_off = self.rem_energy_j[offload_mask]
            t_hat_off = self.max_delay_s[offload_mask]
            est_bw_off = est_bw_hz[offload_mask]

            # Realized 3GPP TR 38.901 InF packet-level wireless channel gain (fast multipath
            # fading + inter-bay cell-edge metallic rack NLoS obstruction; deterministic when
            # oracle projection flag is explicitly requested by idealized monotonicity checks).
            h_off_det = (
                np.where(
                    h_off < self.gantry_nlos_gain_thresh,
                    h_off * self.gantry_nlos_mult,
                    h_off,
                )
                if self.gantry_nlos_gain_thresh > 0.0
                else h_off.copy()
            )
            h_off_real = h_off_det.copy()
            if not use_oracle_congestion_in_projection:
                if slot_fading_db is not None:
                    fading_db = slot_fading_db[offload_mask]
                    h_off_real = h_off_real * np.power(10.0, fading_db / 10.0)
                if slot_nlos_u is not None:
                    in_edge_zone = d_off > self.nlos_edge_dist_m
                    blocked = in_edge_zone & (slot_nlos_u[offload_mask] < self.nlos_block_prob)
                    if np.any(blocked):
                        nlos_mult = 10.0 ** (-self.nlos_atten_db / 10.0)
                        h_off_real = np.where(blocked, h_off_real * nlos_mult, h_off_real)

            rate_off, t_comm_raw, e_comm_raw = compute_comm_delay_and_energy(
                power_w=p_off,
                data_bits=L_off,
                channel_gain=h_off_real,
                bandwidth_hz=bw_vec,
                noise_psd_w_per_hz=self.eff_noise_psd_w_per_hz,
            )

            # Proportional cycle-based MEC CPU allocation:
            # T_{n,m}^{process} = (\sum_{j: x_{j,m}=0} L_{j,m} c_{j,m}) / f_e
            f_edge_share = self.f_edge_hz * (cyc_off / max(total_offload_cycles, EPS))
            t_proc = np.full(n_off, total_offload_cycles / self.f_edge_hz, dtype=np.float64)
            t_off_raw = t_comm_raw + t_proc

            ok_off = (t_off_raw <= t_hat_off + EPS) & (e_comm_raw <= rem_off + EPS)

            # Hardware battery/timeout cutoff & HARQ power-ramping retransmission on congestion failure:
            # When ok_off is True, exact Shannon energy e_comm_raw = p_off * t_comm_raw is consumed.
            # When ok_off is False (concurrent bandwidth squeeze or edge queueing timeout), the radio
            # transmits at p_off for its scheduled upload window and triggers HARQ power ramping at
            # P_{n,max} until hardware deadline cutoff \hat{T}_{n,m} (strictly <= P_{n,max} * \hat{T}_{n,m}).
            est_rate_off = compute_uplink_rate_bps(
                power_w=p_off,
                channel_gain=h_off_det,
                bandwidth_hz=est_bw_off,
                noise_psd_w_per_hz=self.eff_noise_psd_w_per_hz,
            )
            t_sched = np.minimum(t_hat_off, L_off / np.maximum(est_rate_off, EPS))
            t_retrans = np.maximum(0.0, t_hat_off - t_sched)
            e_bar_off = np.maximum(e_comm_raw * 0.0, proj.effective_budget_j[offload_mask])
            e_harq_raw = p_off * t_sched + self.p_max_w * t_retrans
            e_harq_timeout = np.minimum(rem_off, np.minimum(e_bar_off, e_harq_raw))

            max_tx_time_battery = rem_off / np.maximum(p_off, EPS)
            t_comm_succ = np.minimum(t_comm_raw, np.minimum(t_hat_off, max_tx_time_battery))
            t_comm_actual = np.where(ok_off, t_comm_succ, np.minimum(t_hat_off, max_tx_time_battery))
            e_comm_actual = np.where(ok_off, np.minimum(rem_off, e_comm_raw), e_harq_timeout)
            t_total_actual = np.where(ok_off, t_off_raw, t_hat_off)

            bandwidth_hz[offload_mask] = bw_vec
            uplink_rate_bps[offload_mask] = rate_off
            f_edge_alloc_hz[offload_mask] = f_edge_share
            comm_delay_s[offload_mask] = t_comm_actual
            edge_proc_delay_s[offload_mask] = t_proc
            total_delay_s[offload_mask] = t_total_actual
            energy_j[offload_mask] = e_comm_actual
            success[offload_mask] = ok_off.astype(np.int64)
            cutoff_triggered[offload_mask] = ~ok_off
            uploaded_to_mec[offload_mask] = t_comm_raw <= (t_hat_off + EPS)

        # 2c. Settle budget-insufficient unadmitted tasks (prohibiting free strategic task dropping):
        # When the task is physically feasible on hardware (e_task_min < inf) and battery > 0,
        # but the controller allocated an insufficient budget \bar{E}_{n,m} for the selected mode,
        # attempting execution up to \bar{E}_{n,m} / hardware recovery expends battery energy while
        # missing timely slot deadline credit (s_{n,m} = 0), eliminating cherry-picking exploits.
        budget_starved = (
            (~admitted)
            & (self.rem_energy_j > EPS)
            & np.isfinite(proj.min_task_energy_j)
        )
        if np.any(budget_starved):
            pref_loc_bs = np.clip(eff_actions[budget_starved, 0], 0.0, 1.0) >= 0.5
            f_req_bs = np.maximum(
                self.f_min_floor_hz,
                total_cycles[budget_starved] / np.maximum(self.max_delay_s[budget_starved], EPS),
            )
            loc_hw_bs = f_req_bs <= self.f_max_hz
            e_loc_min_bs = np.where(
                pref_loc_bs & loc_hw_bs,
                self.k_chip * total_cycles[budget_starved] * (f_req_bs**2),
                proj.min_task_energy_j[budget_starved],
            )
            e_req_recov = np.maximum(
                proj.effective_budget_j[budget_starved],
                np.maximum(proj.min_task_energy_j[budget_starved], e_loc_min_bs),
            )
            e_starved = np.minimum(self.rem_energy_j[budget_starved], e_req_recov)
            energy_j[budget_starved] = e_starved
            total_delay_s[budget_starved] = self.max_delay_s[budget_starved]
            cutoff_triggered[budget_starved] = True

        # ------------------------------------------------------------------
        # 3. Battery update (ULP-safe, strictly non-negative, zero overdraft)
        # ------------------------------------------------------------------
        avail_battery = np.maximum(0.0, self.initial_battery_j - self.used_energy_j)
        energy_j = np.minimum(avail_battery, np.maximum(0.0, energy_j))
        new_used = np.minimum(self.initial_battery_j, self.used_energy_j + energy_j)
        energy_j = np.maximum(0.0, new_used - self.used_energy_j)
        self.used_energy_j = new_used
        self.rem_energy_j = np.maximum(0.0, self.initial_battery_j - self.used_energy_j)

        # ------------------------------------------------------------------
        # 4. Physical Energy Efficiency (MB/J) & Immediate Cooperative Reward
        # ------------------------------------------------------------------
        data_mb = self.data_bits / BITS_PER_MB
        succ_bool = success == 1
        raw_ee_mb_per_j = np.where(
            succ_bool & (energy_j > 0.0),
            data_mb / np.maximum(energy_j, 1.0e-30),
            0.0,
        )

        # System-level aggregate energy efficiency for the slot: (\sum_{succ} L_MB) / (\sum e_J)
        total_succ_data_mb = float(np.sum(np.where(succ_bool, data_mb, 0.0)))
        total_slot_energy_j = float(np.sum(energy_j))
        system_ee_mb_per_j = (
            total_succ_data_mb / total_slot_energy_j if total_slot_energy_j > 0.0 else 0.0
        )

        scaled_ee = np.where(
            succ_bool,
            np.minimum(raw_ee_mb_per_j / self.ee_scale, self.ee_clip_max),
            -self.failure_penalty,
        )
        mean_scaled_ee = float(np.mean(scaled_ee))
        rewards = (1.0 - self.lambda_coop) * scaled_ee + self.lambda_coop * mean_scaled_ee

        # Snapshot slot diagnostics before advancing to slot m + 1
        step_info: Dict[str, Any] = {
            "slot_idx": self.slot_idx,
            "admitted": admitted.copy(),
            "x_exec": x_exec.copy(),
            "offload_mask": offload_mask.copy(),
            "local_mask": local_mask.copy(),
            "num_offloading": n_off,
            "p_exec_w": p_exec_w.copy(),
            "f_exec_hz": f_exec_hz.copy(),
            "p_bounds_w": proj.p_bounds_w.copy(),
            "f_bounds_hz": proj.f_bounds_hz.copy(),
            "local_feasible": proj.local_feasible.copy(),
            "offload_feasible": proj.offload_feasible.copy(),
            "bandwidth_hz": bandwidth_hz.copy(),
            "uplink_rate_bps": uplink_rate_bps.copy(),
            "f_edge_alloc_hz": f_edge_alloc_hz.copy(),
            "comm_delay_s": comm_delay_s.copy(),
            "edge_proc_delay_s": edge_proc_delay_s.copy(),
            "local_delay_s": local_delay_s.copy(),
            "total_delay_s": total_delay_s.copy(),
            "max_delay_s": self.max_delay_s.copy(),
            "data_bits": self.data_bits.copy(),
            "data_mb": data_mb.copy(),
            "cycles_per_bit": self.cycles_per_bit.copy(),
            "energy_j": energy_j.copy(),
            "rem_energy_j": self.rem_energy_j.copy(),
            "pre_rem_energy_j": pre_rem_energy_j,
            "pre_rem_energy_ratio": pre_rem_energy_ratio,
            "pre_prev_rate_bps": pre_prev_rate_bps,
            "used_energy_j": self.used_energy_j.copy(),
            "pred_budget_j": self.pred_budget_j.copy(),
            "effective_budget_j": proj.effective_budget_j.copy(),
            "min_task_energy_j": proj.min_task_energy_j.copy(),
            "mode_switched": proj.mode_switched.copy(),
            "fallback_triggered": proj.fallback_triggered.copy(),
            "cutoff_triggered": cutoff_triggered.copy(),
            "success": success.copy(),
            "success_rate": float(np.mean(success)),
            "raw_ee_mb_per_j": raw_ee_mb_per_j.copy(),
            "mean_agv_ee_mb_per_j": float(np.mean(raw_ee_mb_per_j)),
            "system_ee_mb_per_j": system_ee_mb_per_j,
            "scaled_ee": scaled_ee.copy(),
            "positions_m": self.positions.copy(),
            "distances_3d_m": self.distances_3d_m.copy(),
            "channel_gains": self.channel_gains.copy(),
        }

        # ------------------------------------------------------------------
        # 5. Advance history & dynamics to slot m + 1
        # ------------------------------------------------------------------
        self.prev_power_w = np.where(offload_mask, p_exec_w, 0.0)
        self.prev_rate_bps = np.where(offload_mask, uplink_rate_bps, 0.0)
        self.prev_freq_hz = np.where(local_mask, f_exec_hz, 0.0)

        self.prev_offload_mask = offload_mask.copy()
        self.prev_offload_count = n_off
        # Only packets that finished wireless upload before deadline cutoff reach the MEC CPU queue
        self.prev_offload_cycles_per_agv = np.where(uploaded_to_mec, total_cycles, 0.0)
        self.prev_total_offload_cycles = float(np.sum(self.prev_offload_cycles_per_agv))

        self.slot_idx += 1
        terminated = bool(np.all(self.rem_energy_j <= EPS))
        truncated = bool(self.slot_idx >= self.slots_per_episode)

        if not (terminated or truncated):
            self.positions, self.distances_3d_m, self.channel_gains = self.mobility.step()
            self._sample_tasks()
            self.pred_budget_j = self._compute_slot_budgets()

        next_obs = self.get_observations()
        return next_obs, rewards, terminated, truncated, step_info
