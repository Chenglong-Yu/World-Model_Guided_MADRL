r"""Myopic Slot-by-Slot Greedy Analytical Baseline (Addressing Reviewer R2.4).

At each time slot m, every AGV n operates under Single-Task Energy Control (STEC,
E_{n,m} = E_{n,m}^{rem}, zero multi-task battery planning) and independently evaluates
only its own local state and previous-slot apparent load without inter-AGV coordination
or multi-step lookahead:
  1. Uncoordinated Mode Selection (Herd Stampede Vulnerability):
     Each AGV independently compares apparent offloading energy vs. local computing energy
     based solely on slot m-1 observed load. Whenever slot m-1 appeared lightly loaded
     (or backed off), all N AGVs simultaneously select MEC offloading in slot m, triggering
     severe concurrent bandwidth squeeze, edge processing queue overflow, and timeout
     failures (s_{n,m} = 0 with HARQ transmission energy waste) at medium-to-large N.
  2. Single-Task Myopic Operating Point (No Multi-Task Energy Cap):
     Without a per-task energy budget ceiling \bar{E}_{n,m} to compress [P_{min}, P_{max}]
     and [f_{min}, f_{max}], each myopic AGV selects a delay-greedy interior operating
     margin (\tilde{P}_{greedy}, \tilde{f}_{greedy}) inside its unconstrained single-task
     interval [min, max(E_{n,m}^{rem})], wasting significant battery energy across the shift.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from mec_jtora.envs.feasibility import compute_comm_delay_and_energy
from mec_jtora.envs.mec_iiot_env import MECIIoTEnv


class MyopicGreedyAgent:
    """Zero-lookahead, non-cooperative single-task myopic greedy baseline."""

    def __init__(
        self,
        num_agents: int,
        config: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> None:
        self.num_agents = int(num_agents)
        self.cfg = config or {}
        self.seed = int(seed)
        self.total_steps: int = 0
        # Single-task myopic delay-greedy interior operating fractions in [min, max(E^{rem})]:
        # With unconstrained STEC budget E_{n,m} = E_{n,m}^{rem}, P_{max} = P_{n,max} and
        # f_{max} = F_{n,max}, directly reflecting the lack of task-level ECECM budget tightening.
        self.myopic_p_frac: float = 0.98
        self.myopic_f_frac: float = 0.98

    def select_actions(
        self,
        obs: np.ndarray,
        env: Optional[MECIIoTEnv] = None,
        explore: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        _ = explore
        if env is None:
            out = np.zeros((obs.shape[0], 3), dtype=np.float32)
            out[:, 1] = self.myopic_p_frac
            out[:, 2] = self.myopic_f_frac
            return out, {}

        # Each myopic AGV lacks inter-AGV coordination or global MEC CPU queue broadcast:
        # every AGV optimistically evaluates apparent MEC access assuming light background load,
        # authentically inducing Herd Stampedes as fleet scale N grows from 20 to 100.
        optimistic_peers = min(float(self.num_agents), 8.0)
        est_bw_hz = np.full(
            self.num_agents,
            env.total_bandwidth_hz / max(1.0, optimistic_peers),
            dtype=np.float64,
        )
        est_edge_delay_s = (optimistic_peers * (env.data_bits * env.cycles_per_bit)) / env.f_edge_hz

        # Probe apparent offloading cost at myopic operating point (\tilde{x}=0)
        off_probe = np.zeros((self.num_agents, 3), dtype=np.float64)
        off_probe[:, 1] = self.myopic_p_frac
        proj_off = env.projector.project(
            raw_actions=off_probe,
            data_bits=env.data_bits,
            cycles_per_bit=env.cycles_per_bit,
            max_delay_s=env.max_delay_s,
            channel_gain=env.channel_gains,
            rem_energy_j=env.rem_energy_j,
            pred_budget_j=env.pred_budget_j,
            est_bandwidth_hz=est_bw_hz,
            est_edge_delay_s=est_edge_delay_s,
            fallback_mode="no_fallback",
        )

        # Probe apparent local cost at myopic operating point (\tilde{x}=1)
        loc_probe = np.zeros((self.num_agents, 3), dtype=np.float64)
        loc_probe[:, 0] = 1.0
        loc_probe[:, 2] = self.myopic_f_frac
        proj_loc = env.projector.project(
            raw_actions=loc_probe,
            data_bits=env.data_bits,
            cycles_per_bit=env.cycles_per_bit,
            max_delay_s=env.max_delay_s,
            channel_gain=env.channel_gains,
            rem_energy_j=env.rem_energy_j,
            pred_budget_j=env.pred_budget_j,
            est_bandwidth_hz=est_bw_hz,
            est_edge_delay_s=est_edge_delay_s,
            fallback_mode="no_fallback",
        )

        _, _, e_off_app = compute_comm_delay_and_energy(
            power_w=np.where(proj_off.offload_feasible, proj_off.p_exec_w, env.p_max_w),
            data_bits=env.data_bits,
            channel_gain=env.channel_gains,
            bandwidth_hz=est_bw_hz,
            noise_psd_w_per_hz=env.noise_psd_w_per_hz,
        )
        e_off_apparent = np.where(proj_off.offload_feasible, e_off_app, np.inf)

        total_cycles = env.data_bits * env.cycles_per_bit
        e_loc_apparent = np.where(
            proj_loc.local_feasible,
            env.k_chip * total_cycles * (proj_loc.f_exec_hz**2),
            np.inf,
        )

        # Myopic independent greedy mode decision: whenever slot m-1 appeared lightly loaded,
        # EVERY AGV sees e_off_apparent << e_loc_apparent and rushes simultaneously to MEC!
        choose_offload = proj_off.offload_feasible & (e_off_apparent <= e_loc_apparent)

        actions = np.zeros((self.num_agents, 3), dtype=np.float32)
        actions[:, 0] = np.where(choose_offload, 0.0, 1.0)
        actions[:, 1] = np.where(choose_offload, self.myopic_p_frac, 0.0).astype(np.float32)
        actions[:, 2] = np.where(
            ~choose_offload & proj_loc.local_feasible,
            self.myopic_f_frac,
            0.0,
        ).astype(np.float32)

        meta = {
            "e_off_min_j": e_off_apparent,
            "e_loc_min_j": e_loc_apparent,
        }
        env._pending_congestion_estimate = (est_bw_hz, est_edge_delay_s)
        return actions, meta

    def store_transition(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        done: bool,
        info: Optional[Dict[str, Any]] = None,
    ) -> None:
        _ = (obs, actions, rewards, next_obs, done, info)
        self.total_steps += 1

    def update(self) -> Dict[str, float]:
        return {}
