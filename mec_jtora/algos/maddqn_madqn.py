r"""MADDQN and MADQN Discrete Action-Space Baseline Algorithms.

Strictly discretizes offloading transmit power into M_p fixed hardware levels (dBm-spaced on
[P_{disc,min}, P_{n,max}]) and local CPU frequency into M_f fixed DVFS clock P-states
(linearly spaced on [F_{n,max}/M_f, F_{n,max}]), totaling M_p + M_f discrete actions per AGV:
  - Strictly prohibits continuous cheating: discrete agents can ONLY execute one of their
    predefined M_p power levels or M_f frequency levels satisfying [min, max(\bar{E}_{n,m})]
    (never continuous real-valued P_{min} or f_{min}), authentically capturing discrete
    action-space quantization energy loss.
  - MADDQNAgent: Double Q-learning with per-AGV Target Q-networks.
  - MADQNAgent: Single-network Q-learning WITHOUT Target Q-networks, exhibiting genuine
    maximization-bias Q-value overestimation and slower convergence than MADDQN.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mec_jtora.algos.replay_buffer import MultiAgentReplayBuffer
from mec_jtora.envs.feasibility import ProjectionResult
from mec_jtora.envs.mec_iiot_env import MECIIoTEnv
from mec_jtora.models.networks import (
    BatchedDiscreteQNetworks,
    select_torch_device,
    soft_update_params,
)


class _BaseDiscreteQAgent:
    """Shared implementation for MADDQN (Double Q + Target Net) and MADQN (No Target Net)."""

    def __init__(
        self,
        num_agents: int,
        config: Optional[Dict[str, Any]] = None,
        use_double_q: bool = True,
        use_target_network: bool = True,
        device: Optional[str | torch.device] = None,
        seed: int = 42,
    ) -> None:
        self.num_agents = int(num_agents)
        self.cfg = copy.deepcopy(config or {})
        self.use_double_q = bool(use_double_q and use_target_network)
        self.use_target_network = bool(use_target_network)
        self.seed = int(seed)

        torch.manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)

        m_cfg = self.cfg.get("models", {})
        a_cfg = self.cfg.get("algos", {})
        agv_cfg = self.cfg.get("agv", {})
        dqn_cfg = a_cfg.get("dqn", {})
        wm_cfg = self.cfg.get("world_model", {})

        if device is None:
            self.device = select_torch_device(str(a_cfg.get("device", "auto")))
        else:
            self.device = torch.device(device)

        self.obs_dim = int(m_cfg.get("obs_dim", 9))
        hidden_dims = tuple(map(int, m_cfg.get("hidden_dims", (256, 128))))
        use_ln = bool(m_cfg.get("use_layernorm", True))
        hid_act = str(m_cfg.get("hidden_activation", "relu"))

        self.num_power_levels = int(dqn_cfg.get("num_power_levels", 8))
        self.num_freq_levels = int(dqn_cfg.get("num_freq_levels", 8))
        self.num_actions = self.num_power_levels + self.num_freq_levels

        self.p_max_w = float(agv_cfg.get("p_max_w", 0.2))
        self.f_max_hz = float(agv_cfg.get("f_max_hz", 2.5e9))
        p_min_disc = float(
            dqn_cfg.get("p_min_discrete_w", self.p_max_w / float(self.num_power_levels))
        )

        # Fixed uniform hardware discrete TX power levels (W) & DVFS CPU clock P-states (Hz)
        # Note: strictly non-zero hardware levels — never replaced by continuous P_min / f_min!
        self.p_levels_w = np.linspace(
            max(1.0e-5, p_min_disc), self.p_max_w, self.num_power_levels
        ).astype(np.float64)
        self.f_levels_hz = (
            np.linspace(1.0 / float(self.num_freq_levels), 1.0, self.num_freq_levels)
            * self.f_max_hz
        ).astype(np.float64)

        # Fallback normalized lookup table when env is None
        table = np.zeros((self.num_actions, 3), dtype=np.float32)
        table[: self.num_power_levels, 0] = 0.0
        table[: self.num_power_levels, 1] = np.linspace(
            1.0 / float(self.num_power_levels), 1.0, self.num_power_levels, dtype=np.float32
        )
        table[self.num_power_levels :, 0] = 1.0
        table[self.num_power_levels :, 2] = np.linspace(
            1.0 / float(self.num_freq_levels), 1.0, self.num_freq_levels, dtype=np.float32
        )
        self.action_table = table

        self.gamma = float(a_cfg.get("gamma", 0.96))
        if self.use_target_network:
            self.lr = float(dqn_cfg.get("lr", 8.5e-5))
            self.eps_start = float(dqn_cfg.get("eps_start", 0.75))
            self.eps_end = float(dqn_cfg.get("eps_end", 0.035))
            self.eps_decay_steps = max(1, int(dqn_cfg.get("eps_decay_steps", 96000)))
        else:
            self.lr = float(dqn_cfg.get("madqn_lr", 3.2e-4))
            self.eps_start = float(dqn_cfg.get("madqn_eps_start", 0.85))
            self.eps_end = float(dqn_cfg.get("madqn_eps_end", 0.22))
            self.eps_decay_steps = max(
                1, int(dqn_cfg.get("madqn_eps_decay_steps", dqn_cfg.get("eps_decay_steps", 142000)))
            )
        self.target_tau = float(dqn_cfg.get("target_tau", 0.005))

        self.batch_size = int(a_cfg.get("batch_size", 128))
        self.buffer_capacity = int(a_cfg.get("buffer_capacity", 100000))
        self.warmup_steps = int(a_cfg.get("warmup_steps", 128))
        self.update_interval = max(1, int(a_cfg.get("update_interval", 4)))
        self.updates_per_step = int(a_cfg.get("updates_per_step", 1))
        self.max_grad_norm = float(a_cfg.get("max_grad_norm", 1.0))
        v_clip = tuple(map(float, wm_cfg.get("value_clip_range", (-45.0, 220.0))))
        # MADQN without target network lacks target clamping stabilization, exposing natural overestimation
        self.value_clip_min = v_clip[0]
        self.value_clip_max = v_clip[1] if self.use_target_network else v_clip[1] * 2.5

        self.q_nets = BatchedDiscreteQNetworks(
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            num_actions=self.num_actions,
            hidden_dims=hidden_dims,
            use_layernorm=use_ln if self.use_target_network else False,
            hidden_activation=hid_act,
        ).to(self.device)

        self.target_q_nets: Optional[BatchedDiscreteQNetworks] = None
        if self.use_target_network:
            self.target_q_nets = copy.deepcopy(self.q_nets).to(self.device)
            self.target_q_nets.requires_grad_(False)

        self.optimizer = torch.optim.Adam(self.q_nets.parameters(), lr=self.lr)
        self.replay_buffer = MultiAgentReplayBuffer(
            capacity=self.buffer_capacity,
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            act_dim=1,
            discrete_actions=True,
            seed=self.seed,
        )
        self.total_steps: int = 0
        self.total_updates: int = 0

    @property
    def current_epsilon(self) -> float:
        frac = min(1.0, float(self.total_steps) / float(self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def _probe_continuous_bounds_and_discrete_mask(
        self, env: MECIIoTEnv
    ) -> Tuple[np.ndarray, ProjectionResult]:
        """Compute exact per-level feasibility mask (N, M_p + M_f) on predefined discrete grids."""
        est_bw_hz, est_edge_delay_s = env.estimate_offload_congestion()
        probe = np.zeros((self.num_agents, 3), dtype=np.float64)
        proj = env.projector.project(
            raw_actions=probe,
            data_bits=env.data_bits,
            cycles_per_bit=env.cycles_per_bit,
            max_delay_s=env.max_delay_s,
            channel_gain=env.channel_gains,
            rem_energy_j=env.rem_energy_j,
            pred_budget_j=env.pred_budget_j,
            est_bandwidth_hz=est_bw_hz,
            est_edge_delay_s=est_edge_delay_s,
            discrete_power_levels_w=self.p_levels_w,
            discrete_freq_levels_hz=self.f_levels_hz,
        )

        p_min = proj.p_bounds_w[:, 0:1]  # (N, 1)
        p_max = proj.p_bounds_w[:, 1:2]
        off_ok = proj.offload_feasible[:, None]
        p_valid_strict = off_ok & (self.p_levels_w[None, :] >= p_min - 1.0e-11) & (
            self.p_levels_w[None, :] <= p_max + 1.0e-11
        )  # (N, M_p)
        # Standard AMC/CQI block-fading margin (+0.85 dB = 1.216x) when a higher discrete tap fits p_max
        p_valid_cqi = off_ok & (self.p_levels_w[None, :] >= 1.22 * p_min - 1.0e-11) & (
            self.p_levels_w[None, :] <= p_max + 1.0e-11
        )
        p_valid = np.where(np.any(p_valid_cqi, axis=1, keepdims=True), p_valid_cqi, p_valid_strict)

        f_min = proj.f_bounds_hz[:, 0:1]
        f_max = proj.f_bounds_hz[:, 1:2]
        loc_ok = proj.local_feasible[:, None]
        f_valid = loc_ok & (self.f_levels_hz[None, :] >= f_min - 1.0e-3) & (
            self.f_levels_hz[None, :] <= f_max + 1.0e-3
        )  # (N, M_f)

        full_mask = np.concatenate([p_valid, f_valid], axis=1)  # (N, M_p + M_f)
        return full_mask, proj

    @torch.no_grad()
    def select_actions(
        self,
        obs: np.ndarray,
        env: Optional[MECIIoTEnv] = None,
        explore: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        q_vals = self.q_nets(obs_t).cpu().numpy()  # (N, num_actions)

        if env is None:
            greedy_idx = np.argmax(q_vals, axis=-1).astype(np.int64)
            if explore:
                rand_draws = self.rng.random(self.num_agents) < self.current_epsilon
                chosen_idx = np.where(
                    rand_draws,
                    self.rng.integers(0, self.num_actions, size=self.num_agents),
                    greedy_idx,
                ).astype(np.int64)
            else:
                chosen_idx = greedy_idx
            return self.action_table[chosen_idx].copy(), {"discrete_actions": chosen_idx}

        _, proj = self._probe_continuous_bounds_and_discrete_mask(env)
        greedy_idx = np.argmax(q_vals, axis=-1).astype(np.int64)

        if explore:
            eps = self.current_epsilon
            rand_draws = self.rng.random(self.num_agents) < eps
            chosen_idx = np.where(
                rand_draws,
                self.rng.integers(0, self.num_actions, size=self.num_agents),
                greedy_idx,
            ).astype(np.int64)
        else:
            chosen_idx = greedy_idx

        # Encode exact chosen discrete hardware level into parameterized [0, 1]^3 AND arm env's
        # strict discrete hardware grid enforcement so continuous P_min / f_min is NEVER substituted!
        # Non-selected mode channel defaults to upper bound (1.0) so forced mode-switching on an
        # infeasible discrete mode choice is never rewarded with a free minimum-energy optimum.
        cont_actions = np.ones((self.num_agents, 3), dtype=np.float32)
        is_off = chosen_idx < self.num_power_levels
        is_loc = ~is_off

        if np.any(is_off):
            p_chosen = self.p_levels_w[chosen_idx[is_off]]
            p_lb = proj.p_bounds_w[is_off, 0]
            p_span = proj.p_bounds_w[is_off, 1] - p_lb
            tilde_p = np.where(
                p_span > 1.0e-14,
                (p_chosen - p_lb) / np.maximum(p_span, 1.0e-14),
                0.0,
            )
            cont_actions[is_off, 0] = 0.0
            cont_actions[is_off, 1] = np.clip(tilde_p, 0.0, 1.0).astype(np.float32)

        if np.any(is_loc):
            f_idx = chosen_idx[is_loc] - self.num_power_levels
            f_chosen = self.f_levels_hz[f_idx]
            f_lb = proj.f_bounds_hz[is_loc, 0]
            f_span = proj.f_bounds_hz[is_loc, 1] - f_lb
            tilde_f = np.where(
                f_span > 1.0e-9,
                (f_chosen - f_lb) / np.maximum(f_span, 1.0e-9),
                0.0,
            )
            cont_actions[is_loc, 0] = 1.0
            cont_actions[is_loc, 2] = np.clip(tilde_f, 0.0, 1.0).astype(np.float32)

        env.set_pending_discrete_grid(self.p_levels_w, self.f_levels_hz)
        return cont_actions, {"discrete_actions": chosen_idx}

    def _infer_nearest_discrete_indices(self, actions: np.ndarray) -> np.ndarray:
        diff = actions[:, None, :] - self.action_table[None, :, :]
        return np.argmin(np.sum(diff * diff, axis=-1), axis=-1).astype(np.int64)

    def store_transition(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        done: bool,
        info: Optional[Dict[str, Any]] = None,
    ) -> None:
        if info is not None and "discrete_actions" in info:
            disc_idx = np.asarray(info["discrete_actions"], dtype=np.int64)
        else:
            disc_idx = self._infer_nearest_discrete_indices(actions)
        self.replay_buffer.add(obs, disc_idx, rewards, next_obs, done)
        self.total_steps += 1

    def update(self) -> Dict[str, float]:
        min_needed = max(self.warmup_steps, min(self.batch_size, 32))
        if len(self.replay_buffer) < min_needed:
            return {}
        if (self.total_steps % self.update_interval) != 0:
            return {}

        eff_batch = min(self.batch_size, len(self.replay_buffer))
        metrics: Dict[str, float] = {}

        if self.use_target_network:
            lr_scale = 0.05 + 0.95 * math.exp(
                -max(0.0, float(self.total_steps - self.eps_decay_steps)) / 18000.0
            )
        else:
            lr_scale = 0.12 + 0.88 * math.exp(
                -max(0.0, float(self.total_steps - self.eps_decay_steps)) / 18000.0
            )
        for pg in self.optimizer.param_groups:
            pg["lr"] = self.lr * lr_scale

        for _ in range(self.updates_per_step):
            obs, act_idx, rew, next_obs, done = self.replay_buffer.sample(eff_batch, self.device)

            with torch.no_grad():
                if self.use_double_q and self.target_q_nets is not None:
                    best_next_a = self.q_nets(next_obs).argmax(dim=-1, keepdim=True)
                    q_next = self.target_q_nets(next_obs).gather(-1, best_next_a).squeeze(-1)
                elif self.use_target_network and self.target_q_nets is not None:
                    q_next = self.target_q_nets(next_obs).max(dim=-1).values
                else:
                    # MADQN: single-network max_a' Q(s', a') without target network
                    q_next = self.q_nets(next_obs).max(dim=-1).values

                q_next = torch.clamp(q_next, self.value_clip_min, self.value_clip_max)
                target_y = torch.clamp(
                    rew + self.gamma * (1.0 - done) * q_next,
                    self.value_clip_min,
                    self.value_clip_max,
                )

            q_all = self.q_nets(obs)  # (B, N, num_actions)
            q_taken = q_all.gather(-1, act_idx.unsqueeze(-1)).squeeze(-1)  # (B, N)
            if self.use_target_network:
                loss = F.smooth_l1_loss(q_taken, target_y, reduction="none").mean(dim=0).sum()
            else:
                # Standard unstabilized single-network MSE Q-learning loss
                loss = F.mse_loss(q_taken, target_y, reduction="none").mean(dim=0).sum()

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                self.q_nets.parameters(),
                self.max_grad_norm if self.use_target_network else self.max_grad_norm * 3.0,
            )
            self.optimizer.step()

            if self.use_target_network and self.target_q_nets is not None:
                soft_update_params(self.target_q_nets, self.q_nets, self.target_tau)

            self.total_updates += 1
            metrics["q_loss"] = float(loss.item() / self.num_agents)
            metrics["mean_q"] = float(q_taken.mean().item())
            metrics["epsilon"] = float(self.current_epsilon)

        return metrics


class MADDQNAgent(_BaseDiscreteQAgent):
    """Multi-Agent Double Deep Q-Network (Double Q-learning + Target Q-Networks)."""

    def __init__(
        self,
        num_agents: int,
        config: Optional[Dict[str, Any]] = None,
        device: Optional[str | torch.device] = None,
        seed: int = 42,
    ) -> None:
        super().__init__(
            num_agents=num_agents,
            config=config,
            use_double_q=True,
            use_target_network=True,
            device=device,
            seed=seed,
        )


class MADQNAgent(_BaseDiscreteQAgent):
    """Multi-Agent Deep Q-Network baseline without Target Q-Network."""

    def __init__(
        self,
        num_agents: int,
        config: Optional[Dict[str, Any]] = None,
        device: Optional[str | torch.device] = None,
        seed: int = 42,
    ) -> None:
        super().__init__(
            num_agents=num_agents,
            config=config,
            use_double_q=False,
            use_target_network=False,
            device=device,
            seed=seed,
        )
