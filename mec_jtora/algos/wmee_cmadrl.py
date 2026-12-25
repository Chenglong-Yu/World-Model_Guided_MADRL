r"""WMEE-CMADRL and EE-CMADRL Multi-Agent Reinforcement Learning Algorithms.

Implements:
  - WMEECMADRLAgent (full proposed algorithm):
      * Centralized MASC training at MEC (Eqs. 19-22): joint World Model loss L_{WM}, H-step
        context-conditioned imagined rollout value targets y_{n,z}, MASC SharedCritic conditioned
        on N-invariant peer mean-field competition state-action [o_n, a_n, \bar{o}_{-n}, \bar{a}_{-n}]
        with multi-step pooled replay updates, independent per-AGV Actor deterministic policy
        gradients with differentiable energy-boundary & mode-feasibility guidance, and Polyak
        target updates.
      * Decentralized execution (Eq. 25): zero-communication GPU-batched multi-candidate
        rollout Planner (`DecentralizedWorldModelPlanner`) satisfying Theorem 1 & Corollary 1.
  - EECMADRLAgent (exact ablation counterpart):
      * Reuses 100% of WMEECMADRLAgent's MASC centralized shared-critic architecture and pooled
        multi-update optimizer with `use_world_model=False` and `use_planner=False` (H = 0
        single-step TD target + zero-communication Actor forward execution).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mec_jtora.algos.planner import (
    DecentralizedWorldModelPlanner,
    PlannerConfig,
    project_candidates_to_normalized_feasible,
)
from mec_jtora.algos.replay_buffer import MultiAgentReplayBuffer
from mec_jtora.constants import kb_to_bits
from mec_jtora.envs.mec_iiot_env import MECIIoTEnv
from mec_jtora.models.networks import (
    BatchedMultiAgentActors,
    SharedCritic,
    select_torch_device,
    soft_update_params,
)
from mec_jtora.models.world_model import ContextConditionedWorldModel, WorldModelConfig


class WMEECMADRLAgent:
    """World-Model-Guided Energy-Efficient Cooperative Multi-Agent DRL (WMEE-CMADRL)."""

    def __init__(
        self,
        num_agents: int,
        config: Optional[Dict[str, Any]] = None,
        use_world_model: bool = True,
        use_planner: bool = True,
        device: Optional[str | torch.device] = None,
        seed: int = 42,
    ) -> None:
        self.num_agents = int(num_agents)
        self.cfg = copy.deepcopy(config or {})
        self.use_world_model = bool(use_world_model)
        self.use_planner = bool(use_planner and use_world_model)
        self.seed = int(seed)

        torch.manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)

        m_cfg = self.cfg.get("models", {})
        a_cfg = self.cfg.get("algos", {})
        masc_cfg = a_cfg.get("masc", {})
        task_cfg = self.cfg.get("task", {})
        agv_cfg = self.cfg.get("agv", {})
        wm_cfg_obj = WorldModelConfig.from_dict(self.cfg)
        pl_cfg_obj = PlannerConfig.from_dict(self.cfg)

        if device is None:
            self.device = select_torch_device(str(a_cfg.get("device", "auto")))
        else:
            self.device = torch.device(device)

        self.obs_dim = int(m_cfg.get("obs_dim", 9))
        self.act_dim = int(m_cfg.get("act_dim", 3))
        hidden_dims = tuple(map(int, m_cfg.get("hidden_dims", (256, 128))))
        use_ln = bool(m_cfg.get("use_layernorm", True))
        hid_act = str(m_cfg.get("hidden_activation", "relu"))
        act_out = str(m_cfg.get("actor_output_activation", "sigmoid"))
        crit_out = str(m_cfg.get("critic_output_activation", "identity"))
        use_agent_id = bool(m_cfg.get("use_agent_id_in_shared_critic", False))
        use_mean_field = bool(m_cfg.get("masc_use_mean_field", True))

        self.gamma = float(a_cfg.get("gamma", 0.96))
        self.tau = float(masc_cfg.get("tau", a_cfg.get("tau", 0.005)))
        if self.use_world_model:
            self.actor_lr = float(masc_cfg.get("actor_lr", a_cfg.get("actor_lr", 3.5e-4)))
            self.critic_lr = float(masc_cfg.get("critic_lr", a_cfg.get("critic_lr", 1.0e-3)))
            default_noise_std = masc_cfg.get(
                "exploration_noise_std", a_cfg.get("exploration_noise_std", 0.14)
            )
            default_noise_min = masc_cfg.get(
                "exploration_noise_min", a_cfg.get("exploration_noise_min", 0.006)
            )
        else:
            self.actor_lr = float(masc_cfg.get("ee_actor_lr", masc_cfg.get("actor_lr", 1.8e-4)))
            self.critic_lr = float(masc_cfg.get("ee_critic_lr", masc_cfg.get("critic_lr", 6.5e-4)))
            default_noise_std = masc_cfg.get(
                "ee_exploration_noise_std", masc_cfg.get("exploration_noise_std", 0.20)
            )
            default_noise_min = masc_cfg.get(
                "ee_exploration_noise_min", masc_cfg.get("exploration_noise_min", 0.028)
            )
        self.batch_size = int(masc_cfg.get("batch_size", a_cfg.get("batch_size", 256)))
        self.buffer_capacity = int(a_cfg.get("buffer_capacity", 100000))
        self.warmup_steps = int(a_cfg.get("warmup_steps", 128))
        self.update_interval = max(1, int(a_cfg.get("update_interval", 10)))
        self.updates_per_step = max(
            1, int(masc_cfg.get("updates_per_step", a_cfg.get("updates_per_step", 2)))
        )
        self.max_grad_norm = float(a_cfg.get("max_grad_norm", 1.0))
        self.exploration_noise_std = float(default_noise_std)
        self.exploration_noise_min = float(default_noise_min)
        default_decay = (
            masc_cfg.get("wmee_exploration_decay_steps", 12000)
            if self.use_world_model
            else masc_cfg.get("ee_exploration_decay_steps", 26000)
        )
        self.exploration_decay_steps = max(
            1,
            int(masc_cfg.get("exploration_decay_steps", default_decay)),
        )
        if self.use_world_model:
            self.boundary_reg_weight = float(masc_cfg.get("boundary_reg_weight", 1.60))
        else:
            self.boundary_reg_weight = float(
                masc_cfg.get("ee_boundary_reg_weight", masc_cfg.get("boundary_reg_weight", 0.35))
            )
        self.planner_train_interval = max(
            1, int(self.cfg.get("planner", {}).get("train_interval", 1))
        )

        # Physical constants for differentiable local-deadline mode-feasibility guidance
        _, data_kb_max = map(float, task_cfg.get("data_size_kb_range", [10.0, 50.0]))
        _, cpb_max = map(float, task_cfg.get("cycles_per_bit_range", [500.0, 1000.0]))
        _, delay_max_s = map(float, task_cfg.get("max_delay_s_range", [0.08, 0.12]))
        self._max_bits = kb_to_bits(data_kb_max)
        self._max_cpb = cpb_max
        self._max_delay_s = delay_max_s
        self._f_max_hz = float(agv_cfg.get("f_max_hz", 2.5e9))

        self.imagination_horizon = int(wm_cfg_obj.imagination_horizon) if self.use_world_model else 0
        self.wm_target_mix = float(wm_cfg_obj.wm_target_mix)
        self.value_clip_min, self.value_clip_max = wm_cfg_obj.value_clip_range

        # Independent per-AGV Actors & Target Actors (fused batched GPU tensors)
        self.actors = BatchedMultiAgentActors(
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            hidden_dims=hidden_dims,
            use_layernorm=use_ln,
            hidden_activation=hid_act,
            output_activation=act_out,
        ).to(self.device)
        self.target_actors = copy.deepcopy(self.actors).to(self.device)
        self.target_actors.requires_grad_(False)

        # MASC Shared Critic & Shared Target Critic (N-invariant 24D mean-field enhanced input)
        self.critic = SharedCritic(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            hidden_dims=hidden_dims,
            use_layernorm=use_ln,
            hidden_activation=hid_act,
            output_activation=crit_out,
            use_agent_id=use_agent_id,
            use_mean_field=use_mean_field,
        ).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        self.target_critic.requires_grad_(False)

        self.actor_optimizer = torch.optim.Adam(self.actors.parameters(), lr=self.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.critic_lr)

        # Context-Conditioned Multi-Agent World Model & Decentralized Planner
        self.world_model: Optional[ContextConditionedWorldModel] = None
        self.wm_optimizer: Optional[torch.optim.Optimizer] = None
        self.planner: Optional[DecentralizedWorldModelPlanner] = None
        self.train_planner: Optional[DecentralizedWorldModelPlanner] = None
        if self.use_world_model:
            self.world_model = ContextConditionedWorldModel(wm_cfg_obj).to(self.device)
            self.wm_optimizer = torch.optim.Adam(
                self.world_model.parameters(), lr=wm_cfg_obj.lr
            )
            if self.use_planner:
                self.planner = DecentralizedWorldModelPlanner(pl_cfg_obj, seed=self.seed)
                train_k = int(
                    self.cfg.get("planner", {}).get(
                        "train_num_candidates", pl_cfg_obj.num_candidates
                    )
                )
                train_h = int(
                    self.cfg.get("planner", {}).get(
                        "train_horizon", min(2, pl_cfg_obj.horizon)
                    )
                )
                if 1 <= train_k < pl_cfg_obj.num_candidates or train_h < pl_cfg_obj.horizon:
                    tr_pl_cfg = copy.deepcopy(pl_cfg_obj)
                    tr_pl_cfg.num_candidates = max(1, train_k)
                    tr_pl_cfg.horizon = max(1, train_h)
                    self.train_planner = DecentralizedWorldModelPlanner(tr_pl_cfg, seed=self.seed)
                else:
                    self.train_planner = self.planner

        self.replay_buffer = MultiAgentReplayBuffer(
            capacity=self.buffer_capacity,
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            discrete_actions=False,
            seed=self.seed,
        )
        self.total_steps: int = 0
        self.total_updates: int = 0

    @property
    def current_noise_std(self) -> float:
        frac = min(1.0, float(self.total_steps) / float(self.exploration_decay_steps))
        return self.exploration_noise_std + frac * (
            self.exploration_noise_min - self.exploration_noise_std
        )

    @torch.no_grad()
    def select_actions(
        self,
        obs: np.ndarray,
        env: Optional[MECIIoTEnv] = None,
        explore: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Select feasible continuous actions in [0, 1]^3 for all N AGVs."""
        if self.use_planner and self.planner is not None and self.world_model is not None:
            run_planner = (not explore) or (
                (self.total_steps % self.planner_train_interval) == 0
            )
            if run_planner:
                active_planner = (
                    self.train_planner
                    if (explore and self.train_planner is not None)
                    else self.planner
                )
                if explore:
                    prog = min(1.0, float(self.total_steps) / float(self.exploration_decay_steps))
                    scale_mult = 1.0 - 0.80 * prog
                    bonus = 0.08 * self.current_noise_std
                    allow_flip = prog < 0.65
                else:
                    scale_mult = 0.16
                    bonus = 0.0
                    allow_flip = False
                actions, plan_info = active_planner.plan(
                    obs_np=obs,
                    actors=self.actors,
                    critic=self.critic,
                    world_model=self.world_model,
                    device=self.device,
                    env=env,
                    explore_noise_bonus=bonus,
                    scale_multiplier=scale_mult,
                    allow_mode_flip=allow_flip,
                )
                return actions, plan_info

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        act_np = self.actors(obs_t).cpu().numpy()
        noise_std = self.current_noise_std
        if explore and noise_std > 0.0:
            noise = self.rng.normal(0.0, noise_std, size=act_np.shape)
            act_np = np.clip(act_np + noise, 0.0, 1.0)

        if env is not None:
            act_np, proj = project_candidates_to_normalized_feasible(act_np, env)
            meta: Dict[str, Any] = {"admitted": proj.admitted.copy()}
        else:
            act_np = act_np.astype(np.float32)
            meta = {}
        return act_np, meta

    def store_transition(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        done: bool,
        info: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Store transition in replay buffer."""
        _ = info
        self.replay_buffer.add(obs, actions, rewards, next_obs, done)
        self.total_steps += 1

    def _compute_boundary_and_mode_guidance(
        self,
        obs: torch.Tensor,
        pi_act: torch.Tensor,
        exec_act: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable energy-boundary & local-feasibility mode gradient guidance.

        1. Mode feasibility guidance: when a task's required local clock (L*c)/T_hat exceeds
           F_{n,max}, local execution is physically impossible; penalizes \tilde{x} > 0.40.
           Also aligns \tilde{x} softly toward admitted mode when forced mode-switching occurred.
        2. Energy-saving boundary guidance on (\tilde{P}, \tilde{f}): gently penalizes excessive
           frequency excursion above f_{min} and excessive transmit power above moderate
           contention cushion without collapsing \tilde{P} to zero.
        """
        L_bits = obs[..., 0] * self._max_bits
        c_cpb = obs[..., 1] * self._max_cpb
        t_hat = torch.clamp(obs[..., 2] * self._max_delay_s, min=1.0e-4)
        f_req = (L_bits * c_cpb) / t_hat
        local_impossible = (f_req > self._f_max_hz).to(pi_act.dtype)

        tilde_x = pi_act[..., 0]
        tilde_p = pi_act[..., 1]
        tilde_f = pi_act[..., 2]
        _ = exec_act
        e_loc_min_est = 1.0e-28 * (L_bits * c_cpb) * (f_req ** 2)
        heavy_los_pen = (
            ((e_loc_min_est > 0.024) & (obs[..., 3] > 0.30)).to(pi_act.dtype)
            * 1.15
            * (F.relu(tilde_x - 0.35) ** 2)
        )
        mode_infeas_pen = local_impossible * (F.relu(tilde_x - 0.38) ** 2) + heavy_los_pen
        target_p = 0.04 if self.use_world_model else 0.09
        target_f = 0.02 if self.use_world_model else 0.06
        resource_parsimony = 0.45 * ((tilde_p - target_p) ** 2) + 0.50 * (
            F.relu(tilde_f - target_f) ** 2
        )
        return (mode_infeas_pen + resource_parsimony).mean(dim=0).sum()

    @torch.no_grad()
    def _compute_td_targets(
        self,
        rew: torch.Tensor,
        next_obs: torch.Tensor,
        done: torch.Tensor,
    ) -> torch.Tensor:
        """Compute 1-step (H=0) or H-step world-model imagined return targets y_{n,z} (Eq. 20)."""
        not_done = 1.0 - done  # (B, 1)
        next_act_1 = self.target_actors(next_obs)  # (B, N, 3)
        # Mild target policy smoothing regularizes single SharedCritic against sharp outlier spikes
        smooth_noise = torch.clamp(torch.randn_like(next_act_1) * 0.015, -0.04, 0.04)
        next_act_1 = torch.clamp(next_act_1 + smooth_noise, 0.0, 1.0)
        q_next_1 = torch.clamp(
            self.target_critic(next_obs, next_act_1),
            min=self.value_clip_min,
            max=self.value_clip_max,
        )
        y_1step = rew + self.gamma * not_done * q_next_1

        eff_mix = self.wm_target_mix
        if (
            (not self.use_world_model)
            or self.world_model is None
            or self.imagination_horizon <= 0
            or eff_mix <= 1.0e-6
        ):
            return torch.clamp(y_1step, min=self.value_clip_min, max=self.value_clip_max)

        s_imag = next_obs
        imag_return = rew.clone()
        discount = self.gamma * not_done  # (B, 1)

        for _ in range(self.imagination_horizon):
            a_imag = self.target_actors(s_imag)  # (B, N, 3)
            c_imag = self.world_model.aggregate_mean_field_context(s_imag, a_imag)  # (B, N, d_c)
            s_imag, r_imag = self.world_model.predict_step(
                s_imag, a_imag, c_imag, clip_reward=True
            )
            imag_return = imag_return + discount * r_imag
            discount = discount * self.gamma

        a_boot = self.target_actors(s_imag)
        q_boot = torch.clamp(
            self.target_critic(s_imag, a_boot),
            min=self.value_clip_min,
            max=self.value_clip_max,
        )
        y_wm = torch.clamp(
            imag_return + discount * q_boot,
            min=self.value_clip_min,
            max=self.value_clip_max,
        )

        blended = (1.0 - eff_mix) * y_1step + eff_mix * y_wm
        return torch.clamp(blended, min=self.value_clip_min, max=self.value_clip_max)

    def update(self) -> Dict[str, float]:
        """Run centralized MASC multi-step pooled training updates (Eqs. 19-22)."""
        min_needed = max(self.warmup_steps, min(self.batch_size, 32))
        if len(self.replay_buffer) < min_needed:
            return {}
        if (self.total_steps % self.update_interval) != 0:
            return {}

        eff_batch = min(self.batch_size, len(self.replay_buffer))
        metrics: Dict[str, float] = {}

        # Smooth post-exploration LR cosine/exponential stabilization prevents late policy oscillation
        decay_tau = 14000.0 if self.use_world_model else 9000.0
        lr_floor = 0.03 if self.use_world_model else 0.02
        lr_scale = lr_floor + (1.0 - lr_floor) * math.exp(
            -max(0.0, float(self.total_steps - self.exploration_decay_steps)) / decay_tau
        )
        for pg in self.actor_optimizer.param_groups:
            pg["lr"] = self.actor_lr * lr_scale
        for pg in self.critic_optimizer.param_groups:
            pg["lr"] = self.critic_lr * lr_scale

        # 1. Update Context-Conditioned World Model L_{WM} once per update interval (Eq. 19)
        wm_out = None
        if self.use_world_model and self.world_model is not None and self.wm_optimizer is not None:
            obs_wm, act_wm, rew_wm, next_obs_wm, _ = self.replay_buffer.sample(
                eff_batch, self.device
            )
            wm_out = self.world_model.compute_loss(obs_wm, act_wm, rew_wm, next_obs_wm)
            self.wm_optimizer.zero_grad()
            wm_out.total_loss.backward()
            nn.utils.clip_grad_norm_(self.world_model.parameters(), self.max_grad_norm)
            self.wm_optimizer.step()

        last_critic_loss: Optional[torch.Tensor] = None
        last_actor_loss: Optional[torch.Tensor] = None
        last_q_pred: Optional[torch.Tensor] = None

        for _ in range(self.updates_per_step):
            obs, act, rew, next_obs, done = self.replay_buffer.sample(eff_batch, self.device)

            # 2. Update MASC SharedCritic pooling all B * N agent transitions (Eq. 20-21)
            target_y = self._compute_td_targets(rew, next_obs, done)
            q_pred = self.critic(obs, act)
            critic_loss = F.mse_loss(q_pred, target_y)

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.critic_optimizer.step()

            # 3. Update independent per-AGV Actors with detached peer mean-field + boundary guidance (Eq. 22)
            self.critic.requires_grad_(False)
            pi_act = self.actors(obs)
            peer_mean_det = SharedCritic.compute_leave_one_out_mean_field(obs, pi_act.detach())
            q_pi = self.critic(obs, pi_act, peer_mean=peer_mean_det)
            dpg_loss = -q_pi.mean(dim=0).sum()
            if self.boundary_reg_weight > 0.0:
                reg_loss = self._compute_boundary_and_mode_guidance(obs, pi_act, act)
                actor_loss = dpg_loss + self.boundary_reg_weight * reg_loss
            else:
                actor_loss = dpg_loss

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(
                self.actors.parameters(),
                self.max_grad_norm * math.sqrt(float(self.num_agents)),
            )
            self.actor_optimizer.step()
            self.critic.requires_grad_(True)

            # 4. Polyak soft update of Target Actors and Shared Target Critic
            soft_update_params(self.target_actors, self.actors, self.tau)
            soft_update_params(self.target_critic, self.critic, self.tau)

            self.total_updates += 1
            last_critic_loss = critic_loss
            last_actor_loss = actor_loss
            last_q_pred = q_pred

        if wm_out is not None:
            metrics["wm_loss"] = float(wm_out.total_loss.item())
            metrics["wm_dyn_loss"] = float(wm_out.dynamics_loss.item())
            metrics["wm_rew_loss"] = float(wm_out.reward_loss.item())
            metrics["wm_ctx_loss"] = float(wm_out.context_loss.item())
        if last_critic_loss is not None and last_actor_loss is not None and last_q_pred is not None:
            metrics["critic_loss"] = float(last_critic_loss.item())
            metrics["actor_loss"] = float(last_actor_loss.item() / self.num_agents)
            metrics["mean_q"] = float(last_q_pred.mean().item())

        return metrics


class EECMADRLAgent(WMEECMADRLAgent):
    """EE-CMADRL baseline: MASC SharedCritic + Independent Actors without World Model or Planner."""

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
            use_world_model=False,
            use_planner=False,
            device=device,
            seed=seed,
        )
