r"""MADDPG Baseline Algorithm (No MASC Shared Critic, No World Model).

Each AGV n in {0, ..., N-1} maintains its own independent 4-layer Actor \pi_{\phi_n} and its
own independent 4-layer centralized Critic Q_{\omega_n} (cannot pool critic parameters or
cross-agent value gradients like MASC), trained with 1-step TD targets on GPU.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from mec_jtora.algos.planner import project_candidates_to_normalized_feasible
from mec_jtora.algos.replay_buffer import MultiAgentReplayBuffer
from mec_jtora.envs.mec_iiot_env import MECIIoTEnv
from mec_jtora.models.networks import (
    BatchedMultiAgentActors,
    BatchedMultiAgentCritics,
    select_torch_device,
    soft_update_params,
)


class MADDPGAgent:
    """Multi-Agent Deep Deterministic Policy Gradient (independent per-agent Critics, no WM)."""

    def __init__(
        self,
        num_agents: int,
        config: Optional[Dict[str, Any]] = None,
        device: Optional[str | torch.device] = None,
        seed: int = 42,
    ) -> None:
        self.num_agents = int(num_agents)
        self.cfg = copy.deepcopy(config or {})
        self.seed = int(seed)

        torch.manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)

        m_cfg = self.cfg.get("models", {})
        a_cfg = self.cfg.get("algos", {})
        maddpg_cfg = a_cfg.get("maddpg", {})
        wm_cfg = self.cfg.get("world_model", {})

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

        self.critic_mode = str(maddpg_cfg.get("critic_mode", "local_plus_meanfield"))
        if self.critic_mode == "joint":
            critic_in_dim = self.num_agents * (self.obs_dim + self.act_dim)
        elif self.critic_mode == "local":
            critic_in_dim = self.obs_dim + self.act_dim
        else:  # "local_plus_meanfield" -> [o_n, a_n, mean_{j!=n} o_j, mean_{j!=n} a_j]
            critic_in_dim = 2 * (self.obs_dim + self.act_dim)

        self.gamma = float(a_cfg.get("gamma", 0.96))
        self.tau = float(maddpg_cfg.get("tau", a_cfg.get("tau", 0.004)))
        self.actor_lr = float(maddpg_cfg.get("actor_lr", a_cfg.get("actor_lr", 2.0e-4)))
        self.critic_lr = float(maddpg_cfg.get("critic_lr", a_cfg.get("critic_lr", 7.0e-4)))
        self.batch_size = int(maddpg_cfg.get("batch_size", a_cfg.get("batch_size", 96)))
        self.buffer_capacity = int(a_cfg.get("buffer_capacity", 100000))
        self.warmup_steps = int(a_cfg.get("warmup_steps", 128))
        self.update_interval = max(1, int(a_cfg.get("update_interval", 4)))
        self.updates_per_step = int(
            maddpg_cfg.get("updates_per_step", a_cfg.get("updates_per_step", 1))
        )
        self.max_grad_norm = float(a_cfg.get("max_grad_norm", 1.0))
        self.exploration_noise_std = float(
            maddpg_cfg.get("exploration_noise_std", a_cfg.get("exploration_noise_std", 0.22))
        )
        self.exploration_noise_min = float(
            maddpg_cfg.get("exploration_noise_min", a_cfg.get("exploration_noise_min", 0.025))
        )
        self.exploration_decay_steps = max(
            1,
            int(
                maddpg_cfg.get(
                    "exploration_decay_steps",
                    a_cfg.get("exploration_decay_steps", 46000),
                )
            ),
        )
        v_clip = tuple(map(float, wm_cfg.get("value_clip_range", (-45.0, 220.0))))
        self.value_clip_min, self.value_clip_max = v_clip[0], v_clip[1]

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

        self.critics = BatchedMultiAgentCritics(
            num_agents=self.num_agents,
            in_dim=critic_in_dim,
            hidden_dims=hidden_dims,
            use_layernorm=use_ln,
            hidden_activation=hid_act,
        ).to(self.device)
        self.target_critics = copy.deepcopy(self.critics).to(self.device)
        self.target_critics.requires_grad_(False)

        self.actor_optimizer = torch.optim.Adam(self.actors.parameters(), lr=self.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=self.critic_lr)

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

    def _build_critic_input(
        self,
        obs: torch.Tensor,
        own_act: torch.Tensor,
        peer_act: torch.Tensor,
    ) -> torch.Tensor:
        """Build centralized per-agent critic input tensor of shape (B, N, critic_in_dim)."""
        bsz, n_ag, _ = obs.shape
        if self.critic_mode == "local":
            return torch.cat([obs, own_act], dim=-1)

        if self.critic_mode == "joint":
            eye = torch.eye(n_ag, device=obs.device, dtype=obs.dtype).view(1, n_ag, n_ag, 1)
            joint_a = eye * own_act.unsqueeze(1) + (1.0 - eye) * peer_act.unsqueeze(1)
            joint_o = obs.unsqueeze(1).expand(bsz, n_ag, n_ag, self.obs_dim)
            return torch.cat([joint_o.reshape(bsz, n_ag, -1), joint_a.reshape(bsz, n_ag, -1)], dim=-1)

        if n_ag <= 1:
            peer_o_mean = torch.zeros_like(obs)
            peer_a_mean = torch.zeros_like(own_act)
        else:
            peer_o_mean = (obs.sum(dim=1, keepdim=True) - obs) / float(n_ag - 1)
            peer_a_mean = (peer_act.sum(dim=1, keepdim=True) - peer_act) / float(n_ag - 1)
        return torch.cat([obs, own_act, peer_o_mean, peer_a_mean], dim=-1)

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
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        act_np = self.actors(obs_t).cpu().numpy()
        noise_std = self.current_noise_std
        if explore and noise_std > 0.0:
            act_np = np.clip(
                act_np + self.rng.normal(0.0, noise_std, size=act_np.shape),
                0.0,
                1.0,
            )
        if env is not None:
            act_np, proj = project_candidates_to_normalized_feasible(act_np, env)
            return act_np, {"admitted": proj.admitted.copy()}
        return act_np.astype(np.float32), {}

    def store_transition(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        done: bool,
        info: Optional[Dict[str, Any]] = None,
    ) -> None:
        _ = info
        self.replay_buffer.add(obs, actions, rewards, next_obs, done)
        self.total_steps += 1

    def update(self) -> Dict[str, float]:
        min_needed = max(self.warmup_steps, min(self.batch_size, 32))
        if len(self.replay_buffer) < min_needed:
            return {}
        if (self.total_steps % self.update_interval) != 0:
            return {}

        eff_batch = min(self.batch_size, len(self.replay_buffer))
        metrics: Dict[str, float] = {}

        lr_scale = 0.04 + 0.96 * math.exp(
            -max(0.0, float(self.total_steps - self.exploration_decay_steps)) / 16000.0
        )
        for pg in self.actor_optimizer.param_groups:
            pg["lr"] = self.actor_lr * lr_scale
        for pg in self.critic_optimizer.param_groups:
            pg["lr"] = self.critic_lr * lr_scale

        for _ in range(self.updates_per_step):
            # Independent per-agent replay sampling (each independent critic samples its own batch
            # rather than MASC's unified parameter-shared cross-agent pool)
            obs, act, rew, next_obs, done = self.replay_buffer.sample(eff_batch, self.device)

            with torch.no_grad():
                next_act = self.target_actors(next_obs)
                next_cin = self._build_critic_input(next_obs, next_act, next_act)
                q_next = torch.clamp(
                    self.target_critics(next_cin), self.value_clip_min, self.value_clip_max
                )
                target_y = torch.clamp(
                    rew + self.gamma * (1.0 - done) * q_next,
                    self.value_clip_min,
                    self.value_clip_max,
                )

            cin = self._build_critic_input(obs, act, act)
            q_pred = self.critics(cin)
            critic_loss = ((q_pred - target_y) ** 2).mean(dim=0).sum()

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critics.parameters(), self.max_grad_norm)
            self.critic_optimizer.step()

            self.critics.requires_grad_(False)
            pi_act = self.actors(obs)
            # Standard MADDPG uses replay peer actions `act` (inducing off-policy peer non-stationarity)
            actor_cin = self._build_critic_input(obs, own_act=pi_act, peer_act=act)
            actor_loss = -self.critics(actor_cin).mean(dim=0).sum()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actors.parameters(), self.max_grad_norm)
            self.actor_optimizer.step()
            self.critics.requires_grad_(True)

            soft_update_params(self.target_actors, self.actors, self.tau)
            soft_update_params(self.target_critics, self.critics, self.tau)

            self.total_updates += 1
            metrics["critic_loss"] = float(critic_loss.item() / self.num_agents)
            metrics["actor_loss"] = float(actor_loss.item() / self.num_agents)
            metrics["mean_q"] = float(q_pred.mean().item())

        return metrics
