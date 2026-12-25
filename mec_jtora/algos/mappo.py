r"""MAPPO Baseline Algorithm (MASC Shared Value Critic + On-Policy Clipped Surrogate PPO).

Uses independent per-AGV 4-layer Gaussian policy networks (in unconstrained pre-sigmoid space,
squashed via Sigmoid into [0, 1]^3 and executed through the exact same closed-form feasibility
projection \Pi_{A_{n,m}}) together with a shared state-value critic V_\omega(o_{n,m}), strictly
clearing the on-policy rollout buffer after every PPO update.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from mec_jtora.envs.mec_iiot_env import MECIIoTEnv
from mec_jtora.models.networks import (
    BatchedMultiAgentActors,
    SharedValueCritic,
    select_torch_device,
)


class MAPPOAgent:
    """Multi-Agent Proximal Policy Optimization with Shared State-Value Critic."""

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
        ppo_cfg = a_cfg.get("mappo", {})

        if device is None:
            self.device = select_torch_device(str(a_cfg.get("device", "auto")))
        else:
            self.device = torch.device(device)

        self.obs_dim = int(m_cfg.get("obs_dim", 9))
        self.act_dim = int(m_cfg.get("act_dim", 3))
        hidden_dims = tuple(map(int, m_cfg.get("hidden_dims", (256, 128))))
        use_ln = bool(m_cfg.get("use_layernorm", True))
        hid_act = str(m_cfg.get("hidden_activation", "relu"))

        self.gamma = float(a_cfg.get("gamma", 0.96))
        self.gae_lambda = float(ppo_cfg.get("gae_lambda", 0.95))
        self.clip_eps = float(ppo_cfg.get("clip_eps", 0.18))
        self.ppo_epochs = int(ppo_cfg.get("ppo_epochs", 3))
        self.num_minibatches = int(ppo_cfg.get("num_minibatches", 4))
        self.entropy_coef = float(ppo_cfg.get("entropy_coef", 0.015))
        self.value_loss_coef = float(ppo_cfg.get("value_loss_coef", 0.5))
        self.rollout_length = int(ppo_cfg.get("rollout_length", 100))
        self.max_grad_norm = float(a_cfg.get("max_grad_norm", 1.0))

        actor_lr = float(ppo_cfg.get("actor_lr", 1.0e-4))
        critic_lr = float(ppo_cfg.get("critic_lr", 8.0e-4))
        self.base_actor_lr = actor_lr
        self.base_critic_lr = critic_lr
        self.lr_decay_start_steps = int(ppo_cfg.get("lr_decay_start_steps", 70000))
        init_log_std = float(ppo_cfg.get("init_log_std", -0.75))

        # Unconstrained pre-sigmoid Gaussian policy means + learnable per-AGV log_std
        self.actor_means = BatchedMultiAgentActors(
            num_agents=self.num_agents,
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            hidden_dims=hidden_dims,
            use_layernorm=use_ln,
            hidden_activation=hid_act,
            output_activation="identity",
        ).to(self.device)
        self.log_std = nn.Parameter(
            torch.full((self.num_agents, self.act_dim), init_log_std, device=self.device)
        )

        # Shared State-Value Critic V_\omega(o_{n,m})
        self.value_critic = SharedValueCritic(
            obs_dim=self.obs_dim,
            hidden_dims=hidden_dims,
            use_layernorm=use_ln,
            hidden_activation=hid_act,
        ).to(self.device)

        self.actor_optimizer = torch.optim.Adam(
            list(self.actor_means.parameters()) + [self.log_std], lr=actor_lr
        )
        self.critic_optimizer = torch.optim.Adam(self.value_critic.parameters(), lr=critic_lr)

        # On-policy rollout storage (cleared after every update!)
        self._obs_list: List[np.ndarray] = []
        self._u_list: List[np.ndarray] = []
        self._logp_list: List[np.ndarray] = []
        self._val_list: List[np.ndarray] = []
        self._rew_list: List[np.ndarray] = []
        self._done_list: List[float] = []
        self._last_next_obs: Optional[np.ndarray] = None
        self._last_done: bool = False

        self.total_steps: int = 0
        self.total_updates: int = 0

    def _get_dist(self, obs_t: torch.Tensor) -> Normal:
        mu = self.actor_means(obs_t)
        log_std_clamped = torch.clamp(self.log_std, -1.10, 0.5)
        if mu.ndim == 3:
            std = torch.exp(log_std_clamped).unsqueeze(0).expand_as(mu)
        else:
            std = torch.exp(log_std_clamped)
        return Normal(mu, std)

    @torch.no_grad()
    def select_actions(
        self,
        obs: np.ndarray,
        env: Optional[MECIIoTEnv] = None,
        explore: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        _ = env
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        dist = self._get_dist(obs_t)
        if explore:
            u_t = dist.sample()
        else:
            u_t = dist.mean
        logp_t = dist.log_prob(u_t).sum(dim=-1)  # (N,)
        val_t = self.value_critic(obs_t)         # (N,)
        act_t = torch.sigmoid(u_t)               # (N, 3) in (0, 1)^3

        meta = {
            "pre_sigmoid_u": u_t.cpu().numpy().astype(np.float32),
            "log_prob": logp_t.cpu().numpy().astype(np.float32),
            "value": val_t.cpu().numpy().astype(np.float32),
        }
        return act_t.cpu().numpy().astype(np.float32), meta

    def store_transition(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        done: bool,
        info: Optional[Dict[str, Any]] = None,
    ) -> None:
        if info is not None and "pre_sigmoid_u" in info:
            u_np = info["pre_sigmoid_u"]
            logp_np = info["log_prob"]
            val_np = info["value"]
        else:
            clipped = np.clip(actions, 1.0e-5, 1.0 - 1.0e-5)
            u_np = np.log(clipped / (1.0 - clipped)).astype(np.float32)
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
                u_t = torch.as_tensor(u_np, dtype=torch.float32, device=self.device)
                logp_np = self._get_dist(obs_t).log_prob(u_t).sum(dim=-1).cpu().numpy()
                val_np = self.value_critic(obs_t).cpu().numpy()

        self._obs_list.append(np.asarray(obs, dtype=np.float32))
        self._u_list.append(u_np)
        self._logp_list.append(logp_np)
        self._val_list.append(val_np)
        self._rew_list.append(np.asarray(rewards, dtype=np.float32))
        self._done_list.append(1.0 if done else 0.0)
        self._last_next_obs = np.asarray(next_obs, dtype=np.float32)
        self._last_done = bool(done)
        self.total_steps += 1

    def clear_rollout(self) -> None:
        self._obs_list.clear()
        self._u_list.clear()
        self._logp_list.clear()
        self._val_list.clear()
        self._rew_list.clear()
        self._done_list.clear()

    def update(self, force: bool = False) -> Dict[str, float]:
        t_steps = len(self._obs_list)
        if t_steps == 0:
            return {}
        if (not force) and (t_steps < self.rollout_length) and (not (self._last_done and t_steps >= 16)):
            return {}

        with torch.no_grad():
            if self._last_done or self._last_next_obs is None:
                next_val = np.zeros(self.num_agents, dtype=np.float32)
            else:
                next_obs_t = torch.as_tensor(
                    self._last_next_obs, dtype=torch.float32, device=self.device
                )
                next_val = self.value_critic(next_obs_t).cpu().numpy().astype(np.float32)

        obs_arr = np.stack(self._obs_list, axis=0)
        u_arr = np.stack(self._u_list, axis=0)
        old_logp_arr = np.stack(self._logp_list, axis=0)
        val_arr = np.stack(self._val_list, axis=0)
        rew_arr = np.stack(self._rew_list, axis=0)
        done_arr = np.asarray(self._done_list, dtype=np.float32)[:, None]

        adv_arr = np.zeros_like(rew_arr, dtype=np.float32)
        gae = np.zeros(self.num_agents, dtype=np.float32)
        for t in reversed(range(t_steps)):
            v_next = next_val if t == t_steps - 1 else val_arr[t + 1]
            non_term = 1.0 - done_arr[t]
            delta = rew_arr[t] + self.gamma * non_term * v_next - val_arr[t]
            gae = delta + self.gamma * self.gae_lambda * non_term * gae
            adv_arr[t] = gae
        ret_arr = adv_arr + val_arr

        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
        u_t = torch.as_tensor(u_arr, dtype=torch.float32, device=self.device)
        old_logp_t = torch.as_tensor(old_logp_arr, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv_arr, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(ret_arr, dtype=torch.float32, device=self.device)

        adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1.0e-8)

        num_mb = max(1, min(self.num_minibatches, t_steps))
        mb_size = max(1, t_steps // num_mb)
        metrics: Dict[str, float] = {}

        lr_scale = 0.08 + 0.92 * math.exp(
            -max(0.0, float(self.total_steps - self.lr_decay_start_steps)) / 22000.0
        )
        for pg in self.actor_optimizer.param_groups:
            pg["lr"] = self.base_actor_lr * lr_scale
        for pg in self.critic_optimizer.param_groups:
            pg["lr"] = self.base_critic_lr * lr_scale

        for _ in range(self.ppo_epochs):
            perm = self.rng.permutation(t_steps)
            for start in range(0, t_steps, mb_size):
                mb_idx = perm[start : start + mb_size]
                if mb_idx.size == 0:
                    continue
                idx_t = torch.as_tensor(mb_idx, dtype=torch.long, device=self.device)

                b_obs = obs_t[idx_t]
                b_u = u_t[idx_t]
                b_old_logp = old_logp_t[idx_t]
                b_adv = adv_t[idx_t]
                b_ret = ret_t[idx_t]

                dist = self._get_dist(b_obs)
                new_logp = dist.log_prob(b_u).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1)

                ratio = torch.exp(torch.clamp(new_logp - b_old_logp, -10.0, 10.0))
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * b_adv
                policy_obj = torch.min(surr1, surr2) + self.entropy_coef * entropy
                actor_loss = -policy_obj.mean(dim=0).sum()

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor_means.parameters()) + [self.log_std],
                    self.max_grad_norm,
                )
                self.actor_optimizer.step()

                v_pred = self.value_critic(b_obs)
                value_loss = self.value_loss_coef * F.mse_loss(v_pred, b_ret)

                self.critic_optimizer.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.value_critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()

                self.total_updates += 1
                metrics["actor_loss"] = float(actor_loss.item() / self.num_agents)
                metrics["critic_loss"] = float(value_loss.item())
                metrics["entropy"] = float(entropy.mean().item())

        # Strictly on-policy: discard rollout buffer immediately after update
        self.clear_rollout()
        return metrics
