r"""Context-Conditioned Multi-Agent World Model (Addressing Reviewer R4.3).

Eliminates any centralized-vs-decentralized information contradiction between training and
execution through lightweight 4-layer submodules:
  1. Multi-Agent Competition Aggregator \psi_{ctx}(o_{j,z}, \tilde{a}_{j,z}):
     During centralized training at the MEC server, computes the permutation-invariant
     mean-field competition context of the remaining N - 1 AGVs:
         c_{-n,z} = \frac{1}{\max(1, N - 1)} \sum_{j \neq n} \psi_{ctx}(o_{j,z}, \tilde{a}_{j,z}).
  2. Local Competition Context Estimator q_C(o_{n,z}; \theta_C) & Peer Mean-Field Estimator
     q_M(o_{n,z}; \theta_M):
     Predicts (\hat{c}_{n,z}, [\hat{\bar{o}}_{-n,z}, \hat{\bar{a}}_{-n,z}]) purely from AGV n's
     own 9D local observation o_{n,z} (zero inter-AGV communication), jointly trained against
     stop_grad targets during centralized training.
  3. Context-Conditioned Dynamics & Reward Predictors:
         q_D(o_{n,z}, \tilde{a}_{n,z}, c) -> \hat{o}_{n,z+1} in [0, 1]^9
         q_R(o_{n,z}, \tilde{a}_{n,z}, c) -> \hat{r}_{n,z} in R
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mec_jtora.models.networks import MLP4Layer, SharedCritic


@dataclass
class WorldModelConfig:
    """Hyperparameters for ContextConditionedWorldModel."""

    obs_dim: int = 9
    act_dim: int = 3
    context_dim: int = 16
    hidden_dims: Tuple[int, int] = (256, 128)
    use_layernorm: bool = True
    hidden_activation: str = "relu"
    dynamics_output_activation: str = "sigmoid"
    lr: float = 5.0e-4
    loss_weight_dynamics: float = 5.0
    loss_weight_reward: float = 1.0
    loss_weight_context: float = 2.0
    imagination_horizon: int = 3
    reward_clip_range: Tuple[float, float] = (-3.5, 12.0)
    value_clip_range: Tuple[float, float] = (-45.0, 220.0)
    wm_target_mix: float = 0.20

    @classmethod
    def from_dict(cls, cfg_dict: Dict[str, Any]) -> "WorldModelConfig":
        """Construct WorldModelConfig from full YAML config dictionary."""
        m_cfg = cfg_dict.get("models", {})
        wm_cfg = cfg_dict.get("world_model", cfg_dict)
        h_dims = tuple(map(int, wm_cfg.get("hidden_dims", m_cfg.get("hidden_dims", (256, 128)))))
        r_clip = tuple(map(float, wm_cfg.get("reward_clip_range", (-3.5, 12.0))))
        v_clip = tuple(map(float, wm_cfg.get("value_clip_range", (-45.0, 220.0))))
        return cls(
            obs_dim=int(m_cfg.get("obs_dim", wm_cfg.get("obs_dim", 9))),
            act_dim=int(m_cfg.get("act_dim", wm_cfg.get("act_dim", 3))),
            context_dim=int(wm_cfg.get("context_dim", 16)),
            hidden_dims=(h_dims[0], h_dims[1]),
            use_layernorm=bool(wm_cfg.get("use_layernorm", True)),
            hidden_activation=str(wm_cfg.get("hidden_activation", "relu")),
            dynamics_output_activation=str(wm_cfg.get("dynamics_output_activation", "sigmoid")),
            lr=float(wm_cfg.get("lr", 5.0e-4)),
            loss_weight_dynamics=float(wm_cfg.get("loss_weight_dynamics", 5.0)),
            loss_weight_reward=float(wm_cfg.get("loss_weight_reward", 1.0)),
            loss_weight_context=float(wm_cfg.get("loss_weight_context", 2.0)),
            imagination_horizon=int(wm_cfg.get("imagination_horizon", 3)),
            reward_clip_range=(r_clip[0], r_clip[1]),
            value_clip_range=(v_clip[0], v_clip[1]),
            wm_target_mix=float(wm_cfg.get("wm_target_mix", 0.20)),
        )


@dataclass
class WorldModelLossOutput:
    """Decomposed world model training loss components (Eq. 19)."""

    total_loss: torch.Tensor
    dynamics_loss: torch.Tensor
    reward_loss: torch.Tensor
    context_loss: torch.Tensor


class ContextConditionedWorldModel(nn.Module):
    r"""Context-conditioned multi-agent world model (\psi_{ctx}, q_C, q_M, q_D, q_R)."""

    def __init__(self, config: WorldModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or WorldModelConfig()
        obs_dim = self.cfg.obs_dim
        act_dim = self.cfg.act_dim
        ctx_dim = self.cfg.context_dim
        h_dims: Sequence[int] = self.cfg.hidden_dims

        # 1. Permutation-invariant multi-agent competition encoder \psi_{ctx}(o_j, \tilde{a}_j)
        self.psi_ctx = MLP4Layer(
            in_dim=obs_dim + act_dim,
            out_dim=ctx_dim,
            hidden_dims=h_dims,
            use_layernorm=self.cfg.use_layernorm,
            hidden_activation=self.cfg.hidden_activation,
            output_activation="tanh",
        )

        # 2. Zero-communication local competition context estimator q_C(o_n; \theta_C)
        self.q_context = MLP4Layer(
            in_dim=obs_dim,
            out_dim=ctx_dim,
            hidden_dims=h_dims,
            use_layernorm=self.cfg.use_layernorm,
            hidden_activation=self.cfg.hidden_activation,
            output_activation="tanh",
        )

        # 2b. Zero-communication local peer mean-field estimator q_M(o_n) -> [\hat{\bar{o}}_{-n}, \hat{\bar{a}}_{-n}]
        self.q_peer_mean = MLP4Layer(
            in_dim=obs_dim,
            out_dim=obs_dim + act_dim,
            hidden_dims=h_dims,
            use_layernorm=self.cfg.use_layernorm,
            hidden_activation=self.cfg.hidden_activation,
            output_activation="sigmoid",
        )

        # 3. Context-conditioned next-observation dynamics module q_D(o_n, \tilde{a}_n, c)
        self.q_dynamics = MLP4Layer(
            in_dim=obs_dim + act_dim + ctx_dim,
            out_dim=obs_dim,
            hidden_dims=h_dims,
            use_layernorm=self.cfg.use_layernorm,
            hidden_activation=self.cfg.hidden_activation,
            output_activation=self.cfg.dynamics_output_activation,
        )

        # 4. Context-conditioned immediate reward predictor q_R(o_n, \tilde{a}_n, c)
        self.q_reward = MLP4Layer(
            in_dim=obs_dim + act_dim + ctx_dim,
            out_dim=1,
            hidden_dims=h_dims,
            use_layernorm=self.cfg.use_layernorm,
            hidden_activation=self.cfg.hidden_activation,
            output_activation="identity",
        )

    def aggregate_mean_field_context(
        self, obs: torch.Tensor, act: torch.Tensor
    ) -> torch.Tensor:
        r"""Compute c_{-n,z} = \frac{1}{\max(1, N-1)} \sum_{j \neq n} \psi_{ctx}(o_{j,z}, \tilde{a}_{j,z})."""
        unbatched = obs.ndim == 2
        if unbatched:
            obs = obs.unsqueeze(0)
            act = act.unsqueeze(0)

        n_agents = obs.shape[1]
        if n_agents <= 1:
            zeros = torch.zeros(
                obs.shape[0], n_agents, self.cfg.context_dim, device=obs.device, dtype=obs.dtype
            )
            return zeros.squeeze(0) if unbatched else zeros

        emb = self.psi_ctx(torch.cat([obs, act], dim=-1))  # (B, N, d_c)
        sum_all = emb.sum(dim=1, keepdim=True)             # (B, 1, d_c)
        c_minus_n = (sum_all - emb) / float(n_agents - 1)  # (B, N, d_c)
        return c_minus_n.squeeze(0) if unbatched else c_minus_n

    def estimate_local_context(self, local_obs: torch.Tensor) -> torch.Tensor:
        """Estimate competition context q_C(o_{n,m}) purely from local observation (zero comm)."""
        return self.q_context(local_obs)

    def estimate_local_peer_mean(self, local_obs: torch.Tensor) -> torch.Tensor:
        """Estimate peer mean-field [mean o_{-n}, mean a_{-n}] purely from local observation (zero comm)."""
        return self.q_peer_mean(local_obs)

    def predict_step(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        context: torch.Tensor,
        clip_reward: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Predict (\hat{o}_{n,z+1}, \hat{r}_{n,z}) given (o_{n,z}, \tilde{a}_{n,z}, c)."""
        inp = torch.cat([obs, act, context], dim=-1)
        next_obs_hat = self.q_dynamics(inp)
        reward_hat = self.q_reward(inp).squeeze(-1)
        if clip_reward:
            reward_hat = torch.clamp(
                reward_hat,
                min=self.cfg.reward_clip_range[0],
                max=self.cfg.reward_clip_range[1],
            )
        return next_obs_hat, reward_hat

    def predict_local_step(
        self,
        local_obs: torch.Tensor,
        local_act: torch.Tensor,
        clip_reward: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decentralized 1-step imagination using locally estimated context q_C(o_n)."""
        c_hat = self.estimate_local_context(local_obs)
        next_obs_hat, reward_hat = self.predict_step(
            local_obs, local_act, c_hat, clip_reward=clip_reward
        )
        return next_obs_hat, reward_hat, c_hat

    def compute_loss(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> WorldModelLossOutput:
        r"""Compute joint centralized World Model loss L_{WM} (Eq. 19)."""
        c_minus_n = self.aggregate_mean_field_context(obs, act)  # (B, N, d_c)
        c_local_hat = self.estimate_local_context(obs)           # (B, N, d_c)

        peer_mean_true = SharedCritic.compute_leave_one_out_mean_field(obs, act)  # (B, N, 12)
        peer_mean_hat = self.estimate_local_peer_mean(obs)                        # (B, N, 12)

        next_obs_hat, reward_hat = self.predict_step(
            obs, act, c_minus_n, clip_reward=False
        )

        dyn_loss = F.mse_loss(next_obs_hat, next_obs)
        rew_loss = F.mse_loss(reward_hat, rewards)
        # Stop gradient on target mean-field context c_{-n,z} and peer_mean_true
        ctx_loss = F.mse_loss(c_local_hat, c_minus_n.detach()) + 0.5 * F.mse_loss(
            peer_mean_hat, peer_mean_true.detach()
        )

        total = (
            self.cfg.loss_weight_dynamics * dyn_loss
            + self.cfg.loss_weight_reward * rew_loss
            + self.cfg.loss_weight_context * ctx_loss
        )
        return WorldModelLossOutput(
            total_loss=total,
            dynamics_loss=dyn_loss,
            reward_loss=rew_loss,
            context_loss=ctx_loss,
        )
