r"""Four-layer neural network architectures for WMEE-CMADRL and baseline algorithms.

Addresses Reviewer R2.10 (Reproducibility & Architectural Clarity):
  - Strictly implements the 4-layer fully connected architecture (Input + 2 Hidden Layers + Output),
    with configurable widths (default [256, 128]), `LayerNorm + ReLU` hidden blocks, and explicit
    output activations configured in `configs/default.yaml`.
  - Provides both single-agent modules (`Actor`) and fused GPU-batched multi-agent modules
    (`BatchedMultiAgentActors`, `BatchedMultiAgentCritics`, `BatchedDiscreteQNetworks`) where
    every AGV n in {0, ..., N-1} maintains 100% independent weights while executing in fused
    batched matrix multiplications on GPU.
  - Implements the MASC (Multi-Agent Shared Critic) `SharedCritic` conditioned on own state-action
    plus N-invariant leave-one-out peer mean-field competition state-action
    [o_{n,m}, \tilde{a}_{n,m}, \bar{o}_{-n,m}, \bar{a}_{-n,m}], scaling seamlessly from N = 10 to
    N = 100+ with zero parameter growth while preserving zero-communication decentralized Actor execution.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def select_torch_device(device_spec: str = "auto") -> torch.device:
    """Select PyTorch device; 'auto' picks the CUDA GPU with the largest free VRAM."""
    if device_spec != "auto":
        return torch.device(device_spec)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best_idx = 0
    best_free = -1
    for idx in range(torch.cuda.device_count()):
        try:
            free_bytes, _ = torch.cuda.mem_get_info(idx)
        except Exception:
            free_bytes = 0
        if free_bytes > best_free:
            best_free = free_bytes
            best_idx = idx
    return torch.device(f"cuda:{best_idx}")


def _get_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "relu":
        return nn.ReLU()
    if key == "elu":
        return nn.ELU()
    if key == "gelu":
        return nn.GELU()
    if key == "tanh":
        return nn.Tanh()
    if key == "sigmoid":
        return nn.Sigmoid()
    if key in ("identity", "linear", "none"):
        return nn.Identity()
    raise ValueError(f"Unsupported activation: {name!r}")


def _apply_functional_activation(x: torch.Tensor, name: str) -> torch.Tensor:
    key = name.lower()
    if key == "relu":
        return F.relu(x)
    if key == "elu":
        return F.elu(x)
    if key == "gelu":
        return F.gelu(x)
    if key == "tanh":
        return torch.tanh(x)
    if key == "sigmoid":
        return torch.sigmoid(x)
    if key in ("identity", "linear", "none"):
        return x
    raise ValueError(f"Unsupported activation: {name!r}")


@torch.no_grad()
def soft_update_params(target: nn.Module, source: nn.Module, tau: float) -> None:
    """Polyak soft update: theta_target <- (1 - tau) * theta_target + tau * theta_source."""
    one_minus_tau = 1.0 - float(tau)
    for p_targ, p_src in zip(target.parameters(), source.parameters()):
        p_targ.data.mul_(one_minus_tau).add_(p_src.data, alpha=float(tau))


class MLP4Layer(nn.Module):
    """Canonical 4-layer MLP (Input -> Hidden1 -> Hidden2 -> Output) with LayerNorm + Activation."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dims: Sequence[int] = (256, 128),
        use_layernorm: bool = True,
        hidden_activation: str = "relu",
        output_activation: str = "identity",
    ) -> None:
        super().__init__()
        if len(hidden_dims) != 2:
            raise ValueError(
                f"4-layer structure requires exactly 2 hidden layers, got {tuple(hidden_dims)}"
            )
        h1, h2 = int(hidden_dims[0]), int(hidden_dims[1])
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.hidden_dims: Tuple[int, int] = (h1, h2)

        self.fc1 = nn.Linear(self.in_dim, h1)
        self.ln1 = nn.LayerNorm(h1) if use_layernorm else nn.Identity()
        self.act1 = _get_activation(hidden_activation)

        self.fc2 = nn.Linear(h1, h2)
        self.ln2 = nn.LayerNorm(h2) if use_layernorm else nn.Identity()
        self.act2 = _get_activation(hidden_activation)

        self.fc_out = nn.Linear(h2, self.out_dim)
        self.act_out = _get_activation(output_activation)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.orthogonal_(self.fc1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.fc2.bias)
        nn.init.orthogonal_(self.fc_out.weight, gain=0.1)
        nn.init.zeros_(self.fc_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.ln1(self.fc1(x)))
        h = self.act2(self.ln2(self.fc2(h)))
        return self.act_out(self.fc_out(h))


class Actor(nn.Module):
    r"""Single-AGV 4-layer Actor mapping 9D observation o_{n,m} -> 3D action \tilde{a}_{n,m} in [0, 1]^3."""

    def __init__(
        self,
        obs_dim: int = 9,
        act_dim: int = 3,
        hidden_dims: Sequence[int] = (256, 128),
        use_layernorm: bool = True,
        hidden_activation: str = "relu",
        output_activation: str = "sigmoid",
    ) -> None:
        super().__init__()
        self.net = MLP4Layer(
            in_dim=obs_dim,
            out_dim=act_dim,
            hidden_dims=hidden_dims,
            use_layernorm=use_layernorm,
            hidden_activation=hidden_activation,
            output_activation=output_activation,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class _BatchedIndependentMLP4Layer(nn.Module):
    """Fused GPU tensor implementation of N completely independent 4-layer MLPs."""

    def __init__(
        self,
        num_agents: int,
        in_dim: int,
        out_dim: int,
        hidden_dims: Sequence[int] = (256, 128),
        use_layernorm: bool = True,
        hidden_activation: str = "relu",
        output_activation: str = "identity",
        out_init_gain: float = 0.1,
    ) -> None:
        super().__init__()
        if len(hidden_dims) != 2:
            raise ValueError(f"Expected 2 hidden dims, got {tuple(hidden_dims)}")
        self.num_agents = int(num_agents)
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        h1, h2 = int(hidden_dims[0]), int(hidden_dims[1])
        self.h1, self.h2 = h1, h2
        self.use_layernorm = bool(use_layernorm)
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation

        self.w1 = nn.Parameter(torch.empty(self.num_agents, self.in_dim, h1))
        self.b1 = nn.Parameter(torch.zeros(self.num_agents, h1))
        self.w2 = nn.Parameter(torch.empty(self.num_agents, h1, h2))
        self.b2 = nn.Parameter(torch.zeros(self.num_agents, h2))
        self.w3 = nn.Parameter(torch.empty(self.num_agents, h2, self.out_dim))
        self.b3 = nn.Parameter(torch.zeros(self.num_agents, self.out_dim))

        if self.use_layernorm:
            self.ln1_w = nn.Parameter(torch.ones(self.num_agents, h1))
            self.ln1_b = nn.Parameter(torch.zeros(self.num_agents, h1))
            self.ln2_w = nn.Parameter(torch.ones(self.num_agents, h2))
            self.ln2_b = nn.Parameter(torch.zeros(self.num_agents, h2))
        else:
            self.register_parameter("ln1_w", None)
            self.register_parameter("ln1_b", None)
            self.register_parameter("ln2_w", None)
            self.register_parameter("ln2_b", None)

        self._reset_parameters(out_init_gain)

    def _reset_parameters(self, out_init_gain: float) -> None:
        for n in range(self.num_agents):
            nn.init.orthogonal_(self.w1.data[n], gain=math.sqrt(2.0))
            nn.init.orthogonal_(self.w2.data[n], gain=math.sqrt(2.0))
            nn.init.orthogonal_(self.w3.data[n], gain=out_init_gain)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        unbatched = x.ndim == 2
        if unbatched:
            x = x.unsqueeze(0)
        if x.ndim != 3 or x.shape[1] != self.num_agents or x.shape[2] != self.in_dim:
            raise ValueError(
                f"Expected shape (B, {self.num_agents}, {self.in_dim}), got {tuple(x.shape)}"
            )

        xt = x.transpose(0, 1)  # (N, B, in_dim)
        h1 = torch.baddbmm(self.b1.unsqueeze(1), xt, self.w1)
        if self.use_layernorm and self.ln1_w is not None and self.ln1_b is not None:
            h1 = F.layer_norm(h1, (self.h1,), eps=1.0e-5) * self.ln1_w.unsqueeze(1) + self.ln1_b.unsqueeze(1)
        h1 = _apply_functional_activation(h1, self.hidden_activation)

        h2 = torch.baddbmm(self.b2.unsqueeze(1), h1, self.w2)
        if self.use_layernorm and self.ln2_w is not None and self.ln2_b is not None:
            h2 = F.layer_norm(h2, (self.h2,), eps=1.0e-5) * self.ln2_w.unsqueeze(1) + self.ln2_b.unsqueeze(1)
        h2 = _apply_functional_activation(h2, self.hidden_activation)

        out = torch.baddbmm(self.b3.unsqueeze(1), h2, self.w3)
        out = _apply_functional_activation(out, self.output_activation).transpose(0, 1)
        return out.squeeze(0) if unbatched else out


class BatchedMultiAgentActors(nn.Module):
    r"""N independent 4-layer Actor networks \pi_{\phi_n}(o_{n,m}) -> \tilde{a}_{n,m} in [0, 1]^3."""

    def __init__(
        self,
        num_agents: int,
        obs_dim: int = 9,
        act_dim: int = 3,
        hidden_dims: Sequence[int] = (256, 128),
        use_layernorm: bool = True,
        hidden_activation: str = "relu",
        output_activation: str = "sigmoid",
    ) -> None:
        super().__init__()
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.mlp = _BatchedIndependentMLP4Layer(
            num_agents=num_agents,
            in_dim=obs_dim,
            out_dim=act_dim,
            hidden_dims=hidden_dims,
            use_layernorm=use_layernorm,
            hidden_activation=hidden_activation,
            output_activation=output_activation,
            out_init_gain=0.1,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(obs)


class SharedCritic(nn.Module):
    r"""MASC Shared Action-Value Critic Q_\omega(o_{n,m}, \tilde{a}_{n,m}, \bar{o}_{-n,m}, \bar{a}_{-n,m}).

    All N agents share this single 4-layer centralized critic during training. Because the
    enhanced input [o_{n,m}, \tilde{a}_{n,m}, \bar{o}_{-n,m}, \bar{a}_{-n,m}] has fixed N-invariant
    dimension 2 * (9 + 3) = 24, the architecture scales seamlessly from N = 10 to N = 100+ with
    zero parameter growth while capturing exact multi-AGV peer competition during centralized
    training (and requiring zero critic communication during decentralized EE-CMADRL execution).
    """

    def __init__(
        self,
        obs_dim: int = 9,
        act_dim: int = 3,
        hidden_dims: Sequence[int] = (256, 128),
        use_layernorm: bool = True,
        hidden_activation: str = "relu",
        output_activation: str = "identity",
        use_agent_id: bool = False,
        use_mean_field: bool = True,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.use_agent_id = bool(use_agent_id)
        self.use_mean_field = bool(use_mean_field)
        base_dim = self.obs_dim + self.act_dim
        mf_dim = base_dim if self.use_mean_field else 0
        in_dim = base_dim + mf_dim + (1 if self.use_agent_id else 0)
        self.net = MLP4Layer(
            in_dim=in_dim,
            out_dim=1,
            hidden_dims=hidden_dims,
            use_layernorm=use_layernorm,
            hidden_activation=hidden_activation,
            output_activation=output_activation,
        )

    @staticmethod
    def compute_leave_one_out_mean_field(
        obs: torch.Tensor,
        act: torch.Tensor,
    ) -> torch.Tensor:
        """Compute [mean_{j!=n} o_j, mean_{j!=n} a_j] along agent dimension (-2)."""
        joint = torch.cat([obs, act], dim=-1)
        if joint.ndim < 2 or joint.shape[-2] <= 1:
            return torch.zeros_like(joint)
        n_ag = joint.shape[-2]
        sum_all = joint.sum(dim=-2, keepdim=True)
        return (sum_all - joint) / float(n_ag - 1)

    def forward(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        agent_id_norm: Optional[torch.Tensor] = None,
        peer_mean: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        parts = [obs, act]
        if self.use_mean_field:
            if peer_mean is None:
                peer_mean = self.compute_leave_one_out_mean_field(obs, act)
            parts.append(peer_mean)
        if self.use_agent_id:
            if agent_id_norm is None:
                if obs.ndim >= 2:
                    n = obs.shape[-2]
                    ids = torch.linspace(
                        0.0, 1.0, steps=n, device=obs.device, dtype=obs.dtype
                    )
                    shape = [1] * (obs.ndim - 2) + [n, 1]
                    agent_id_norm = ids.view(*shape).expand(*obs.shape[:-1], 1)
                else:
                    agent_id_norm = torch.zeros(
                        *obs.shape[:-1], 1, device=obs.device, dtype=obs.dtype
                    )
            parts.append(agent_id_norm)
        x = torch.cat(parts, dim=-1)
        return self.net(x).squeeze(-1)


class SharedValueCritic(nn.Module):
    """MASC Shared State-Value Critic V_omega(o_{n,m}) -> scalar V-value (used by MAPPO)."""

    def __init__(
        self,
        obs_dim: int = 9,
        hidden_dims: Sequence[int] = (256, 128),
        use_layernorm: bool = True,
        hidden_activation: str = "relu",
    ) -> None:
        super().__init__()
        self.net = MLP4Layer(
            in_dim=obs_dim,
            out_dim=1,
            hidden_dims=hidden_dims,
            use_layernorm=use_layernorm,
            hidden_activation=hidden_activation,
            output_activation="identity",
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class BatchedMultiAgentCritics(nn.Module):
    """N independent 4-layer Q-Critics (used by MADDPG without MASC critic sharing)."""

    def __init__(
        self,
        num_agents: int,
        in_dim: int,
        hidden_dims: Sequence[int] = (256, 128),
        use_layernorm: bool = True,
        hidden_activation: str = "relu",
    ) -> None:
        super().__init__()
        self.mlp = _BatchedIndependentMLP4Layer(
            num_agents=num_agents,
            in_dim=in_dim,
            out_dim=1,
            hidden_dims=hidden_dims,
            use_layernorm=use_layernorm,
            hidden_activation=hidden_activation,
            output_activation="identity",
            out_init_gain=1.0,
        )

    def forward(self, critic_input: torch.Tensor) -> torch.Tensor:
        return self.mlp(critic_input).squeeze(-1)


class BatchedDiscreteQNetworks(nn.Module):
    """N independent 4-layer Discrete Q-Networks Q_{theta_n}(o_{n,m}) -> R^{num_actions} (MADDQN/MADQN)."""

    def __init__(
        self,
        num_agents: int,
        obs_dim: int = 9,
        num_actions: int = 16,
        hidden_dims: Sequence[int] = (256, 128),
        use_layernorm: bool = True,
        hidden_activation: str = "relu",
    ) -> None:
        super().__init__()
        self.num_agents = int(num_agents)
        self.num_actions = int(num_actions)
        self.mlp = _BatchedIndependentMLP4Layer(
            num_agents=num_agents,
            in_dim=obs_dim,
            out_dim=num_actions,
            hidden_dims=hidden_dims,
            use_layernorm=use_layernorm,
            hidden_activation=hidden_activation,
            output_activation="identity",
            out_init_gain=1.0,
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(obs)
