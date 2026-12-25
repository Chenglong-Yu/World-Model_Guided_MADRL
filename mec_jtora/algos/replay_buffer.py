"""Efficient multi-agent experience replay buffer with direct GPU batch sampling."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch


class MultiAgentReplayBuffer:
    """Circular replay buffer storing joint multi-agent transitions (o_m, a_m, r_m, o_{m+1}, done)."""

    def __init__(
        self,
        capacity: int,
        num_agents: int,
        obs_dim: int = 9,
        act_dim: int = 3,
        discrete_actions: bool = False,
        seed: int = 42,
    ) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.capacity = int(capacity)
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.discrete_actions = bool(discrete_actions)
        self.rng = np.random.default_rng(seed)

        self.obs_buf = np.zeros((self.capacity, self.num_agents, self.obs_dim), dtype=np.float32)
        if self.discrete_actions:
            self.act_buf = np.zeros((self.capacity, self.num_agents), dtype=np.int64)
        else:
            self.act_buf = np.zeros(
                (self.capacity, self.num_agents, self.act_dim), dtype=np.float32
            )
        self.rew_buf = np.zeros((self.capacity, self.num_agents), dtype=np.float32)
        self.next_obs_buf = np.zeros(
            (self.capacity, self.num_agents, self.obs_dim), dtype=np.float32
        )
        self.done_buf = np.zeros((self.capacity, 1), dtype=np.float32)

        self._ptr: int = 0
        self._size: int = 0

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """Store one multi-agent transition at the current circular pointer."""
        self.obs_buf[self._ptr] = obs
        self.act_buf[self._ptr] = actions
        self.rew_buf[self._ptr] = rewards
        self.next_obs_buf[self._ptr] = next_obs
        self.done_buf[self._ptr, 0] = 1.0 if done else 0.0

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self.capacity, self._size + 1)

    def sample(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a random minibatch directly onto the target PyTorch device."""
        if self._size == 0:
            raise RuntimeError("Cannot sample from an empty MultiAgentReplayBuffer")
        idx = self.rng.integers(0, self._size, size=int(batch_size))

        obs_t = torch.as_tensor(self.obs_buf[idx], dtype=torch.float32, device=device)
        if self.discrete_actions:
            act_t = torch.as_tensor(self.act_buf[idx], dtype=torch.long, device=device)
        else:
            act_t = torch.as_tensor(self.act_buf[idx], dtype=torch.float32, device=device)
        rew_t = torch.as_tensor(self.rew_buf[idx], dtype=torch.float32, device=device)
        next_obs_t = torch.as_tensor(self.next_obs_buf[idx], dtype=torch.float32, device=device)
        done_t = torch.as_tensor(self.done_buf[idx], dtype=torch.float32, device=device)
        return obs_t, act_t, rew_t, next_obs_t, done_t
