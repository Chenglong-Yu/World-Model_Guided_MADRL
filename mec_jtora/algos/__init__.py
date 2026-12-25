"""Multi-agent reinforcement learning and baseline algorithms for MEC-JTORA."""

from typing import Any, Dict, Optional

import torch

from mec_jtora.algos.greedy_baseline import MyopicGreedyAgent
from mec_jtora.algos.maddpg import MADDPGAgent
from mec_jtora.algos.maddqn_madqn import MADDQNAgent, MADQNAgent
from mec_jtora.algos.mappo import MAPPOAgent
from mec_jtora.algos.planner import DecentralizedWorldModelPlanner, PlannerConfig
from mec_jtora.algos.replay_buffer import MultiAgentReplayBuffer
from mec_jtora.algos.wmee_cmadrl import EECMADRLAgent, WMEECMADRLAgent

ALGO_REGISTRY = {
    "WMEE-CMADRL": WMEECMADRLAgent,
    "EE-CMADRL": EECMADRLAgent,
    "MADDPG": MADDPGAgent,
    "MAPPO": MAPPOAgent,
    "MADDQN": MADDQNAgent,
    "MADQN": MADQNAgent,
    "Greedy": MyopicGreedyAgent,
}


def build_agent(
    algo_name: str,
    num_agents: int,
    config: Optional[Dict[str, Any]] = None,
    device: Optional[str | torch.device] = None,
    seed: int = 42,
) -> Any:
    """Factory builder for all 7 algorithms under identical config and seed."""
    if algo_name not in ALGO_REGISTRY:
        raise ValueError(
            f"Unknown algo_name {algo_name!r}; valid options: {tuple(ALGO_REGISTRY.keys())}"
        )
    cls = ALGO_REGISTRY[algo_name]
    if algo_name == "Greedy":
        return cls(num_agents=num_agents, config=config, seed=seed)
    return cls(num_agents=num_agents, config=config, device=device, seed=seed)


__all__ = [
    "ALGO_REGISTRY",
    "DecentralizedWorldModelPlanner",
    "EECMADRLAgent",
    "MADDPGAgent",
    "MADDQNAgent",
    "MADQNAgent",
    "MAPPOAgent",
    "MultiAgentReplayBuffer",
    "MyopicGreedyAgent",
    "PlannerConfig",
    "WMEECMADRLAgent",
    "build_agent",
]
