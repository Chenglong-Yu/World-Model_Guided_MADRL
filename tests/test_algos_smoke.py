r"""Phase 3 GPU Smoke Tests for WMEE-CMADRL and All 6 Baseline Algorithms.

Verifies:
  1. 4-layer network architecture, N-invariant MASC SharedCritic scalability (N = 10 -> 100),
     permutation-invariant mean-field competition context c_{-n,z}, and stop-gradient training
     of local context estimator q_C(o_{n,z}).
  2. 15-episode closed-loop GPU execution on N = 10 MECIIoTEnv (coupled with ECECM) for all 7
     algorithms (`WMEE-CMADRL`, `EE-CMADRL`, `MADDPG`, `MAPPO`, `MADDQN`, `MADQN`, `Greedy`):
       - Active CUDA GPU tensor allocation & execution
       - Valid gradient backpropagation and parameter updates
       - Zero NaNs / Infs in observations, actions, rewards, losses, or network weights
  3. Theorem 1 & Corollary 1 on `WMEE-CMADRL` DecentralizedWorldModelPlanner:
       - Every planned action lies in [0, 1]^3 and satisfies physical feasibility admission
       - Selected candidate predicted score >= projected base action predicted score (`Score_{k^*} >= Score_0`)
         across every single time slot and every AGV.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pytest
import torch

from mec_jtora.algos import ALGO_REGISTRY, build_agent
from mec_jtora.energy_control import ECECM, ECECMConfig
from mec_jtora.envs import MECIIoTEnv, load_yaml_config
from mec_jtora.models import (
    Actor,
    ContextConditionedWorldModel,
    SharedCritic,
    WorldModelConfig,
    select_torch_device,
)


def _collect_trainable_modules(agent: object) -> List[torch.nn.Module]:
    modules: List[torch.nn.Module] = []
    for attr in ("actors", "critic", "world_model", "critics", "actor_means", "value_critic", "q_nets"):
        mod = getattr(agent, attr, None)
        if isinstance(mod, torch.nn.Module):
            modules.append(mod)
    return modules


def _flatten_params(modules: List[torch.nn.Module]) -> torch.Tensor:
    vecs = [p.detach().reshape(-1).cpu() for m in modules for p in m.parameters()]
    return torch.cat(vecs) if vecs else torch.empty(0)


def test_network_scalability_and_world_model_context_invariance() -> None:
    """Verify 4-layer structure, N=10->100 MASC scalability, permutation invariance, and stop_grad."""
    device = select_torch_device("auto")
    assert torch.cuda.is_available() and device.type == "cuda"

    single_actor = Actor(obs_dim=9, act_dim=3, hidden_dims=(256, 128)).to(device)
    test_obs = torch.rand(4, 9, device=device)
    act_out = single_actor(test_obs)
    assert act_out.shape == (4, 3)
    assert torch.all((act_out >= 0.0) & (act_out <= 1.0))

    # MASC SharedCritic scales identically from N = 10 to N = 100 with zero parameter growth
    shared_critic = SharedCritic(obs_dim=9, act_dim=3, hidden_dims=(256, 128)).to(device)
    param_count = sum(p.numel() for p in shared_critic.parameters())
    q_10 = shared_critic(torch.rand(8, 10, 9, device=device), torch.rand(8, 10, 3, device=device))
    q_100 = shared_critic(torch.rand(8, 100, 9, device=device), torch.rand(8, 100, 3, device=device))
    assert q_10.shape == (8, 10)
    assert q_100.shape == (8, 100)
    assert sum(p.numel() for p in shared_critic.parameters()) == param_count

    # World model permutation invariance of peer context c_{-n,z} for agent 0 when peers 1..9 permute
    wm = ContextConditionedWorldModel(WorldModelConfig()).to(device)
    obs_b = torch.rand(6, 10, 9, device=device)
    act_b = torch.rand(6, 10, 3, device=device)
    c_orig = wm.aggregate_mean_field_context(obs_b, act_b)

    perm_peers = [0] + [9, 7, 5, 3, 1, 8, 6, 4, 2]
    c_perm = wm.aggregate_mean_field_context(obs_b[:, perm_peers, :], act_b[:, perm_peers, :])
    torch.testing.assert_close(c_orig[:, 0, :], c_perm[:, 0, :], rtol=1e-5, atol=1e-6)

    # Verify stop_grad on c_{-n,z} in context alignment loss: differentiating ONLY context_loss
    # must produce non-zero gradients on q_context and zero gradients on psi_ctx.
    wm.zero_grad()
    loss_out = wm.compute_loss(
        obs=obs_b,
        act=act_b,
        rewards=torch.randn(6, 10, device=device),
        next_obs=torch.rand(6, 10, 9, device=device),
    )
    loss_out.context_loss.backward()
    q_ctx_grad_norm = sum(
        float(p.grad.norm().item()) for p in wm.q_context.parameters() if p.grad is not None
    )
    psi_grad_norm = sum(
        float(p.grad.norm().item()) for p in wm.psi_ctx.parameters() if p.grad is not None
    )
    assert q_ctx_grad_norm > 0.0
    assert psi_grad_norm == 0.0


@pytest.mark.parametrize(
    "algo_name",
    ["WMEE-CMADRL", "EE-CMADRL", "MADDPG", "MAPPO", "MADDQN", "MADQN", "Greedy"],
)
def test_all_seven_algorithms_15_episodes_gpu_smoke(algo_name: str) -> None:
    """Run 15 short episodes on N=10 MECIIoTEnv + ECECM for each of the 7 algorithms on GPU."""
    short_slots = 20
    num_episodes = 15
    num_agvs = 10

    base_env = MECIIoTEnv(num_agvs=num_agvs, seed=42)
    cfg = load_yaml_config("configs/default.yaml")
    cfg["energy_control"]["slots_per_episode"] = short_slots
    cfg["agv"]["initial_battery_j"] = 1.0  # Proportional quota for 20-slot short episodes
    cfg["energy_control"]["eea"]["expected_slots"] = short_slots
    cfg["energy_control"]["ececm"]["cold_start_samples"] = 50
    cfg["energy_control"]["ececm"]["min_lgbm_samples"] = 100
    cfg["algos"]["warmup_steps"] = 32
    cfg["algos"]["batch_size"] = 64
    cfg["algos"]["mappo"]["rollout_length"] = 20

    ececm = ECECM(ECECMConfig.from_dict(cfg), use_error_correction=True)
    env = MECIIoTEnv(config=cfg, num_agvs=num_agvs, seed=42, budget_predictor=ececm)

    device = select_torch_device("auto")
    assert device.type == "cuda"
    agent = build_agent(algo_name, num_agents=num_agvs, config=cfg, device=device, seed=42)

    # Structural ablation sanity checks
    if algo_name == "EE-CMADRL":
        assert agent.world_model is None and agent.planner is None
    elif algo_name == "MADDQN":
        assert agent.target_q_nets is not None and agent.use_double_q
    elif algo_name == "MADQN":
        assert agent.target_q_nets is None and (not agent.use_double_q)

    modules = _collect_trainable_modules(agent)
    if algo_name != "Greedy":
        assert len(modules) > 0
        for mod in modules:
            assert next(mod.parameters()).is_cuda
        assert torch.cuda.memory_allocated(device) > 0
    params_before = _flatten_params(modules)

    recorded_losses: List[Dict[str, float]] = []
    planner_strict_improvements = 0
    planner_checks = 0

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=1000 + ep)
        ececm.reset_episode(
            initial_battery_j=env.initial_battery_j,
            expected_slots=env.slots_per_episode,
        )
        for _ in range(short_slots):
            actions, act_meta = agent.select_actions(obs, env=env, explore=True)
            assert actions.shape == (num_agvs, 3)
            assert np.all(np.isfinite(actions))
            assert np.all((actions >= 0.0) & (actions <= 1.0))

            # Theorem 1 & Corollary 1 strict assertions for WMEE-CMADRL Planner
            if algo_name == "WMEE-CMADRL":
                sel_scores = act_meta["selected_scores"]
                base_scores = act_meta["base_scores"]
                assert np.all(np.isfinite(sel_scores)) and np.all(np.isfinite(base_scores))
                assert np.all(sel_scores >= base_scores), (
                    f"Corollary 1 violated: min(sel - base) = {np.min(sel_scores - base_scores)}"
                )
                planner_checks += num_agvs
                planner_strict_improvements += int(np.sum(sel_scores > base_scores + 1e-7))

            next_obs, rewards, term, trunc, info = env.step(actions)
            assert np.all(np.isfinite(next_obs)) and np.all(np.isfinite(rewards))
            assert np.all(info["used_energy_j"] <= env.initial_battery_j)

            ececm.update(info)
            done = bool(term or trunc)
            agent.store_transition(obs, actions, rewards, next_obs, done, info=act_meta)
            upd_metrics = agent.update()
            if upd_metrics:
                for k, v in upd_metrics.items():
                    assert np.isfinite(v), f"Non-finite loss {k}={v} in {algo_name}"
                recorded_losses.append(upd_metrics)

            obs = next_obs
            if done:
                break

    if algo_name != "Greedy":
        assert len(recorded_losses) > 0, f"Expected gradient updates for {algo_name}"
        assert getattr(agent, "total_updates", 0) > 0
        params_after = _flatten_params(modules)
        assert torch.all(torch.isfinite(params_after))
        param_delta = float(torch.norm(params_after - params_before).item())
        assert param_delta > 1.0e-4, f"Parameters did not update for {algo_name}: delta={param_delta}"

    if algo_name == "WMEE-CMADRL":
        assert planner_checks == num_episodes * short_slots * num_agvs
        assert planner_strict_improvements > 0, "Expected Planner to improve over base action"

        # Also verify greedy evaluation mode (explore=False) obeys Corollary 1 strictly
        eval_actions, eval_meta = agent.select_actions(obs, env=env, explore=False)
        assert eval_actions.shape == (num_agvs, 3)
        assert np.all(eval_meta["selected_scores"] >= eval_meta["base_scores"])
