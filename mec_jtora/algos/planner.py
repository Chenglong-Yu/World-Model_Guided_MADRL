r"""Decentralized Zero-Communication World-Model MPC Planner (Eq. 25, Theorem 1 & Corollary 1).

During decentralized execution at slot m:
  1. Each AGV n inputs ONLY its local 9D observation o_{n,m} (zero inter-AGV communication).
  2. Around the Actor's base action \tilde{a}_{n,m,base} = \pi_{\phi_n}(o_{n,m}), generates K
     candidate actions (with candidate k = 0 strictly equal to the base action) across multiple
     noise scales and mode-flip perturbations.
  3. Validates and projects all N * K candidates onto each AGV's local physical feasible region
     \Pi_{A_{n,m}}, re-encoding normalized [0, 1]^3 actions idempotently within the parameterized
     [P_{min}, P_{max}(\bar{E}_{n,m})] and [f_{min}, f_{max}(\bar{E}_{n,m})] intervals (Theorem 1).
  4. Merges all N * K candidate trajectories into a single contiguous GPU tensor of shape
     (K, N, ...) and unrolls H steps in parallel using local competition context estimator
     q_C(\hat{o}_{n,m+h}), dynamics q_D, reward q_R, local Actor \pi_{\phi_n}, and terminal
     MASC SharedCritic Q_\omega with local peer mean estimator q_M (Eq. 25, zero communication).
  5. Selects k_n^* = \arg\max_{k in {0..K-1}} Score_{n,k}. Because candidate 0 is the projected
     base action, Score_{n,k_n^*} >= Score_{n,0} holds identically for every AGV (Corollary 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from mec_jtora.envs.feasibility import ProjectionResult
from mec_jtora.envs.mec_iiot_env import MECIIoTEnv
from mec_jtora.models.networks import BatchedMultiAgentActors, SharedCritic
from mec_jtora.models.world_model import ContextConditionedWorldModel


@dataclass
class PlannerConfig:
    """Configuration for DecentralizedWorldModelPlanner."""

    num_candidates: int = 16
    horizon: int = 3
    gamma: float = 0.96
    noise_scales: Tuple[float, ...] = (0.03, 0.08, 0.16)
    mode_flip_fraction: float = 0.18
    proximal_weight: float = 2.5
    reward_clip_range: Tuple[float, float] = (-3.5, 12.0)
    value_clip_range: Tuple[float, float] = (-45.0, 220.0)

    @classmethod
    def from_dict(cls, cfg_dict: Dict[str, Any]) -> "PlannerConfig":
        p_cfg = cfg_dict.get("planner", {})
        wm_cfg = cfg_dict.get("world_model", {})
        a_cfg = cfg_dict.get("algos", {})
        scales = tuple(map(float, p_cfg.get("noise_scales", (0.03, 0.08, 0.16))))
        r_clip = tuple(map(float, wm_cfg.get("reward_clip_range", (-3.5, 12.0))))
        v_clip = tuple(map(float, wm_cfg.get("value_clip_range", (-45.0, 220.0))))
        return cls(
            num_candidates=int(p_cfg.get("num_candidates", 16)),
            horizon=int(p_cfg.get("horizon", wm_cfg.get("imagination_horizon", 3))),
            gamma=float(a_cfg.get("gamma", 0.96)),
            noise_scales=scales if len(scales) > 0 else (0.08,),
            mode_flip_fraction=float(p_cfg.get("mode_flip_fraction", 0.18)),
            proximal_weight=float(p_cfg.get("proximal_weight", 2.5)),
            reward_clip_range=(r_clip[0], r_clip[1]),
            value_clip_range=(v_clip[0], v_clip[1]),
        )


def project_candidates_to_normalized_feasible(
    raw_candidates: np.ndarray,
    env: MECIIoTEnv,
    robust_offloader_margin: float = 0.0,
    robust_cycle_margin: float = 0.0,
) -> Tuple[np.ndarray, ProjectionResult]:
    r"""Project raw candidate actions of shape (N, K, 3) or (N, 3) into normalized feasible [0, 1]^3.

    Preserves exact idempotence under the parameterized feasible interval mapping:
        P_{n,m} = P_{min} + \tilde{P} * (P_{max}(\bar{E}) - P_{min})
        f_{n,m} = f_{min} + \tilde{f} * (f_{max}(\bar{E}) - f_{min})
    so applying `env.step()` on the returned normalized vector executes the identical physical
    `(x_exec, p_exec_w, f_exec_hz)`.
    """
    arr = np.asarray(raw_candidates, dtype=np.float64)
    is_2d = arr.ndim == 2
    if is_2d:
        arr = arr[:, None, :]
    n_agents, k_cands, _ = arr.shape
    flat_raw = np.clip(arr.reshape(n_agents * k_cands, 3), 0.0, 1.0)

    est_bw_hz, est_edge_delay_s = env.estimate_offload_congestion()

    proj = env.projector.project(
        raw_actions=flat_raw,
        data_bits=np.repeat(env.data_bits, k_cands),
        cycles_per_bit=np.repeat(env.cycles_per_bit, k_cands),
        max_delay_s=np.repeat(env.max_delay_s, k_cands),
        channel_gain=np.repeat(env.channel_gains, k_cands),
        rem_energy_j=np.repeat(env.rem_energy_j, k_cands),
        pred_budget_j=np.repeat(env.pred_budget_j, k_cands),
        est_bandwidth_hz=np.repeat(est_bw_hz, k_cands),
        est_edge_delay_s=np.repeat(est_edge_delay_s, k_cands),
    )

    p_exec_use = proj.p_exec_w.copy()
    if robust_offloader_margin > 0.0 or robust_cycle_margin > 0.0:
        est_n_off = env.total_bandwidth_hz / np.maximum(est_bw_hz, 1.0)
        rob_n_off = np.minimum(
            float(max(1, env.num_agvs)),
            np.maximum(1.0, est_n_off + float(robust_offloader_margin)),
        )
        rob_bw_hz = env.total_bandwidth_hz / rob_n_off
        rob_edge_delay_s = est_edge_delay_s * (1.0 + float(robust_cycle_margin))
        proj_rob = env.projector.project(
            raw_actions=flat_raw,
            data_bits=np.repeat(env.data_bits, k_cands),
            cycles_per_bit=np.repeat(env.cycles_per_bit, k_cands),
            max_delay_s=np.repeat(env.max_delay_s, k_cands),
            channel_gain=np.repeat(env.channel_gains, k_cands),
            rem_energy_j=np.repeat(env.rem_energy_j, k_cands),
            pred_budget_j=np.repeat(env.pred_budget_j, k_cands),
            est_bandwidth_hz=np.repeat(rob_bw_hz, k_cands),
            est_edge_delay_s=np.repeat(rob_edge_delay_s, k_cands),
        )
        off_nom = proj.admitted & (proj.x_exec == 0)
        off_rob = proj_rob.admitted & (proj_rob.x_exec == 0)
        p_cushion = np.minimum(
            proj.p_bounds_w[:, 1],
            np.maximum(proj.p_exec_w, 1.50 * proj.p_bounds_w[:, 0]),
        )
        p_rob_safe = np.where(off_rob, np.maximum(proj.p_exec_w, proj_rob.p_exec_w), p_cushion)
        p_exec_use = np.where(
            off_nom,
            np.clip(
                p_rob_safe,
                proj.p_bounds_w[:, 0],
                np.maximum(proj.p_bounds_w[:, 0], proj.p_bounds_w[:, 1]),
            ),
            p_exec_use,
        )

    out = flat_raw.copy()
    adm = proj.admitted
    loc = adm & (proj.x_exec == 1)
    off = adm & (proj.x_exec == 0)

    # Exact inverse interval encoding so \Pi_A(out) == (x_exec, p_exec_use, f_exec_hz)
    if np.any(loc):
        f_min = proj.f_bounds_hz[loc, 0]
        f_span = proj.f_bounds_hz[loc, 1] - f_min
        tilde_f_enc = np.where(
            f_span > 1.0e-9,
            (proj.f_exec_hz[loc] - f_min) / np.maximum(f_span, 1.0e-9),
            0.0,
        )
        out[loc, 0] = np.maximum(flat_raw[loc, 0], 0.55)
        out[loc, 2] = np.clip(tilde_f_enc, 0.0, 1.0)
    if np.any(off):
        p_min = proj.p_bounds_w[off, 0]
        p_span = proj.p_bounds_w[off, 1] - p_min
        tilde_p_enc = np.where(
            p_span > 1.0e-14,
            (p_exec_use[off] - p_min) / np.maximum(p_span, 1.0e-14),
            0.0,
        )
        out[off, 0] = np.minimum(flat_raw[off, 0], 0.45)
        out[off, 1] = np.clip(tilde_p_enc, 0.0, 1.0)

    shaped = out.reshape(n_agents, k_cands, 3).astype(np.float32)
    return (shaped[:, 0, :] if is_2d else shaped), proj


class DecentralizedWorldModelPlanner:
    """Zero-communication GPU-batched multi-step rollout Planner (Eq. 25)."""

    def __init__(
        self,
        config: Optional[PlannerConfig] = None,
        seed: int = 42,
    ) -> None:
        self.cfg = config or PlannerConfig()
        if self.cfg.num_candidates < 1:
            raise ValueError(f"num_candidates must be >= 1, got {self.cfg.num_candidates}")
        if self.cfg.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.cfg.horizon}")
        self.rng = np.random.default_rng(seed)

    def _sample_raw_candidates(
        self,
        base_actions_np: np.ndarray,
        explore_noise_bonus: float = 0.0,
        scale_multiplier: float = 1.0,
        allow_mode_flip: bool = True,
    ) -> np.ndarray:
        """Generate K candidate actions around base_actions_np of shape (N, 3); index 0 is base."""
        n_agents = base_actions_np.shape[0]
        k_total = self.cfg.num_candidates
        cands = np.repeat(base_actions_np[:, None, :], k_total, axis=1).astype(np.float64)
        if k_total == 1:
            return np.clip(cands, 0.0, 1.0)

        scales: Sequence[float] = self.cfg.noise_scales
        num_noisy = k_total - 1
        eff_mult = max(0.05, float(scale_multiplier))
        scale_vec = np.array(
            [scales[i % len(scales)] * eff_mult + explore_noise_bonus for i in range(num_noisy)],
            dtype=np.float64,
        )
        noise = self.rng.normal(0.0, 1.0, size=(n_agents, num_noisy, 3)) * scale_vec[None, :, None]
        perturbed = np.clip(cands[:, 1:, :] + noise, 0.0, 1.0)

        if allow_mode_flip and self.cfg.mode_flip_fraction > 0.0:
            n_flip = max(1, int(round(num_noisy * self.cfg.mode_flip_fraction)))
            perturbed[:, -n_flip:, 0] = np.clip(
                1.0 - base_actions_np[:, None, 0]
                + self.rng.normal(0.0, 0.03 * eff_mult, size=(n_agents, n_flip)),
                0.0,
                1.0,
            )
        cands[:, 1:, :] = perturbed
        return np.clip(cands, 0.0, 1.0)

    @torch.no_grad()
    def plan(
        self,
        obs_np: np.ndarray,
        actors: BatchedMultiAgentActors,
        critic: SharedCritic,
        world_model: ContextConditionedWorldModel,
        device: torch.device,
        env: Optional[MECIIoTEnv] = None,
        explore_noise_bonus: float = 0.0,
        scale_multiplier: float = 1.0,
        allow_mode_flip: bool = True,
        robust_offloader_margin: float = 0.0,
        robust_cycle_margin: float = 0.0,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        r"""Select highest-scoring feasible candidate action per AGV via batched N*K GPU rollout."""
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)  # (N, 9)
        n_agents = obs_t.shape[0]
        k_total = self.cfg.num_candidates

        base_act_t = actors(obs_t)  # (N, 3)
        base_act_np = base_act_t.detach().cpu().numpy()

        raw_cands_np = self._sample_raw_candidates(
            base_act_np,
            explore_noise_bonus=explore_noise_bonus,
            scale_multiplier=scale_multiplier,
            allow_mode_flip=allow_mode_flip,
        )

        if env is not None:
            feasible_cands_np, proj = project_candidates_to_normalized_feasible(
                raw_cands_np,
                env,
                robust_offloader_margin=robust_offloader_margin,
                robust_cycle_margin=robust_cycle_margin,
            )
            admitted_nk = proj.admitted.reshape(n_agents, k_total)
        else:
            feasible_cands_np = raw_cands_np.astype(np.float32)
            admitted_nk = np.ones((n_agents, k_total), dtype=bool)

        cands_kn = (
            torch.as_tensor(feasible_cands_np, dtype=torch.float32, device=device)
            .permute(1, 0, 2)
            .contiguous()
        )  # (K, N, 3)
        s_h = obs_t.unsqueeze(0).expand(k_total, n_agents, -1).contiguous()  # (K, N, 9)

        # Step h = 0 uses candidate actions cands_kn and zero-comm local context q_C(o_{n,m})
        c_0_single = world_model.estimate_local_context(obs_t)  # (N, d_c)
        c_0 = c_0_single.unsqueeze(0).expand(k_total, n_agents, -1)
        s_next, r_0 = world_model.predict_step(s_h, cands_kn, c_0, clip_reward=True)
        r_0 = torch.clamp(r_0, self.cfg.reward_clip_range[0], self.cfg.reward_clip_range[1])

        total_score_kn = r_0  # (K, N)
        discount = self.cfg.gamma
        s_h = s_next

        # Steps h = 1, ..., H - 1 unrolled using each AGV's own local Actor and local q_C
        for _ in range(1, self.cfg.horizon):
            a_h = actors(s_h)  # (K, N, 3)
            c_h = world_model.estimate_local_context(s_h)  # (K, N, d_c), zero inter-AGV comm
            s_h, r_h = world_model.predict_step(s_h, a_h, c_h, clip_reward=True)
            r_h = torch.clamp(r_h, self.cfg.reward_clip_range[0], self.cfg.reward_clip_range[1])
            total_score_kn = total_score_kn + discount * r_h
            discount *= self.cfg.gamma

        # Terminal bootstrap value at step H via MASC SharedCritic using zero-comm local peer estimator
        a_terminal = actors(s_h)  # (K, N, 3)
        peer_mean_terminal = world_model.estimate_local_peer_mean(s_h)  # (K, N, 12), zero comm!
        q_terminal = critic(s_h, a_terminal, peer_mean=peer_mean_terminal)  # (K, N)
        q_terminal = torch.clamp(
            q_terminal, self.cfg.value_clip_range[0], self.cfg.value_clip_range[1]
        )
        total_score_kn = total_score_kn + discount * q_terminal

        scores_nk = total_score_kn.permute(1, 0).contiguous()  # (N, K)
        if self.cfg.proximal_weight > 0.0 and k_total > 1:
            base_kn = cands_kn[0:1, :, :]  # (1, N, 3)
            sq_dist_nk = ((cands_kn - base_kn) ** 2).sum(dim=-1).permute(1, 0).contiguous()
            scores_nk = scores_nk - float(self.cfg.proximal_weight) * sq_dist_nk

        any_adm = admitted_nk.any(axis=1, keepdims=True)
        invalid_mask = np.where(any_adm, ~admitted_nk, False)
        if np.any(invalid_mask):
            inv_t = torch.as_tensor(invalid_mask, dtype=torch.bool, device=device)
            scores_nk = scores_nk.masked_fill(inv_t, -1.0e9)

        best_k_t = torch.argmax(scores_nk, dim=1)  # (N,)
        agent_arange = torch.arange(n_agents, device=device)
        selected_scores_t = scores_nk[agent_arange, best_k_t]
        base_scores_t = scores_nk[:, 0]

        best_k_np = best_k_t.cpu().numpy()
        selected_actions_np = feasible_cands_np[np.arange(n_agents), best_k_np]

        plan_info = {
            "selected_scores": selected_scores_t.cpu().numpy(),
            "base_scores": base_scores_t.cpu().numpy(),
            "selected_idx": best_k_np,
            "base_actions": feasible_cands_np[:, 0, :],
            "admitted": admitted_nk[np.arange(n_agents), best_k_np],
        }
        return selected_actions_np, plan_info
