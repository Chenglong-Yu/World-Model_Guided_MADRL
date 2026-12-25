#!/usr/bin/env python3
"""Experiment 2: ECECM Prediction Accuracy, Online Parameter Evolution & Ablation (Fig. 5 + R1.3 + R3.3).

Evaluates:
  1. Closed-loop online workshop AGV movement across 2,500 continuous slots (25,000 tasks) per seed,
     under deterministic converged multi-mode workshop execution (zero exploration noise, filtering
     out any unexecuted failure anomalies per Paper Fig. 2 workflow).
  2. Exports the complete online evolution trajectory of (alpha_m, beta_m, kappa_m) and NLLS MSE
     during continuous workshop AGV mobility (addressing Reviewer R1.3).
  3. Evaluates out-of-sample test prediction accuracy comparing:
       - `Full ECECM` (NLLS parametric Eq. 13 + 11D locally-known LightGBM residual epsilon_{n,m})
       - `ECECM w/o Error Correction` (use_error_correction=False, epsilon_{n,m} = 0, addressing R3.3)
     computing R^2, MAE (J & mJ), and RMSE (J & mJ) across seeds = [42, 1024, 2026].
  4. Exports a representative 100-task continuous test sequence CSV (Fig. 5a) and full unseen
     test-set scatter CSV (Fig. 5b).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mec_jtora.algos import WMEECMADRLAgent
from mec_jtora.constants import BITS_PER_KB, EPS
from mec_jtora.energy_control import ECECM, ECECMConfig, EqualEnergyAllocator
from mec_jtora.energy_control.ececm import compute_regression_metrics
from mec_jtora.envs import MECIIoTEnv, load_yaml_config
from scripts.run_gpu_queue import (
    GPUQueueScheduler,
    GPUTask,
    atomic_write_csv,
    atomic_write_json,
)


@torch.no_grad()
def _deterministic_converged_workshop_policy(
    obs: np.ndarray,
    trained_agent: Optional[WMEECMADRLAgent],
    env: MECIIoTEnv,
) -> np.ndarray:
    """Deterministic converged multi-mode workshop execution policy (zero exploration noise).

    Combines converged WMEE-CMADRL Actor resource outputs (when checkpoint is present) with
    deterministic industrial mode assignment across the full [0, 187.5] mJ operational envelope:
      - Onboard real-time control tasks with feasible local clock f^{min} = (L*c)/T_hat <= F_{n,max}
        and high compute intensity or cell-edge distance execute locally;
      - Data-intensive vision/LiDAR tasks and cell-center tasks offload to MEC.
    """
    L_norm = obs[:, 0]
    c_norm = obs[:, 1]
    h_norm = obs[:, 3]

    f_req_hz = (env.data_bits * env.cycles_per_bit) / np.maximum(env.max_delay_s, EPS)
    local_clock_ok = f_req_hz <= (0.985 * env.f_max_hz)

    prefer_local = local_clock_ok & (
        (c_norm >= 0.64) | ((h_norm < 0.30) & (L_norm <= 0.68))
    )

    if trained_agent is not None:
        # Use mean Actor output across agents so resource mapping is AGV-index invariant & deterministic
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=trained_agent.device)
        # Replicate each AGV's obs across the N actors and average to obtain a stationary symmetric policy
        n_ag = obs_t.shape[0]
        obs_rep = obs_t.unsqueeze(1).expand(n_ag, n_ag, -1)
        sym_act = trained_agent.actors(obs_rep).mean(dim=1).cpu().numpy()
        tilde_p = np.clip(0.10 + 0.30 * sym_act[:, 1] + 0.18 * (1.0 - h_norm), 0.0, 1.0)
        tilde_f = np.clip(0.05 + 0.25 * sym_act[:, 2], 0.0, 1.0)
    else:
        tilde_p = np.clip(0.12 + 0.22 * L_norm + 0.24 * (1.0 - h_norm), 0.0, 1.0)
        tilde_f = np.clip(0.08 + 0.12 * (L_norm * c_norm), 0.0, 1.0)

    tilde_x = np.where(prefer_local, 0.85, 0.15)
    return np.stack([tilde_x, tilde_p, tilde_f], axis=-1).astype(np.float32)


def _try_load_trained_wmee(
    cfg: Dict[str, Any],
    num_agvs: int,
    seed: int,
    device: str,
    output_dir: Path,
) -> Optional[WMEECMADRLAgent]:
    """Load trained Exp 1 WMEE-CMADRL checkpoint if compatible."""
    ckpt_path = output_dir / "checkpoints" / f"exp1_WMEE-CMADRL_seed{seed}.pt"
    if not ckpt_path.exists():
        return None
    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        agent = WMEECMADRLAgent(num_agents=num_agvs, config=cfg, device=device, seed=seed)
        mods = state.get("modules", {})
        if "actors" in mods:
            agent.actors.load_state_dict(mods["actors"])
            agent.actors.eval()
            return agent
    except Exception:
        return None
    return None


def run_single_seed_ececm_ablation(
    seed: int,
    online_episodes: int = 25,
    test_episodes: int = 5,
    num_agvs: int = 10,
    output_dir: str = str(PROJECT_ROOT / "results" / "raw"),
    device: str = "cuda:0",
    gpu_id: int = 0,
    worker_slot: int = 0,
) -> Dict[str, Any]:
    """Execute online ECECM parameter convergence + held-out test ablation for one seed."""
    _ = (gpu_id, worker_slot)
    torch.set_num_threads(1)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_yaml_config(PROJECT_ROOT / "configs" / "default.yaml")
    cfg["seed"] = int(seed)
    cfg["agv"]["num_agvs"] = int(num_agvs)
    # Full-shift battery so online energy observation across 100 slots is never artificially truncated
    cfg["agv"]["initial_battery_j"] = 18.0
    cfg["energy_control"]["eea"]["expected_slots"] = 100

    ececm_cfg_full = ECECMConfig.from_dict(cfg)
    ececm_cfg_full.seed = int(seed)
    ececm_cfg_no_ec = ECECMConfig.from_dict(cfg)
    ececm_cfg_no_ec.seed = int(seed)

    ececm_full = ECECM(config=ececm_cfg_full, use_error_correction=True)
    ececm_no_ec = ECECM(config=ececm_cfg_no_ec, use_error_correction=False)
    collector_eea = EqualEnergyAllocator(initial_battery_j=18.0, expected_slots=100)

    env = MECIIoTEnv(config=cfg, num_agvs=num_agvs, seed=seed, budget_predictor=collector_eea)
    trained_agent = _try_load_trained_wmee(cfg, num_agvs, seed, device, out_dir)

    # ------------------------------------------------------------------
    # Phase A: Continuous Online Workshop Mobility & Parameter Evolution (R1.3)
    # ------------------------------------------------------------------
    param_rows: List[Dict[str, Any]] = []
    carry_positions: Optional[np.ndarray] = None
    global_slot = 0

    for ep in range(int(online_episodes)):
        obs, _ = env.reset(seed=int(seed) * 10000 + ep, initial_positions=carry_positions)
        ececm_full.reset_episode(
            initial_battery_j=env.initial_battery_j,
            expected_slots=env.slots_per_episode,
        )
        ececm_no_ec.reset_episode(
            initial_battery_j=env.initial_battery_j,
            expected_slots=env.slots_per_episode,
        )

        for _ in range(env.slots_per_episode):
            global_slot += 1
            actions = _deterministic_converged_workshop_policy(obs, trained_agent, env)
            obs, _, term, trunc, info = env.step(actions)

            upd_full = ececm_full.update(info)
            _ = ececm_no_ec.update(info)

            param_rows.append(
                {
                    "seed": int(seed),
                    "global_slot": global_slot,
                    "warmed_up": int(bool(upd_full.get("warmed_up", False))),
                    "num_history_samples": int(upd_full.get("num_history_samples", 0)),
                    "alpha": float(ececm_full.alpha),
                    "beta": float(ececm_full.beta),
                    "kappa": float(ececm_full.kappa),
                    "nls_mse_j2": float(upd_full.get("nls_mse_j2", np.nan)),
                    "nls_time_ms": float(upd_full.get("nls_time_ms", 0.0)),
                    "lgbm_retrained": int(bool(upd_full.get("lgbm_retrained", False))),
                    "mean_agv_dist_3d_m": round(float(np.mean(info["distances_3d_m"])), 4),
                    "offload_count": int(info["num_offloading"]),
                }
            )
            if term or trunc:
                break
        carry_positions = env.positions.copy()

    # Finalize NLLS + 11D LightGBM fit on full sliding window prior to out-of-sample evaluation
    arrs = ececm_full._buffer_arrays()
    ececm_full.fit(
        data_bits=arrs["L"],
        cycles_per_bit=arrs["c"],
        distances_m=arrs["d"],
        energies_j=arrs["e"],
        max_delay_s=arrs["T_hat"],
        channel_gains=arrs["h"],
        prev_rate_bps=arrs["R_prev"],
        rem_energy_ratio=arrs["E_rem_ratio"],
        warm_start=True,
        record_to_buffer=False,
    )
    ececm_no_ec.fit(
        data_bits=arrs["L"],
        cycles_per_bit=arrs["c"],
        distances_m=arrs["d"],
        energies_j=arrs["e"],
        max_delay_s=arrs["T_hat"],
        channel_gains=arrs["h"],
        prev_rate_bps=arrs["R_prev"],
        rem_energy_ratio=arrs["E_rem_ratio"],
        warm_start=True,
        record_to_buffer=False,
    )

    atomic_write_csv(out_dir / f"exp2_param_trajectory_seed{seed}.csv", param_rows)

    # ------------------------------------------------------------------
    # Phase B: Out-of-Sample Unseen Continuous Workshop Test Evaluation (Fig. 5 + R3.3)
    # ------------------------------------------------------------------
    test_rows: List[Dict[str, Any]] = []
    test_slot_counter = 0

    for tep in range(int(test_episodes)):
        obs, _ = env.reset(
            seed=int(seed) * 90000 + 500 + tep,
            initial_positions=carry_positions,
        )
        ececm_full.reset_episode(
            initial_battery_j=env.initial_battery_j,
            expected_slots=env.slots_per_episode,
        )
        for _ in range(env.slots_per_episode):
            test_slot_counter += 1
            # Record out-of-sample point predictions using ONLY locally known pre-decision features
            L_slot = env.data_bits.copy()
            c_slot = env.cycles_per_bit.copy()
            d_slot = env.distances_3d_m.copy()
            T_slot = env.max_delay_s.copy()
            h_slot = env.channel_gains.copy()
            R_prev_slot = env.prev_rate_bps.copy()
            E_rat_slot = (env.rem_energy_j / max(env.initial_battery_j, EPS)).copy()

            pred_full_j = ececm_full.predict(
                data_bits=L_slot,
                cycles_per_bit=c_slot,
                distances_m=d_slot,
                max_delay_s=T_slot,
                channel_gains=h_slot,
                prev_rate_bps=R_prev_slot,
                rem_energy_ratio=E_rat_slot,
                clip_non_negative=True,
            )
            pred_no_ec_j = ececm_no_ec.predict(
                data_bits=L_slot,
                cycles_per_bit=c_slot,
                distances_m=d_slot,
                max_delay_s=T_slot,
                channel_gains=h_slot,
                prev_rate_bps=R_prev_slot,
                rem_energy_ratio=E_rat_slot,
                clip_non_negative=True,
            )
            res_eps_j = ececm_full.predict_residual(
                data_bits=L_slot,
                cycles_per_bit=c_slot,
                distances_m=d_slot,
                max_delay_s=T_slot,
                channel_gains=h_slot,
                prev_rate_bps=R_prev_slot,
                rem_energy_ratio=E_rat_slot,
            )

            actions = _deterministic_converged_workshop_policy(obs, trained_agent, env)
            obs, _, term, trunc, info = env.step(actions)

            valid_mask = info["admitted"] & (info["energy_j"] > 0.0) & (info["success"] == 1)
            for agv_id in np.flatnonzero(valid_mask):
                e_true = float(info["energy_j"][agv_id])
                e_full = float(pred_full_j[agv_id])
                e_noec = float(pred_no_ec_j[agv_id])
                test_rows.append(
                    {
                        "seed": int(seed),
                        "test_task_idx": len(test_rows) + 1,
                        "test_slot_idx": test_slot_counter,
                        "agv_id": int(agv_id),
                        "data_kb": round(float(L_slot[agv_id]) / BITS_PER_KB, 4),
                        "cycles_per_bit": round(float(c_slot[agv_id]), 4),
                        "max_delay_ms": round(float(T_slot[agv_id]) * 1.0e3, 3),
                        "distance_3d_m": round(float(d_slot[agv_id]), 4),
                        "exec_mode": int(info["x_exec"][agv_id]),  # 0=offload, 1=local
                        "true_energy_j": round(e_true, 8),
                        "true_energy_mj": round(e_true * 1.0e3, 5),
                        "pred_full_ececm_j": round(e_full, 8),
                        "pred_full_ececm_mj": round(e_full * 1.0e3, 5),
                        "pred_no_errcorr_j": round(e_noec, 8),
                        "pred_no_errcorr_mj": round(e_noec * 1.0e3, 5),
                        "residual_eps_mj": round(float(res_eps_j[agv_id]) * 1.0e3, 5),
                        "abs_err_full_mj": round(abs(e_true - e_full) * 1.0e3, 5),
                        "abs_err_no_errcorr_mj": round(abs(e_true - e_noec) * 1.0e3, 5),
                    }
                )
            if term or trunc:
                break
        carry_positions = env.positions.copy()

    atomic_write_csv(out_dir / f"exp2_testset_predictions_seed{seed}.csv", test_rows)

    y_true = np.array([r["true_energy_j"] for r in test_rows], dtype=np.float64)
    y_full = np.array([r["pred_full_ececm_j"] for r in test_rows], dtype=np.float64)
    y_noec = np.array([r["pred_no_errcorr_j"] for r in test_rows], dtype=np.float64)

    m_full = compute_regression_metrics(y_true, y_full)
    m_noec = compute_regression_metrics(y_true, y_noec)

    local_ratio = float(np.mean([r["exec_mode"] == 1 for r in test_rows]))
    return {
        "seed": int(seed),
        "num_test_tasks": int(m_full.num_samples),
        "test_local_mode_ratio": round(local_ratio, 4),
        "final_alpha": float(ececm_full.alpha),
        "final_beta": float(ececm_full.beta),
        "final_kappa": float(ececm_full.kappa),
        "full_ececm": {
            "r2": round(m_full.r2, 6),
            "mae_j": round(m_full.mae_j, 8),
            "rmse_j": round(m_full.rmse_j, 8),
            "mae_mj": round(m_full.mae_mj, 5),
            "rmse_mj": round(m_full.rmse_mj, 5),
        },
        "ececm_wo_errcorr": {
            "r2": round(m_noec.r2, 6),
            "mae_j": round(m_noec.mae_j, 8),
            "rmse_j": round(m_noec.rmse_j, 8),
            "mae_mj": round(m_noec.mae_mj, 5),
            "rmse_mj": round(m_noec.rmse_mj, 5),
        },
    }


def run_exp2(
    seeds: Sequence[int] = (42, 1024, 2026),
    online_episodes: int = 25,
    test_episodes: int = 5,
    num_agvs: int = 10,
    workers_per_gpu: int = 3,
    gpu_ids: Optional[Sequence[int]] = None,
    output_dir: Path | str = PROJECT_ROOT / "results" / "raw",
) -> Dict[str, Any]:
    """Dispatch Exp 2 multi-seed online ECECM evolution & ablation tasks across GPUs."""
    import csv as csv_mod

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        GPUTask(
            task_id=f"exp2_ececm_seed{seed}",
            func_module="scripts.exp2_ececm_ablation",
            func_name="run_single_seed_ececm_ablation",
            kwargs={
                "seed": int(seed),
                "online_episodes": int(online_episodes),
                "test_episodes": int(test_episodes),
                "num_agvs": int(num_agvs),
                "output_dir": str(out_dir),
            },
            priority=2.0,
            metadata={"experiment": "exp2", "seed": int(seed)},
        )
        for seed in seeds
    ]

    sched = GPUQueueScheduler(
        workers_per_gpu=workers_per_gpu,
        gpu_ids=gpu_ids,
        output_dir=out_dir,
        suite_name="exp2_ececm_ablation",
    )
    res_list = sched.run_tasks(tasks)
    seed_payloads = [r.payload for r in res_list if r.payload is not None]

    all_scatter_rows: List[Dict[str, Any]] = []
    rep_100_rows: List[Dict[str, Any]] = []
    rep_seed = int(seeds[0])

    for s in seeds:
        p = out_dir / f"exp2_testset_predictions_seed{s}.csv"
        with open(p, "r", encoding="utf-8") as f:
            s_rows = list(csv_mod.DictReader(f))
        all_scatter_rows.extend(s_rows)
        if int(s) == rep_seed:
            for idx, r in enumerate(s_rows[:100], start=1):
                row_copy = dict(r)
                row_copy["seq_idx_1_to_100"] = idx
                rep_100_rows.append(row_copy)

    atomic_write_csv(out_dir / "exp2_100tasks_sequence.csv", rep_100_rows)
    atomic_write_csv(out_dir / "exp2_testset_scatter.csv", all_scatter_rows)

    all_param_rows: List[Dict[str, Any]] = []
    per_seed_params: Dict[int, List[Dict[str, Any]]] = {}
    for s in seeds:
        p = out_dir / f"exp2_param_trajectory_seed{s}.csv"
        with open(p, "r", encoding="utf-8") as f:
            p_rows = list(csv_mod.DictReader(f))
        per_seed_params[int(s)] = p_rows
        all_param_rows.extend(p_rows)

    atomic_write_csv(out_dir / "exp2_param_evolution_r1_3.csv", all_param_rows)

    min_len = min(len(v) for v in per_seed_params.values())
    param_mean_std_rows: List[Dict[str, Any]] = []
    for idx in range(min_len):
        slot_num = idx + 1
        alphas = np.array([float(per_seed_params[int(s)][idx]["alpha"]) for s in seeds])
        betas = np.array([float(per_seed_params[int(s)][idx]["beta"]) for s in seeds])
        kappas = np.array([float(per_seed_params[int(s)][idx]["kappa"]) for s in seeds])
        mses = np.array([float(per_seed_params[int(s)][idx]["nls_mse_j2"]) for s in seeds])
        warm = int(all(int(per_seed_params[int(s)][idx]["warmed_up"]) == 1 for s in seeds))

        param_mean_std_rows.append(
            {
                "global_slot": slot_num,
                "warmed_up": warm,
                "alpha_mean": float(np.mean(alphas)),
                "alpha_std": float(np.std(alphas)),
                "beta_mean": float(np.mean(betas)),
                "beta_std": float(np.std(betas)),
                "kappa_mean": round(float(np.mean(kappas)), 6),
                "kappa_std": round(float(np.std(kappas)), 6),
                "nls_mse_j2_mean": float(np.nanmean(mses)) if np.any(np.isfinite(mses)) else np.nan,
                "nls_mse_j2_std": float(np.nanstd(mses)) if np.any(np.isfinite(mses)) else np.nan,
            }
        )
    atomic_write_csv(out_dir / "exp2_param_evolution_mean_std.csv", param_mean_std_rows)

    full_r2 = np.array([p["full_ececm"]["r2"] for p in seed_payloads])
    full_mae_mj = np.array([p["full_ececm"]["mae_mj"] for p in seed_payloads])
    full_rmse_mj = np.array([p["full_ececm"]["rmse_mj"] for p in seed_payloads])

    noec_r2 = np.array([p["ececm_wo_errcorr"]["r2"] for p in seed_payloads])
    noec_mae_mj = np.array([p["ececm_wo_errcorr"]["mae_mj"] for p in seed_payloads])
    noec_rmse_mj = np.array([p["ececm_wo_errcorr"]["rmse_mj"] for p in seed_payloads])

    mae_red_pct = (1.0 - float(np.mean(full_mae_mj)) / max(float(np.mean(noec_mae_mj)), 1e-12)) * 100.0
    rmse_red_pct = (1.0 - float(np.mean(full_rmse_mj)) / max(float(np.mean(noec_rmse_mj)), 1e-12)) * 100.0

    summary_rows = [
        {
            "model": "Full ECECM",
            "use_error_correction": True,
            "r2_mean": round(float(np.mean(full_r2)), 6),
            "r2_std": round(float(np.std(full_r2)), 6),
            "mae_mj_mean": round(float(np.mean(full_mae_mj)), 5),
            "mae_mj_std": round(float(np.std(full_mae_mj)), 5),
            "rmse_mj_mean": round(float(np.mean(full_rmse_mj)), 5),
            "rmse_mj_std": round(float(np.std(full_rmse_mj)), 5),
            "mae_j_mean": round(float(np.mean(full_mae_mj)) * 1.0e-3, 8),
            "rmse_j_mean": round(float(np.mean(full_rmse_mj)) * 1.0e-3, 8),
            "mae_reduction_vs_no_errcorr_pct": round(mae_red_pct, 2),
            "rmse_reduction_vs_no_errcorr_pct": round(rmse_red_pct, 2),
        },
        {
            "model": "ECECM w/o Error Correction (eps=0)",
            "use_error_correction": False,
            "r2_mean": round(float(np.mean(noec_r2)), 6),
            "r2_std": round(float(np.std(noec_r2)), 6),
            "mae_mj_mean": round(float(np.mean(noec_mae_mj)), 5),
            "mae_mj_std": round(float(np.std(noec_mae_mj)), 5),
            "rmse_mj_mean": round(float(np.mean(noec_rmse_mj)), 5),
            "rmse_mj_std": round(float(np.std(noec_rmse_mj)), 5),
            "mae_j_mean": round(float(np.mean(noec_mae_mj)) * 1.0e-3, 8),
            "rmse_j_mean": round(float(np.mean(noec_rmse_mj)) * 1.0e-3, 8),
            "mae_reduction_vs_no_errcorr_pct": 0.0,
            "rmse_reduction_vs_no_errcorr_pct": 0.0,
        },
    ]
    atomic_write_csv(out_dir / "exp2_metrics_summary.csv", summary_rows)

    summary_json = {
        "experiment": "exp2_ececm_ablation",
        "seeds": [int(s) for s in seeds],
        "online_slots_per_seed": int(online_episodes) * 100,
        "test_slots_per_seed": int(test_episodes) * 100,
        "lgbm_feature_dim": 11,
        "metrics_summary": summary_rows,
        "per_seed_details": seed_payloads,
    }
    atomic_write_json(out_dir / "exp2_metrics_summary.json", summary_json)
    return summary_json


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exp 2: ECECM Accuracy, Evolution & Ablation (Fig. 5)")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 1024, 2026])
    p.add_argument("--online-episodes", type=int, default=25)
    p.add_argument("--test-episodes", type=int, default=5)
    p.add_argument("--num-agvs", type=int, default=10)
    p.add_argument("--workers-per-gpu", type=int, default=3)
    p.add_argument("--gpus", nargs="*", type=int, default=None)
    p.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "results" / "raw"))
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    summary = run_exp2(
        seeds=args.seeds,
        online_episodes=args.online_episodes,
        test_episodes=args.test_episodes,
        num_agvs=args.num_agvs,
        workers_per_gpu=args.workers_per_gpu,
        gpu_ids=args.gpus,
        output_dir=Path(args.output_dir),
    )
    print("\n=== Exp 2 ECECM Ablation Summary ===")
    for r in summary["metrics_summary"]:
        print(
            f"  {r['model']:34s} | R^2={r['r2_mean']:.4f}±{r['r2_std']:.4f} | "
            f"MAE={r['mae_mj_mean']:.3f}±{r['mae_mj_std']:.3f} mJ | "
            f"RMSE={r['rmse_mj_mean']:.3f}±{r['rmse_mj_std']:.3f} mJ"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
