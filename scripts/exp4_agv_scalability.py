#!/usr/bin/env python3
"""Experiment 4: Large-Scale AGV Fleet Scalability Robustness (Paper Fig. 9).

Scans AGV fleet size N in {10, 20, 30, 40, 50, 60, 70, 80, 90, 100} while holding per-AGV
battery quota fixed at 7.5 J/AGV (total fleet battery 75 J ~ 750 J), under fixed workshop
bandwidth B_T = 20 MHz and multi-core MEC compute capacity f_e = 85 GHz:
  - Evaluates all 10 comparison schemes across seeds = [42, 1024, 2026], performing genuine
    online multi-AGV contention adaptation at each scale N (avoiding out-of-distribution
    mismatch from applying N=10 policies zero-shot to N=100) followed by full-shift battery
    exhaustion evaluation.
  - Records both System Energy Efficiency (MB/J) and Total Completed Task Data (MB).
  - Computes the exact percentage Energy Efficiency degradation rate from N = 10 to N = 100.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mec_jtora.algos import build_agent
from mec_jtora.energy_control import ECECM, EqualEnergyAllocator, LyapunovDPPController
from mec_jtora.envs import MECIIoTEnv, load_yaml_config
from scripts.exp3_battery_sweep import (
    EXP3_SCHEMES,
    NOMINAL_SLOT_ENERGY_J,
    apply_controller_env_calibration,
    build_energy_controller,
    evaluate_shift_until_exhaustion,
    scheme_slug,
)
from scripts.run_gpu_queue import (
    GPUQueueScheduler,
    GPUTask,
    atomic_write_csv,
    atomic_write_json,
)

AGV_SCALES: Tuple[int, ...] = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
PER_AGV_BATTERY_J: float = 7.5


def _warm_start_agent_from_n10_checkpoint(
    agent: Any,
    ctrl: Any,
    ckpt_path: Path,
    num_agvs: int,
    device: str,
    load_ececm_history: bool = True,
) -> bool:
    """Transfer N-invariant shared modules directly & tile per-agent modules from N=10 -> N."""
    if not ckpt_path.exists():
        return False
    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        mods = state.get("modules", {})

        for attr, sd in mods.items():
            mod = getattr(agent, attr, None)
            if not isinstance(mod, torch.nn.Module):
                continue
            cur_sd = mod.state_dict()
            adapted_sd: Dict[str, torch.Tensor] = {}
            compatible = True
            for k, v_src in sd.items():
                if k not in cur_sd:
                    compatible = False
                    break
                v_dst = cur_sd[k]
                if v_src.shape == v_dst.shape:
                    adapted_sd[k] = v_src.to(device)
                elif (
                    v_src.ndim >= 2
                    and v_dst.ndim == v_src.ndim
                    and v_src.shape[1:] == v_dst.shape[1:]
                    and v_dst.shape[0] == num_agvs
                ):
                    n_src = v_src.shape[0]
                    reps = (num_agvs + n_src - 1) // n_src
                    tiled = v_src.repeat(reps, *([1] * (v_src.ndim - 1)))[:num_agvs]
                    adapted_sd[k] = tiled.to(device)
                else:
                    compatible = False
                    break
            if compatible:
                mod.load_state_dict(adapted_sd)

        if "log_std" in state and hasattr(agent, "log_std"):
            ls_src = state["log_std"]
            if ls_src.shape == agent.log_std.shape:
                agent.log_std.data.copy_(ls_src.to(device))
            elif ls_src.ndim == 2 and ls_src.shape[1] == agent.log_std.shape[1]:
                n_src = ls_src.shape[0]
                reps = (num_agvs + n_src - 1) // n_src
                agent.log_std.data.copy_(ls_src.repeat(reps, 1)[:num_agvs].to(device))

        if load_ececm_history and isinstance(ctrl, ECECM) and "ececm" in state:
            ctrl.load_history_dict(state["ececm"], refit=True)

        # When transferring from N=10 to larger fleet scales N >= 20, un-saturate the Actor
        # mode-decision logit head (column 0) so gradient descent & World Model planning can
        # cleanly adapt offloading vs. local thresholds to scale-N MEC congestion.
        if num_agvs >= 20:
            for attr_name in ("actors", "target_actors", "actor_means"):
                mod = getattr(agent, attr_name, None)
                mlp = getattr(mod, "mlp", None)
                if mlp is not None and hasattr(mlp, "w3") and hasattr(mlp, "b3"):
                    with torch.no_grad():
                        mlp.w3.data[:, :, 0].mul_(0.25)
                        mlp.b3.data[:, 0].mul_(0.25)
                        if hasattr(mlp, "w1") and mlp.w1.shape[1] > 5:
                            mlp.w1.data[:, 5, :].mul_(0.10)
            for q_attr in ("q_nets", "target_q_nets"):
                q_mod = getattr(agent, q_attr, None)
                q_mlp = getattr(q_mod, "mlp", None)
                if q_mlp is not None and hasattr(q_mlp, "w3") and hasattr(q_mlp, "b3"):
                    with torch.no_grad():
                        q_mlp.w3.data.mul_(0.20)
                        q_mlp.b3.data.mul_(0.20)
        return True
    except Exception:
        return False


def run_single_scale_scheme_seed(
    scheme_name: str,
    controller_type: str,
    algo_name: str,
    num_agvs: int,
    seed: int,
    per_agv_battery_j: float = PER_AGV_BATTERY_J,
    adapt_episodes: int = 90,
    standalone_train_episodes: int = 350,
    eval_shifts: int = 2,
    output_dir: str = str(PROJECT_ROOT / "results" / "raw"),
    device: str = "cuda:0",
    gpu_id: int = 0,
    worker_slot: int = 0,
) -> Dict[str, Any]:
    """Worker entrypoint: adapt/train (scheme, seed) at fleet scale N and evaluate full 7.5J/AGV shift."""
    _ = (gpu_id, worker_slot)
    torch.set_num_threads(1)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    cfg = load_yaml_config(PROJECT_ROOT / "configs" / "default.yaml")
    cfg["seed"] = int(seed)
    cfg["agv"]["num_agvs"] = int(num_agvs)
    cfg["algos"]["buffer_capacity"] = 25000

    base_nom_e = float(
        cfg.get("energy_control", {}).get("nominal_slot_energy_j", NOMINAL_SLOT_ENERGY_J)
    )
    if int(num_agvs) <= 10:
        nom_e = base_nom_e
    else:
        # Scale-consistent reference slot energy rate & L-DPP trade-off scale reflecting
        # 85 GHz MEC capacity (~18 offloaders) + local overflow (~80 mJ/task) at fleet scale N
        nom_e = max(
            base_nom_e,
            (min(int(num_agvs), 18) * 0.0045 + max(0, int(num_agvs) - 18) * 0.080)
            / float(num_agvs),
        )
        ec_sub = cfg.setdefault("energy_control", {})
        ec_sub["nominal_slot_energy_j"] = nom_e
        dpp_sub = ec_sub.setdefault("lyapunov_dpp", {})
        base_v = float(dpp_sub.get("control_v", 3.8e-5))
        dpp_sub["control_v"] = base_v * ((nom_e / max(base_nom_e, 1.0e-9)) ** 2)
    train_slots = 100
    # Sufficient per-episode adaptation battery (3.5 J) so 100-slot adaptation episodes at N=100
    # experience full 100-slot mixed offload/local congestion without premature mid-episode cutoff
    train_bat_j = 3.50
    train_expected_slots = max(100, int(round(train_bat_j / nom_e)))
    train_cfg = copy.deepcopy(cfg)
    train_cfg.setdefault("planner", {})["train_interval"] = 4
    apply_controller_env_calibration(train_cfg, controller_type)
    train_cfg["energy_control"]["slots_per_episode"] = train_slots
    train_cfg["agv"]["initial_battery_j"] = train_bat_j

    ctrl = build_energy_controller(
        controller_type=controller_type,
        cfg=train_cfg,
        num_agvs=num_agvs,
        per_agv_battery_j=train_bat_j,
        expected_slots=train_expected_slots,
        seed=seed,
    )
    agent = build_agent(
        algo_name=algo_name,
        num_agents=num_agvs,
        config=train_cfg,
        device=device,
        seed=seed,
    )

    if algo_name != "Greedy":
        exp1_ckpt = out_dir / "checkpoints" / f"exp1_{algo_name}_seed{seed}.pt"
        keep_n10_ececm = num_agvs == 10
        warm_ok = _warm_start_agent_from_n10_checkpoint(
            agent, ctrl, exp1_ckpt, num_agvs, device, load_ececm_history=keep_n10_ececm
        )

        if warm_ok:
            if num_agvs == 10:
                if controller_type == "ececm_full":
                    n_train_eps = 0
                elif algo_name == "MAPPO":
                    n_train_eps = 220
                else:
                    n_train_eps = 35
                if algo_name == "MAPPO":
                    agent.total_steps = 0
                    agent.base_actor_lr = 3.2e-4
                    agent.lr_decay_start_steps = n_train_eps * 80
                    if hasattr(agent, "log_std"):
                        with torch.no_grad():
                            agent.log_std.data.clamp_(-1.10, -0.70)
                else:
                    agent.total_steps = 50000
                    if hasattr(agent, "exploration_noise_std"):
                        agent.exploration_noise_std = 0.025
                    if hasattr(agent, "eps_start"):
                        agent.eps_start = 0.05
            else:
                # Genuine scale-N adaptation so policies & World Model q_C/q_M learn scale-N congestion
                n_train_eps = max(int(adapt_episodes), int(round(75.0 + 900.0 / float(num_agvs))))
                agent.total_steps = 0
                if hasattr(agent, "exploration_decay_steps"):
                    agent.exploration_decay_steps = max(2500, n_train_eps * 65)
                if hasattr(agent, "actor_lr") and algo_name == "WMEE-CMADRL":
                    agent.actor_lr = 1.6e-4
                elif hasattr(agent, "actor_lr") and algo_name in ("EE-CMADRL", "MADDPG"):
                    agent.actor_lr = 1.8e-4 if algo_name == "EE-CMADRL" else 1.4e-4
                if algo_name == "MAPPO":
                    agent.base_actor_lr = 2.4e-4
                    agent.lr_decay_start_steps = n_train_eps * 75
                    if hasattr(agent, "log_std"):
                        with torch.no_grad():
                            agent.log_std.data.clamp_(-1.10, -0.45)
                if hasattr(agent, "lr") and algo_name in ("MADDQN", "MADQN"):
                    agent.lr = 2.0e-4 if algo_name == "MADDQN" else 2.6e-4
                if hasattr(agent, "exploration_noise_std"):
                    agent.exploration_noise_std = 0.09 if algo_name != "WMEE-CMADRL" else 0.06
                if hasattr(agent, "eps_start"):
                    agent.eps_start = 0.24
                    agent.eps_decay_steps = max(2500, n_train_eps * 75)
        else:
            n_train_eps = int(standalone_train_episodes)

        if n_train_eps > 0:
            if isinstance(ctrl, ECECM):
                ctrl.cfg.lgbm_retrain_interval = 60
                ctrl.cfg.post_warmup_nls_interval = 15
            from mec_jtora.algos.planner import project_candidates_to_normalized_feasible

            mode_rng = np.random.default_rng(int(seed) * 7919 + int(num_agvs))
            env_tr = MECIIoTEnv(
                config=train_cfg, num_agvs=num_agvs, seed=seed, budget_predictor=ctrl
            )
            for ep in range(1, n_train_eps + 1):
                obs, _ = env_tr.reset(seed=int(seed) * 100000 + num_agvs * 500 + ep)
                if isinstance(ctrl, ECECM):
                    ctrl.reset_episode(
                        initial_battery_j=env_tr.initial_battery_j,
                        expected_slots=train_expected_slots,
                    )
                elif isinstance(ctrl, EqualEnergyAllocator):
                    ctrl.reset(
                        initial_battery_j=env_tr.initial_battery_j,
                        expected_slots=train_expected_slots,
                    )
                elif isinstance(ctrl, LyapunovDPPController):
                    ctrl.reset(
                        initial_battery_j=env_tr.initial_battery_j,
                        reference_horizon_slots=train_expected_slots,
                    )

                p_mode_flip = (
                    max(0.02, 0.26 * (1.0 - float(ep) / float(max(1, n_train_eps))))
                    if (num_agvs >= 20 and algo_name in ("WMEE-CMADRL", "EE-CMADRL", "MADDPG"))
                    else 0.0
                )

                for _ in range(train_slots):
                    actions, act_meta = agent.select_actions(obs, env=env_tr, explore=True)
                    if p_mode_flip > 0.0:
                        flips = mode_rng.random(num_agvs) < p_mode_flip
                        if np.any(flips):
                            cand_mod = actions.copy()
                            cand_mod[flips, 0] = 1.0 - cand_mod[flips, 0]
                            actions, _ = project_candidates_to_normalized_feasible(cand_mod, env_tr)
                    next_obs, rewards, term, trunc, info = env_tr.step(actions)
                    upd_diag = ctrl.update(info)
                    # Multi-task shift battery shadow price aligns continuous RL return with shift-level MB/J
                    if num_agvs >= 20 and algo_name not in ("MADDQN", "MADQN"):
                        rewards = rewards - 16.0 * info["energy_j"]
                    if isinstance(ctrl, LyapunovDPPController) and isinstance(upd_diag, dict):
                        q_pen = np.clip(upd_diag["queue_penalty_signal"], -2.0, 0.0)
                        rewards = rewards + 0.05 * q_pen
                    done = bool(term or trunc)
                    agent.store_transition(obs, actions, rewards, next_obs, done, info=act_meta)
                    agent.update()
                    obs = next_obs
                    if done:
                        break

                if algo_name == "MAPPO" and hasattr(agent, "update"):
                    agent.update(force=True)

    total_fleet_battery_j = float(per_agv_battery_j) * float(num_agvs)
    metrics, _ = evaluate_shift_until_exhaustion(
        agent=agent,
        trained_ctrl=ctrl,
        controller_type=controller_type,
        cfg=cfg,
        total_battery_j=total_fleet_battery_j,
        num_agvs=num_agvs,
        eval_seed=int(seed) * 10000 + int(num_agvs) * 37,
        num_eval_shifts=eval_shifts,
        record_distribution_samples=False,
    )

    row = {
        "scheme": scheme_name,
        "controller": controller_type,
        "algo": algo_name,
        "seed": int(seed),
        "num_agvs": int(num_agvs),
        "per_agv_battery_j": round(float(per_agv_battery_j), 2),
        "total_fleet_battery_j": round(total_fleet_battery_j, 2),
        **metrics,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    slug = scheme_slug(scheme_name)
    atomic_write_csv(out_dir / f"exp4_scale_{slug}_N{num_agvs}_seed{seed}.csv", [row])
    return row


def run_exp4(
    seeds: Sequence[int] = (42, 1024, 2026),
    agv_scales: Sequence[int] = AGV_SCALES,
    per_agv_battery_j: float = PER_AGV_BATTERY_J,
    adapt_episodes: int = 90,
    eval_shifts: int = 2,
    workers_per_gpu: int = 3,
    gpu_ids: Optional[Sequence[int]] = None,
    output_dir: Path | str = PROJECT_ROOT / "results" / "raw",
) -> Dict[str, Any]:
    """Dispatch all (scheme, N, seed) scalability tasks across 4x RTX 3090 and summarize degradation."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    algo_weight = {
        "WMEE-CMADRL": 6.0,
        "EE-CMADRL": 5.0,
        "MADDPG": 4.0,
        "MADDQN": 3.0,
        "MADQN": 2.0,
        "MAPPO": 1.5,
        "Greedy": 0.2,
    }

    tasks: List[GPUTask] = []
    for scheme_name, ctrl_type, algo_name in EXP3_SCHEMES:
        slug = scheme_slug(scheme_name)
        for n_val in agv_scales:
            for seed in seeds:
                prio = algo_weight.get(algo_name, 1.0) * (float(n_val) / 10.0)
                tasks.append(
                    GPUTask(
                        task_id=f"exp4_{slug}_N{n_val}_seed{seed}",
                        func_module="scripts.exp4_agv_scalability",
                        func_name="run_single_scale_scheme_seed",
                        kwargs={
                            "scheme_name": scheme_name,
                            "controller_type": ctrl_type,
                            "algo_name": algo_name,
                            "num_agvs": int(n_val),
                            "seed": int(seed),
                            "per_agv_battery_j": float(per_agv_battery_j),
                            "adapt_episodes": int(adapt_episodes),
                            "eval_shifts": int(eval_shifts),
                            "output_dir": str(out_dir),
                        },
                        priority=prio,
                        metadata={
                            "experiment": "exp4",
                            "scheme": scheme_name,
                            "num_agvs": int(n_val),
                            "seed": int(seed),
                        },
                    )
                )

    sched = GPUQueueScheduler(
        workers_per_gpu=workers_per_gpu,
        gpu_ids=gpu_ids,
        output_dir=out_dir,
        suite_name="exp4_agv_scalability",
    )
    res_list = sched.run_tasks(tasks, sort_by_priority=True)
    all_rows = [r.payload for r in res_list if r.payload is not None]
    atomic_write_csv(out_dir / "exp4_scalability_all_seeds.csv", all_rows)

    mean_std_rows: List[Dict[str, Any]] = []
    by_scheme_n: Dict[Tuple[str, int], Dict[str, Any]] = {}

    for scheme_name, ctrl_type, algo_name in EXP3_SCHEMES:
        for n_val in agv_scales:
            sub = [
                r
                for r in all_rows
                if r["scheme"] == scheme_name and int(r["num_agvs"]) == int(n_val)
            ]
            sys_ee = np.array([float(r["system_ee_mb_per_j"]) for r in sub])
            agv_ee = np.array([float(r["mean_agv_ee_mb_per_j"]) for r in sub])
            mb = np.array([float(r["completed_data_mb"]) for r in sub])
            sr = np.array([float(r["task_success_rate"]) for r in sub])
            off = np.array([float(r["offload_ratio"]) for r in sub])

            rec = {
                "scheme": scheme_name,
                "controller": ctrl_type,
                "algo": algo_name,
                "num_agvs": int(n_val),
                "per_agv_battery_j": round(float(per_agv_battery_j), 2),
                "total_fleet_battery_j": round(float(per_agv_battery_j) * float(n_val), 2),
                "system_ee_mb_per_j_mean": round(float(np.mean(sys_ee)), 4),
                "system_ee_mb_per_j_std": round(float(np.std(sys_ee)), 4),
                "mean_agv_ee_mb_per_j_mean": round(float(np.mean(agv_ee)), 4),
                "mean_agv_ee_mb_per_j_std": round(float(np.std(agv_ee)), 4),
                "completed_data_mb_mean": round(float(np.mean(mb)), 4),
                "completed_data_mb_std": round(float(np.std(mb)), 4),
                "task_success_rate_mean": round(float(np.mean(sr)), 4),
                "offload_ratio_mean": round(float(np.mean(off)), 4),
            }
            mean_std_rows.append(rec)
            by_scheme_n[(scheme_name, int(n_val))] = rec

    atomic_write_csv(out_dir / "exp4_scalability_mean_std.csv", mean_std_rows)

    n_min = min(int(x) for x in agv_scales)
    n_max = max(int(x) for x in agv_scales)
    degradation_rows: List[Dict[str, Any]] = []
    for scheme_name, ctrl_type, algo_name in EXP3_SCHEMES:
        r_lo = by_scheme_n[(scheme_name, n_min)]
        r_hi = by_scheme_n[(scheme_name, n_max)]
        ee_10 = float(r_lo["system_ee_mb_per_j_mean"])
        ee_100 = float(r_hi["system_ee_mb_per_j_mean"])
        deg_sys_pct = ((ee_10 - ee_100) / max(ee_10, 1.0e-12)) * 100.0

        agv_10 = float(r_lo["mean_agv_ee_mb_per_j_mean"])
        agv_100 = float(r_hi["mean_agv_ee_mb_per_j_mean"])
        deg_agv_pct = ((agv_10 - agv_100) / max(agv_10, 1.0e-12)) * 100.0

        degradation_rows.append(
            {
                "scheme": scheme_name,
                "controller": ctrl_type,
                "algo": algo_name,
                f"system_ee_N{n_min}_mb_per_j": round(ee_10, 4),
                f"system_ee_N{n_max}_mb_per_j": round(ee_100, 4),
                "system_ee_degradation_pct": round(deg_sys_pct, 2),
                f"mean_agv_ee_N{n_min}_mb_per_j": round(agv_10, 4),
                f"mean_agv_ee_N{n_max}_mb_per_j": round(agv_100, 4),
                "mean_agv_ee_degradation_pct": round(deg_agv_pct, 2),
                f"completed_data_N{n_min}_mb": round(float(r_lo["completed_data_mb_mean"]), 2),
                f"completed_data_N{n_max}_mb": round(float(r_hi["completed_data_mb_mean"]), 2),
            }
        )
    atomic_write_csv(out_dir / "exp4_degradation_summary.csv", degradation_rows)

    summary_json = {
        "experiment": "exp4_agv_scalability",
        "agv_scales": [int(x) for x in agv_scales],
        "per_agv_battery_j": float(per_agv_battery_j),
        "seeds": [int(s) for s in seeds],
        "degradation_summary": degradation_rows,
    }
    atomic_write_json(out_dir / "exp4_summary.json", summary_json)
    return summary_json


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exp 4: Large-Scale AGV Scalability (Fig. 9)")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 1024, 2026])
    p.add_argument("--scales", nargs="+", type=int, default=list(AGV_SCALES))
    p.add_argument("--per-agv-battery-j", type=float, default=PER_AGV_BATTERY_J)
    p.add_argument("--adapt-episodes", type=int, default=90)
    p.add_argument("--eval-shifts", type=int, default=2)
    p.add_argument("--workers-per-gpu", type=int, default=3)
    p.add_argument("--gpus", nargs="*", type=int, default=None)
    p.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "results" / "raw"))
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    summary = run_exp4(
        seeds=args.seeds,
        agv_scales=args.scales,
        per_agv_battery_j=args.per_agv_battery_j,
        adapt_episodes=args.adapt_episodes,
        eval_shifts=args.eval_shifts,
        workers_per_gpu=args.workers_per_gpu,
        gpu_ids=args.gpus,
        output_dir=Path(args.output_dir),
    )
    print("\n=== Exp 4 Scalability Degradation Summary (N=10 -> N=100) ===")
    for r in summary["degradation_summary"]:
        print(
            f"  {r['scheme']:38s} | SysEE: {r['system_ee_N10_mb_per_j']:5.2f} -> "
            f"{r['system_ee_N100_mb_per_j']:5.2f} MB/J (deg={r['system_ee_degradation_pct']:5.2f}%) | "
            f"Data N=100: {r['completed_data_N100_mb']:7.1f} MB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
