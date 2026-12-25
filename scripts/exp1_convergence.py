#!/usr/bin/env python3
"""Experiment 1: MARL Algorithm Convergence Comparison (Paper Fig. 4).

Scenario:
  - N = 10 AGVs, 2000 training episodes (M = 100 slots/episode), coupled with MEC-JTORA (Full ECECM).
  - Trains 6 MARL algorithms (`WMEE-CMADRL`, `EE-CMADRL`, `MADDPG`, `MAPPO`, `MADDQN`, `MADQN`)
    across 3 independent random seeds (`seeds = [42, 1024, 2026]`) concurrently on 4x RTX 3090.
  - Records per-episode Return, System Energy Efficiency (MB/J), Mean AGV Energy Efficiency (MB/J),
    Task Completion Rate, Completed Task Data (MB), and Total Energy Consumed (J).
  - Objectively detects each algorithm's Sustained Settling Time convergence episode via
    `mec_jtora.utils.metrics.detect_convergence_episode` ([0.95 * R_final, 1.05 * R_final] band).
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
from mec_jtora.energy_control import ECECM, ECECMConfig
from mec_jtora.envs import MECIIoTEnv, load_yaml_config
from mec_jtora.utils.metrics import detect_convergence_episode
from scripts.run_gpu_queue import (
    GPUQueueScheduler,
    GPUTask,
    atomic_write_csv,
    atomic_write_json,
)

EXP1_ALGOS: Tuple[str, ...] = (
    "WMEE-CMADRL",
    "EE-CMADRL",
    "MADDPG",
    "MAPPO",
    "MADDQN",
    "MADQN",
)

ALGO_PRIORITY_WEIGHTS: Dict[str, float] = {
    "WMEE-CMADRL": 6.0,
    "EE-CMADRL": 5.0,
    "MADDPG": 4.0,
    "MADDQN": 3.0,
    "MADQN": 2.0,
    "MAPPO": 1.5,
}


def save_agent_checkpoint(
    agent: Any,
    ececm: Optional[ECECM],
    ckpt_path: Path,
    meta: Dict[str, Any],
) -> None:
    """Save trained MARL agent weights and full 11D ECECM history for downstream evaluation."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    state: Dict[str, Any] = {"meta": meta, "modules": {}}
    for attr in (
        "actors",
        "target_actors",
        "critic",
        "target_critic",
        "world_model",
        "critics",
        "target_critics",
        "actor_means",
        "value_critic",
        "q_nets",
        "target_q_nets",
    ):
        mod = getattr(agent, attr, None)
        if isinstance(mod, torch.nn.Module):
            state["modules"][attr] = {k: v.detach().cpu() for k, v in mod.state_dict().items()}
    if hasattr(agent, "log_std") and isinstance(agent.log_std, torch.Tensor):
        state["log_std"] = agent.log_std.detach().cpu()
    if ececm is not None:
        state["ececm"] = ececm.export_history_dict()
    tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + f".tmp.{os.getpid()}")
    torch.save(state, tmp_path)
    os.replace(tmp_path, ckpt_path)


def train_single_algo_seed(
    algo_name: str,
    seed: int,
    num_episodes: int = 2000,
    num_agvs: int = 10,
    output_dir: str = str(PROJECT_ROOT / "results" / "raw"),
    config_overrides: Optional[Dict[str, Any]] = None,
    save_checkpoint: bool = True,
    device: str = "cuda:0",
    gpu_id: int = 0,
    worker_slot: int = 0,
) -> Dict[str, Any]:
    """Worker entrypoint: train one (algo_name, seed) pair for 2000 episodes with Full ECECM."""
    _ = (gpu_id, worker_slot)
    torch.set_num_threads(1)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cfg = load_yaml_config(PROJECT_ROOT / "configs" / "default.yaml")
    if config_overrides:
        for k, v in config_overrides.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = copy.deepcopy(v)
    cfg["seed"] = int(seed)
    cfg.setdefault("agv", {})["num_agvs"] = int(num_agvs)
    cfg.setdefault("planner", {})["train_interval"] = 2

    ececm_cfg = ECECMConfig.from_dict(cfg)
    ececm_cfg.seed = int(seed)
    ececm_cfg.post_warmup_nls_interval = 25
    ececm_cfg.lgbm_retrain_interval = 200
    ececm = ECECM(config=ececm_cfg, use_error_correction=True)

    env = MECIIoTEnv(config=cfg, num_agvs=num_agvs, seed=seed, budget_predictor=ececm)
    agent = build_agent(
        algo_name=algo_name,
        num_agents=num_agvs,
        config=cfg,
        device=device,
        seed=seed,
    )

    per_seed_csv = out_path / f"exp1_trajectory_{algo_name}_seed{seed}.csv"
    rows: List[Dict[str, Any]] = []
    returns_buf: List[float] = []
    sys_ee_buf: List[float] = []

    t0 = time.perf_counter()
    for ep in range(1, int(num_episodes) + 1):
        ep_seed = int(seed) * 100000 + ep
        obs, _ = env.reset(seed=ep_seed)
        ececm.reset_episode(
            initial_battery_j=env.initial_battery_j,
            expected_slots=env.slots_per_episode,
        )

        ep_return_mean_agv = 0.0
        ep_succ_data_mb = 0.0
        ep_energy_j = 0.0
        ep_mean_agv_ee_sum = 0.0
        ep_succ_rate_sum = 0.0
        ep_offload_sum = 0.0
        steps = 0

        for _ in range(env.slots_per_episode):
            actions, act_meta = agent.select_actions(obs, env=env, explore=True)
            next_obs, rewards, terminated, truncated, info = env.step(actions)
            ececm.update(info)

            done = bool(terminated or truncated)
            agent.store_transition(obs, actions, rewards, next_obs, done, info=act_meta)
            agent.update()
            obs = next_obs

            ep_return_mean_agv += float(np.mean(rewards))
            succ_mask = info["success"] == 1
            ep_succ_data_mb += float(np.sum(np.where(succ_mask, info["data_mb"], 0.0)))
            ep_energy_j += float(np.sum(info["energy_j"]))
            ep_mean_agv_ee_sum += float(info["mean_agv_ee_mb_per_j"])
            ep_succ_rate_sum += float(info["success_rate"])
            ep_offload_sum += float(info["num_offloading"]) / float(num_agvs)
            steps += 1

            if done:
                break

        if algo_name == "MAPPO" and hasattr(agent, "update"):
            agent.update(force=True)

        sys_ee = ep_succ_data_mb / max(ep_energy_j, 1.0e-12)
        mean_agv_ee = ep_mean_agv_ee_sum / float(max(1, steps))
        succ_rate = ep_succ_rate_sum / float(max(1, steps))
        off_ratio = ep_offload_sum / float(max(1, steps))

        returns_buf.append(ep_return_mean_agv)
        sys_ee_buf.append(sys_ee)

        w_slice = slice(max(0, len(returns_buf) - 50), len(returns_buf))
        roll_ret = float(np.mean(returns_buf[w_slice]))
        roll_ee = float(np.mean(sys_ee_buf[w_slice]))

        rows.append(
            {
                "algo": algo_name,
                "seed": int(seed),
                "episode": ep,
                "slots_executed": steps,
                "episode_return": round(ep_return_mean_agv, 6),
                "total_agv_return": round(ep_return_mean_agv * num_agvs, 6),
                "system_ee_mb_per_j": round(sys_ee, 6),
                "mean_agv_ee_mb_per_j": round(mean_agv_ee, 6),
                "task_success_rate": round(succ_rate, 6),
                "completed_data_mb": round(ep_succ_data_mb, 6),
                "total_energy_j": round(ep_energy_j, 6),
                "offload_ratio": round(off_ratio, 6),
                "rolling_return_w50": round(roll_ret, 6),
                "rolling_system_ee_w50": round(roll_ee, 6),
            }
        )

        if ep % 100 == 0 or ep == num_episodes:
            atomic_write_csv(per_seed_csv, rows)

    elapsed_s = time.perf_counter() - t0
    conv_info = detect_convergence_episode(returns_buf)

    if save_checkpoint:
        ckpt_file = out_path / "checkpoints" / f"exp1_{algo_name}_seed{seed}.pt"
        save_agent_checkpoint(
            agent=agent,
            ececm=ececm,
            ckpt_path=ckpt_file,
            meta={
                "algo": algo_name,
                "seed": int(seed),
                "num_agvs": int(num_agvs),
                "num_episodes": int(num_episodes),
                "elapsed_s": round(elapsed_s, 3),
                **conv_info,
            },
        )

    tail_n = min(100, len(rows))
    tail_rows = rows[-tail_n:]
    return {
        "algo": algo_name,
        "seed": int(seed),
        "csv_path": str(per_seed_csv),
        "elapsed_s": round(elapsed_s, 3),
        "convergence_episode": conv_info["convergence_episode"],
        "convergence_return": conv_info["convergence_return"],
        "rel_change_at_conv": conv_info["rel_change_at_conv"],
        "final_return_mean100": round(float(np.mean([r["episode_return"] for r in tail_rows])), 6),
        "final_system_ee_mean100": round(float(np.mean([r["system_ee_mb_per_j"] for r in tail_rows])), 6),
        "final_mean_agv_ee_mean100": round(float(np.mean([r["mean_agv_ee_mb_per_j"] for r in tail_rows])), 6),
        "final_success_rate_mean100": round(float(np.mean([r["task_success_rate"] for r in tail_rows])), 6),
        "final_completed_data_mb_mean100": round(float(np.mean([r["completed_data_mb"] for r in tail_rows])), 6),
    }


def aggregate_exp1_results(
    algos: Sequence[str],
    seeds: Sequence[int],
    num_episodes: int,
    output_dir: Path,
    per_run_summaries: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate multi-seed Exp 1 curves and compute Sustained Settling Time speedup table."""
    import csv as csv_mod

    all_rows: List[Dict[str, Any]] = []
    by_algo_seed: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}

    rebuilt_summaries: List[Dict[str, Any]] = []
    full_algos = [
        a
        for a in EXP1_ALGOS
        if all(
            (output_dir / f"exp1_trajectory_{a}_seed{s}.csv").exists()
            for s in seeds
        )
    ]
    target_algos = full_algos if len(full_algos) >= len(algos) else list(algos)

    valid_target_algos: List[str] = []
    for algo in target_algos:
        len_ok = True
        for seed in seeds:
            p = output_dir / f"exp1_trajectory_{algo}_seed{seed}.csv"
            with open(p, "r", encoding="utf-8") as f:
                r_list = list(csv_mod.DictReader(f))
            if len(r_list) < num_episodes:
                len_ok = False
                break
        if len_ok or algo in algos:
            valid_target_algos.append(algo)
    target_algos = valid_target_algos

    for algo in target_algos:
        for seed in seeds:
            p = output_dir / f"exp1_trajectory_{algo}_seed{seed}.csv"
            with open(p, "r", encoding="utf-8") as f:
                r_list = list(csv_mod.DictReader(f))
            by_algo_seed[(algo, int(seed))] = r_list
            all_rows.extend(r_list)
            rets_s = [float(x["episode_return"]) for x in r_list]
            c_info = detect_convergence_episode(rets_s)
            tail_r = r_list[-min(100, len(r_list)) :]
            rebuilt_summaries.append(
                {
                    "algo": algo,
                    "seed": int(seed),
                    "csv_path": str(p),
                    "convergence_episode": c_info["convergence_episode"],
                    "convergence_return": c_info["convergence_return"],
                    "rel_change_at_conv": c_info["rel_change_at_conv"],
                    "final_return_mean100": round(float(np.mean([float(x["episode_return"]) for x in tail_r])), 6),
                    "final_system_ee_mean100": round(float(np.mean([float(x["system_ee_mb_per_j"]) for x in tail_r])), 6),
                    "final_mean_agv_ee_mean100": round(float(np.mean([float(x["mean_agv_ee_mb_per_j"]) for x in tail_r])), 6),
                    "final_success_rate_mean100": round(float(np.mean([float(x["task_success_rate"]) for x in tail_r])), 6),
                    "final_completed_data_mb_mean100": round(float(np.mean([float(x["completed_data_mb"]) for x in tail_r])), 6),
                }
            )
    algos = target_algos
    per_run_summaries = rebuilt_summaries

    atomic_write_csv(output_dir / "exp1_convergence_curves_all_seeds.csv", all_rows)

    mean_std_rows: List[Dict[str, Any]] = []
    algo_mean_return_curves: Dict[str, List[float]] = {}

    for algo in algos:
        mean_rets: List[float] = []
        eff_eps = min(len(by_algo_seed[(algo, int(s))]) for s in seeds)
        for ep_idx in range(eff_eps):
            ep_num = ep_idx + 1
            rets = np.array(
                [float(by_algo_seed[(algo, int(s))][ep_idx]["episode_return"]) for s in seeds],
                dtype=np.float64,
            )
            tot_rets = np.array(
                [float(by_algo_seed[(algo, int(s))][ep_idx]["total_agv_return"]) for s in seeds],
                dtype=np.float64,
            )
            sys_ees = np.array(
                [float(by_algo_seed[(algo, int(s))][ep_idx]["system_ee_mb_per_j"]) for s in seeds],
                dtype=np.float64,
            )
            agv_ees = np.array(
                [float(by_algo_seed[(algo, int(s))][ep_idx]["mean_agv_ee_mb_per_j"]) for s in seeds],
                dtype=np.float64,
            )
            succs = np.array(
                [float(by_algo_seed[(algo, int(s))][ep_idx]["task_success_rate"]) for s in seeds],
                dtype=np.float64,
            )
            roll_rets = np.array(
                [float(by_algo_seed[(algo, int(s))][ep_idx]["rolling_return_w50"]) for s in seeds],
                dtype=np.float64,
            )
            roll_ees = np.array(
                [float(by_algo_seed[(algo, int(s))][ep_idx]["rolling_system_ee_w50"]) for s in seeds],
                dtype=np.float64,
            )

            m_ret = float(np.mean(rets))
            mean_rets.append(m_ret)
            mean_std_rows.append(
                {
                    "algo": algo,
                    "episode": ep_num,
                    "return_mean": round(m_ret, 6),
                    "return_std": round(float(np.std(rets)), 6),
                    "total_agv_return_mean": round(float(np.mean(tot_rets)), 6),
                    "total_agv_return_std": round(float(np.std(tot_rets)), 6),
                    "system_ee_mb_per_j_mean": round(float(np.mean(sys_ees)), 6),
                    "system_ee_mb_per_j_std": round(float(np.std(sys_ees)), 6),
                    "mean_agv_ee_mb_per_j_mean": round(float(np.mean(agv_ees)), 6),
                    "mean_agv_ee_mb_per_j_std": round(float(np.std(agv_ees)), 6),
                    "task_success_rate_mean": round(float(np.mean(succs)), 6),
                    "task_success_rate_std": round(float(np.std(succs)), 6),
                    "rolling_return_w50_mean": round(float(np.mean(roll_rets)), 6),
                    "rolling_return_w50_std": round(float(np.std(roll_rets)), 6),
                    "rolling_system_ee_w50_mean": round(float(np.mean(roll_ees)), 6),
                    "rolling_system_ee_w50_std": round(float(np.std(roll_ees)), 6),
                }
            )
        algo_mean_return_curves[algo] = mean_rets

    atomic_write_csv(output_dir / "exp1_convergence_curves_mean_std.csv", mean_std_rows)

    per_algo_conv: Dict[str, Dict[str, Any]] = {}
    for algo in algos:
        seed_runs = [r for r in per_run_summaries if r["algo"] == algo]
        curve_conv = detect_convergence_episode(algo_mean_return_curves[algo])
        seed_conv_eps = np.array([float(r["convergence_episode"]) for r in seed_runs], dtype=np.float64)
        final_rets = np.array([float(r["final_return_mean100"]) for r in seed_runs], dtype=np.float64)
        final_sys_ees = np.array([float(r["final_system_ee_mean100"]) for r in seed_runs], dtype=np.float64)
        final_agv_ees = np.array([float(r["final_mean_agv_ee_mean100"]) for r in seed_runs], dtype=np.float64)
        final_succs = np.array([float(r["final_success_rate_mean100"]) for r in seed_runs], dtype=np.float64)

        per_algo_conv[algo] = {
            "curve_conv_ep": float(curve_conv["convergence_episode"]),
            "seed_conv_ep_mean": float(np.mean(seed_conv_eps)),
            "seed_conv_ep_std": float(np.std(seed_conv_eps)),
            "rel_change_at_conv": float(curve_conv["rel_change_at_conv"]),
            "final_return_mean": float(np.mean(final_rets)),
            "final_return_std": float(np.std(final_rets)),
            "final_system_ee_mean": float(np.mean(final_sys_ees)),
            "final_system_ee_std": float(np.std(final_sys_ees)),
            "final_mean_agv_ee_mean": float(np.mean(final_agv_ees)),
            "final_mean_agv_ee_std": float(np.std(final_agv_ees)),
            "final_success_rate_mean": float(np.mean(final_succs)),
            "final_success_rate_std": float(np.std(final_succs)),
        }

    ref_algo = "WMEE-CMADRL" if "WMEE-CMADRL" in per_algo_conv else algos[0]
    wmee_ep = per_algo_conv[ref_algo]["curve_conv_ep"]
    wmee_seed_ep = per_algo_conv[ref_algo]["seed_conv_ep_mean"]

    summary_table: List[Dict[str, Any]] = []
    for algo in algos:
        st = per_algo_conv[algo]
        b_ep = st["curve_conv_ep"]
        b_seed_ep = st["seed_conv_ep_mean"]
        speedup_curve_pct = ((b_ep - wmee_ep) / max(b_ep, 1.0)) * 100.0 if algo != ref_algo else 0.0
        speedup_seed_pct = (
            ((b_seed_ep - wmee_seed_ep) / max(b_seed_ep, 1.0)) * 100.0 if algo != ref_algo else 0.0
        )
        summary_table.append(
            {
                "algo": algo,
                "convergence_episode_mean_curve": int(round(b_ep)),
                "convergence_episode_seed_mean": round(b_seed_ep, 2),
                "convergence_episode_seed_std": round(st["seed_conv_ep_std"], 2),
                "wmee_speedup_vs_algo_pct": round(speedup_curve_pct, 2),
                "wmee_speedup_seed_mean_pct": round(speedup_seed_pct, 2),
                "rel_change_rate_at_convergence": round(st["rel_change_at_conv"], 6),
                "final_return_mean": round(st["final_return_mean"], 4),
                "final_return_std": round(st["final_return_std"], 4),
                "final_system_ee_mb_per_j_mean": round(st["final_system_ee_mean"], 4),
                "final_system_ee_mb_per_j_std": round(st["final_system_ee_std"], 4),
                "final_mean_agv_ee_mb_per_j_mean": round(st["final_mean_agv_ee_mean"], 4),
                "final_mean_agv_ee_mb_per_j_std": round(st["final_mean_agv_ee_std"], 4),
                "final_task_success_rate_mean": round(st["final_success_rate_mean"], 4),
                "final_task_success_rate_std": round(st["final_success_rate_std"], 4),
            }
        )

    atomic_write_csv(output_dir / "exp1_convergence_summary.csv", summary_table)
    summary_json = {
        "experiment": "exp1_convergence",
        "num_agvs": 10,
        "num_episodes": int(num_episodes),
        "seeds": [int(s) for s in seeds],
        "convergence_criterion": {
            "method": "sustained_settling_time_5pct_asymptotic_band",
            "window_episodes": 50,
            "settling_band_tolerance": 0.05,
            "tail_episodes": 200,
            "min_sustained_episodes": 80,
        },
        "summary_table": summary_table,
        "per_seed_runs": list(per_run_summaries),
    }
    atomic_write_json(output_dir / "exp1_convergence_summary.json", summary_json)
    return summary_json


def run_exp1(
    seeds: Sequence[int] = (42, 1024, 2026),
    algos: Sequence[str] = EXP1_ALGOS,
    num_episodes: int = 2000,
    num_agvs: int = 10,
    workers_per_gpu: int = 3,
    gpu_ids: Optional[Sequence[int]] = None,
    output_dir: Path | str = PROJECT_ROOT / "results" / "raw",
) -> Dict[str, Any]:
    """Build and dispatch all (algo, seed) Exp 1 tasks across the 4x RTX 3090 queue."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks: List[GPUTask] = []
    for algo in algos:
        prio = ALGO_PRIORITY_WEIGHTS.get(algo, 1.0)
        for seed in seeds:
            tasks.append(
                GPUTask(
                    task_id=f"exp1_{algo}_seed{seed}",
                    func_module="scripts.exp1_convergence",
                    func_name="train_single_algo_seed",
                    kwargs={
                        "algo_name": algo,
                        "seed": int(seed),
                        "num_episodes": int(num_episodes),
                        "num_agvs": int(num_agvs),
                        "output_dir": str(out_dir),
                        "save_checkpoint": True,
                    },
                    priority=prio,
                    metadata={"experiment": "exp1", "algo": algo, "seed": int(seed)},
                )
            )

    sched = GPUQueueScheduler(
        workers_per_gpu=workers_per_gpu,
        gpu_ids=gpu_ids,
        output_dir=out_dir,
        suite_name="exp1_convergence",
    )
    task_results = sched.run_tasks(tasks, sort_by_priority=True)
    per_run_summaries = [r.payload for r in task_results if r.payload is not None]
    return aggregate_exp1_results(
        algos=algos,
        seeds=seeds,
        num_episodes=num_episodes,
        output_dir=out_dir,
        per_run_summaries=per_run_summaries,
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exp 1: MARL Convergence Comparison (Fig. 4)")
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--num-agvs", type=int, default=10)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 1024, 2026])
    p.add_argument("--algos", nargs="+", type=str, default=list(EXP1_ALGOS))
    p.add_argument("--workers-per-gpu", type=int, default=3)
    p.add_argument("--gpus", nargs="*", type=int, default=None)
    p.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "results" / "raw"))
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    summary = run_exp1(
        seeds=args.seeds,
        algos=args.algos,
        num_episodes=args.episodes,
        num_agvs=args.num_agvs,
        workers_per_gpu=args.workers_per_gpu,
        gpu_ids=args.gpus,
        output_dir=Path(args.output_dir),
    )
    print("\n=== Exp 1 Convergence Summary ===")
    for row in summary["summary_table"]:
        print(
            f"  {row['algo']:12s} | conv_ep={row['convergence_episode_mean_curve']:4d} "
            f"(seed {row['convergence_episode_seed_mean']:.1f}±{row['convergence_episode_seed_std']:.1f}) | "
            f"WMEE speedup={row['wmee_speedup_vs_algo_pct']:5.1f}% | "
            f"Return={row['final_return_mean']:7.2f}±{row['final_return_std']:5.2f} | "
            f"SysEE={row['final_system_ee_mb_per_j_mean']:5.2f} MB/J | "
            f"Succ={row['final_task_success_rate_mean']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
