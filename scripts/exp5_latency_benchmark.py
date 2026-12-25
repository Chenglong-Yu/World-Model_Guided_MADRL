#!/usr/bin/env python3
"""Experiment 5: Online Inference Latency & Computational Overhead Benchmark (Reviewer R3.4).

Measures real wall-clock execution latency (mean +/- std, median, P95, P99, max in ms/slot)
over 1,000 continuous slots after a 100-step warmup:
  1. ECECM per-slot online overhead:
       - Warm-started constrained NLLS parameter update latency (W_{nls} = 1000)
       - LightGBM 11D residual inference + parametric prediction latency
       - Combined per-slot ECECM prediction + warm-start NLLS update latency
  2. Single-AGV (N = 1) decision latency on BOTH CPU (1 thread) and GPU (RTX 3090):
       - Pure 4-layer Actor forward latency & Actor + Feasibility Projection latency
       - Decentralized World-Model MPC Planner total single-step decision latency across
         K in {5, 10, 16, 20} and H in {1, 3, 5}.
  3. Verifies single-step end-to-end latency is orders of magnitude below the 100 ms task
     deadline and 200 ms slot duration.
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

from mec_jtora.algos.planner import (
    DecentralizedWorldModelPlanner,
    PlannerConfig,
    project_candidates_to_normalized_feasible,
)
from mec_jtora.algos.wmee_cmadrl import WMEECMADRLAgent
from mec_jtora.constants import EPS
from mec_jtora.energy_control import ECECM, ECECMConfig
from mec_jtora.envs import MECIIoTEnv, load_yaml_config
from mec_jtora.models import Actor
from scripts.run_gpu_queue import atomic_write_csv, atomic_write_json, detect_gpus


def _summarize_ms(samples_ms: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 4),
        "std_ms": round(float(np.std(arr)), 4),
        "median_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def _sync_if_cuda(dev: torch.device) -> None:
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)


def benchmark_ececm_latency(
    cfg: Dict[str, Any],
    num_steps: int = 1000,
    warmup_steps: int = 100,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray]:
    """Benchmark ECECM NLLS warm-start update and 11D LightGBM residual inference over 1000 slots."""
    ececm_rows: List[Dict[str, Any]] = []
    single_agv_nlls_trace = np.zeros(num_steps, dtype=np.float64)
    single_agv_lgbm_trace = np.zeros(num_steps, dtype=np.float64)

    for n_agvs in (1, 10):
        c_loc = copy.deepcopy(cfg)
        c_loc["agv"]["num_agvs"] = n_agvs
        c_loc["agv"]["initial_battery_j"] = 10.0

        ec_cfg = ECECMConfig.from_dict(c_loc)
        ec_cfg.seed = seed
        ececm = ECECM(config=ec_cfg, use_error_correction=True)
        env = MECIIoTEnv(config=c_loc, num_agvs=n_agvs, seed=seed, budget_predictor=ececm)
        rng = np.random.default_rng(seed)

        obs, _ = env.reset(seed=seed)
        while ececm.num_history_samples < max(1500, ec_cfg.window_size_nls + 200):
            act = rng.uniform(0.10, 0.85, size=(n_agvs, 3))
            obs, _, term, trunc, info = env.step(act)
            ececm.record_samples(
                data_bits=info["data_bits"],
                cycles_per_bit=info["cycles_per_bit"],
                distances_m=info["distances_3d_m"],
                energies_j=info["energy_j"],
                valid_mask=info["admitted"] & (info["energy_j"] > 0.0) & (info["success"] == 1),
                max_delay_s=info["max_delay_s"],
                channel_gains=info["channel_gains"],
                prev_rate_bps=info["pre_prev_rate_bps"],
                rem_energy_ratio=info["pre_rem_energy_ratio"],
            )
            if term or trunc:
                obs, _ = env.reset(seed=int(rng.integers(1, 100000)))

        arrs = ececm._buffer_arrays()
        ececm.fit(
            data_bits=arrs["L"],
            cycles_per_bit=arrs["c"],
            distances_m=arrs["d"],
            energies_j=arrs["e"],
            max_delay_s=arrs["T_hat"],
            channel_gains=arrs["h"],
            prev_rate_bps=arrs["R_prev"],
            rem_energy_ratio=arrs["E_rem_ratio"],
            warm_start=False,
            record_to_buffer=False,
        )

        # Measure background periodic LightGBM retrain latency (amortized over lgbm_retrain_interval)
        retrain_samples = []
        w_lgbm = min(ececm.num_history_samples, ec_cfg.window_size_lgbm)
        for _ in range(10):
            t_r0 = time.perf_counter()
            ececm._fit_lgbm_arrays(
                arrs["L"][-w_lgbm:],
                arrs["c"][-w_lgbm:],
                arrs["d"][-w_lgbm:],
                arrs["e"][-w_lgbm:],
                T_hat=arrs["T_hat"][-w_lgbm:],
                h=arrs["h"][-w_lgbm:],
                R_prev=arrs["R_prev"][-w_lgbm:],
                E_rem_ratio=arrs["E_rem_ratio"][-w_lgbm:],
            )
            retrain_samples.append((time.perf_counter() - t_r0) * 1.0e3)
        mean_retrain_ms = float(np.mean(retrain_samples))
        amortized_retrain_ms = mean_retrain_ms / float(max(1, ec_cfg.lgbm_retrain_interval))

        # Warmup 100 continuous slots
        obs, _ = env.reset(seed=seed + 500)
        for _ in range(warmup_steps):
            _ = ececm.allocate_budgets(
                data_bits=env.data_bits,
                cycles_per_bit=env.cycles_per_bit,
                distances_m=env.distances_3d_m,
                rem_energy_j=env.rem_energy_j,
                initial_battery_j=env.initial_battery_j,
                max_delay_s=env.max_delay_s,
                channel_gains=env.channel_gains,
                prev_rate_bps=env.prev_rate_bps,
            )
            obs, _, term, trunc, info = env.step(rng.uniform(0.10, 0.85, size=(n_agvs, 3)))
            ececm.record_samples(
                data_bits=info["data_bits"],
                cycles_per_bit=info["cycles_per_bit"],
                distances_m=info["distances_3d_m"],
                energies_j=info["energy_j"],
                valid_mask=info["admitted"] & (info["energy_j"] > 0.0) & (info["success"] == 1),
                max_delay_s=info["max_delay_s"],
                channel_gains=info["channel_gains"],
                prev_rate_bps=info["pre_prev_rate_bps"],
                rem_energy_ratio=info["pre_rem_energy_ratio"],
            )
            nb = ececm.num_history_samples
            w_n = min(nb, ec_cfg.window_size_nls)
            aL = np.fromiter(ececm._buf_L, dtype=np.float64, count=nb)[-w_n:]
            ac = np.fromiter(ececm._buf_c, dtype=np.float64, count=nb)[-w_n:]
            ad = np.fromiter(ececm._buf_d, dtype=np.float64, count=nb)[-w_n:]
            ae = np.fromiter(ececm._buf_e, dtype=np.float64, count=nb)[-w_n:]
            ececm._fit_nls_arrays(aL, ac, ad, ae, warm_start=True)
            if term or trunc:
                obs, _ = env.reset(seed=int(rng.integers(1, 100000)))

        # Continuous 1,000-slot measurement
        lgbm_inf_ms = np.zeros(num_steps, dtype=np.float64)
        param_pred_ms = np.zeros(num_steps, dtype=np.float64)
        full_alloc_ms = np.zeros(num_steps, dtype=np.float64)
        nlls_upd_ms = np.zeros(num_steps, dtype=np.float64)

        obs, _ = env.reset(seed=seed + 900)
        for step_i in range(num_steps):
            L_cur = env.data_bits
            c_cur = env.cycles_per_bit
            d_cur = env.distances_3d_m
            T_cur = env.max_delay_s
            h_cur = env.channel_gains
            R_cur = env.prev_rate_bps
            rem_cur = env.rem_energy_j
            rat_cur = rem_cur / max(env.initial_battery_j, EPS)

            t0 = time.perf_counter()
            _ = ececm.predict_parametric(L_cur, c_cur, d_cur)
            t1 = time.perf_counter()
            _ = ececm.predict_residual(
                L_cur,
                c_cur,
                d_cur,
                max_delay_s=T_cur,
                channel_gains=h_cur,
                prev_rate_bps=R_cur,
                rem_energy_ratio=rat_cur,
            )
            t2 = time.perf_counter()
            _ = ececm.allocate_budgets(
                L_cur,
                c_cur,
                d_cur,
                rem_cur,
                initial_battery_j=env.initial_battery_j,
                max_delay_s=T_cur,
                channel_gains=h_cur,
                prev_rate_bps=R_cur,
                rem_energy_ratio=rat_cur,
            )
            t3 = time.perf_counter()

            param_pred_ms[step_i] = (t1 - t0) * 1.0e3
            lgbm_inf_ms[step_i] = (t2 - t1) * 1.0e3
            full_alloc_ms[step_i] = (t3 - t2) * 1.0e3

            obs, _, term, trunc, info = env.step(rng.uniform(0.10, 0.85, size=(n_agvs, 3)))

            t_n0 = time.perf_counter()
            ececm.record_samples(
                data_bits=info["data_bits"],
                cycles_per_bit=info["cycles_per_bit"],
                distances_m=info["distances_3d_m"],
                energies_j=info["energy_j"],
                valid_mask=info["admitted"] & (info["energy_j"] > 0.0) & (info["success"] == 1),
                max_delay_s=info["max_delay_s"],
                channel_gains=info["channel_gains"],
                prev_rate_bps=info["pre_prev_rate_bps"],
                rem_energy_ratio=info["pre_rem_energy_ratio"],
            )
            nb = ececm.num_history_samples
            w_n = min(nb, ec_cfg.window_size_nls)
            aL = np.fromiter(ececm._buf_L, dtype=np.float64, count=nb)[-w_n:]
            ac = np.fromiter(ececm._buf_c, dtype=np.float64, count=nb)[-w_n:]
            ad = np.fromiter(ececm._buf_d, dtype=np.float64, count=nb)[-w_n:]
            ae = np.fromiter(ececm._buf_e, dtype=np.float64, count=nb)[-w_n:]
            ececm._fit_nls_arrays(aL, ac, ad, ae, warm_start=True)
            nlls_upd_ms[step_i] = (time.perf_counter() - t_n0) * 1.0e3

            if term or trunc:
                obs, _ = env.reset(seed=seed + 2000 + step_i)

        if n_agvs == 1:
            single_agv_nlls_trace = nlls_upd_ms.copy()
            single_agv_lgbm_trace = lgbm_inf_ms.copy()

        total_slot_ms = full_alloc_ms + nlls_upd_ms
        for comp_name, arr_ms in (
            ("ECECM_NLLS_WarmStart_Update", nlls_upd_ms),
            ("ECECM_LightGBM_11D_Residual_Inference", lgbm_inf_ms),
            ("ECECM_Parametric_Formula_Eval", param_pred_ms),
            ("ECECM_Full_Budget_Allocation", full_alloc_ms),
            ("ECECM_Total_PerSlot_HotPath", total_slot_ms),
        ):
            stats = _summarize_ms(arr_ms)
            ececm_rows.append(
                {
                    "num_agvs_batch": n_agvs,
                    "component": comp_name,
                    "num_steps": num_steps,
                    **stats,
                    "bg_lgbm_retrain_ms": round(mean_retrain_ms, 3),
                    "bg_lgbm_amortized_per_slot_ms": round(amortized_retrain_ms, 4),
                    "pct_of_100ms_deadline": round(stats["mean_ms"] / 100.0 * 100.0, 4),
                    "pct_of_200ms_slot": round(stats["mean_ms"] / 200.0 * 100.0, 4),
                }
            )

    return ececm_rows, single_agv_nlls_trace, single_agv_lgbm_trace


@torch.no_grad()
def benchmark_actor_and_planner_latency(
    cfg: Dict[str, Any],
    gpu_device_str: str = "cuda:0",
    k_list: Sequence[int] = (5, 10, 16, 20),
    h_list: Sequence[int] = (1, 3, 5),
    num_steps: int = 1000,
    warmup_steps: int = 100,
    seed: int = 42,
    ececm_hotpath_mean_ms: float = 0.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Benchmark single-AGV Actor forward and Planner (K, H + projection) on CPU and GPU."""
    torch.set_num_threads(1)
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append(gpu_device_str)

    c_single = copy.deepcopy(cfg)
    c_single["agv"]["num_agvs"] = 1
    c_single["agv"]["initial_battery_j"] = 10.0

    grid_rows: List[Dict[str, Any]] = []
    default_step_traces: Dict[str, np.ndarray] = {}

    for dev_str in devices:
        dev = torch.device(dev_str)
        hw_label = "GPU (RTX 3090)" if dev.type == "cuda" else "CPU (1-Thread)"

        env = MECIIoTEnv(config=c_single, num_agvs=1, seed=seed)
        obs, _ = env.reset(seed=seed)

        single_actor = Actor(
            obs_dim=9,
            act_dim=3,
            hidden_dims=tuple(map(int, c_single["models"]["hidden_dims"])),
            use_layernorm=bool(c_single["models"]["use_layernorm"]),
            hidden_activation=str(c_single["models"]["hidden_activation"]),
            output_activation=str(c_single["models"]["actor_output_activation"]),
        ).to(dev)
        single_actor.eval()

        for _ in range(warmup_steps):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=dev)
            a_np = single_actor(obs_t).cpu().numpy()
            _ = project_candidates_to_normalized_feasible(a_np, env)
            _sync_if_cuda(dev)

        actor_fwd_ms = np.zeros(num_steps, dtype=np.float64)
        actor_proj_ms = np.zeros(num_steps, dtype=np.float64)

        obs, _ = env.reset(seed=seed + 100)
        for i in range(num_steps):
            _sync_if_cuda(dev)
            t0 = time.perf_counter()
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=dev)
            out_t = single_actor(obs_t)
            _sync_if_cuda(dev)
            t1 = time.perf_counter()
            a_np = out_t.cpu().numpy()
            a_proj, _ = project_candidates_to_normalized_feasible(a_np, env)
            t2 = time.perf_counter()

            actor_fwd_ms[i] = (t1 - t0) * 1.0e3
            actor_proj_ms[i] = (t2 - t0) * 1.0e3

            obs, _, term, trunc, _ = env.step(a_proj)
            if term or trunc:
                obs, _ = env.reset(seed=seed + 3000 + i)

        for mode_label, arr_ms in (
            ("Actor_Forward_Only", actor_fwd_ms),
            ("Actor_Forward_Plus_Projection (EE-CMADRL)", actor_proj_ms),
        ):
            st = _summarize_ms(arr_ms)
            e2e_mean = st["mean_ms"] + ececm_hotpath_mean_ms
            grid_rows.append(
                {
                    "hardware": hw_label,
                    "device": dev_str,
                    "module": mode_label,
                    "K_candidates": 1,
                    "H_horizon": 0,
                    "num_steps": num_steps,
                    **st,
                    "projection_only_mean_ms": round(
                        max(0.0, float(np.mean(actor_proj_ms - actor_fwd_ms))), 4
                    )
                    if "Projection" in mode_label
                    else 0.0,
                    "end_to_end_with_ececm_mean_ms": round(e2e_mean, 4),
                    "pct_of_100ms_deadline": round(e2e_mean / 100.0 * 100.0, 4),
                    "pct_of_200ms_slot": round(e2e_mean / 200.0 * 100.0, 4),
                    "meets_100ms_deadline": bool(st["max_ms"] + ececm_hotpath_mean_ms < 100.0),
                }
            )

        agent = WMEECMADRLAgent(
            num_agents=1,
            config=c_single,
            use_world_model=True,
            use_planner=True,
            device=dev,
            seed=seed,
        )
        agent.actors.eval()
        agent.critic.eval()
        assert agent.world_model is not None
        agent.world_model.eval()

        for k_val in k_list:
            for h_val in h_list:
                pl_cfg = PlannerConfig.from_dict(c_single)
                pl_cfg.num_candidates = int(k_val)
                pl_cfg.horizon = int(h_val)
                planner = DecentralizedWorldModelPlanner(config=pl_cfg, seed=seed)

                obs, _ = env.reset(seed=seed + 200)
                for _ in range(warmup_steps):
                    _ = planner.plan(
                        obs_np=obs,
                        actors=agent.actors,
                        critic=agent.critic,
                        world_model=agent.world_model,
                        device=dev,
                        env=env,
                        explore_noise_bonus=0.0,
                    )
                    _sync_if_cuda(dev)

                plan_total_ms = np.zeros(num_steps, dtype=np.float64)
                proj_sub_ms = np.zeros(num_steps, dtype=np.float64)

                obs, _ = env.reset(seed=seed + 500 + int(k_val) * 10 + int(h_val))
                for i in range(num_steps):
                    dummy_cands = np.clip(obs[:, :3][:, None, :].repeat(int(k_val), axis=1), 0.0, 1.0)
                    tp0 = time.perf_counter()
                    _ = project_candidates_to_normalized_feasible(dummy_cands, env)
                    proj_sub_ms[i] = (time.perf_counter() - tp0) * 1.0e3

                    _sync_if_cuda(dev)
                    t0 = time.perf_counter()
                    sel_act, _ = planner.plan(
                        obs_np=obs,
                        actors=agent.actors,
                        critic=agent.critic,
                        world_model=agent.world_model,
                        device=dev,
                        env=env,
                        explore_noise_bonus=0.0,
                    )
                    _sync_if_cuda(dev)
                    plan_total_ms[i] = (time.perf_counter() - t0) * 1.0e3

                    obs, _, term, trunc, _ = env.step(sel_act)
                    if term or trunc:
                        obs, _ = env.reset(seed=seed + 6000 + i)

                if int(k_val) == 16 and int(h_val) == 3:
                    default_step_traces[f"planner_{dev.type}_k16_h3_ms"] = plan_total_ms.copy()
                if int(k_val) == 10 and int(h_val) == 3:
                    default_step_traces[f"planner_{dev.type}_k10_h3_ms"] = plan_total_ms.copy()

                st = _summarize_ms(plan_total_ms)
                e2e_mean = st["mean_ms"] + ececm_hotpath_mean_ms
                grid_rows.append(
                    {
                        "hardware": hw_label,
                        "device": dev_str,
                        "module": f"WMEE-CMADRL_Planner (K={k_val}, H={h_val})",
                        "K_candidates": int(k_val),
                        "H_horizon": int(h_val),
                        "num_steps": num_steps,
                        **st,
                        "projection_only_mean_ms": round(float(np.mean(proj_sub_ms)), 4),
                        "end_to_end_with_ececm_mean_ms": round(e2e_mean, 4),
                        "pct_of_100ms_deadline": round(e2e_mean / 100.0 * 100.0, 4),
                        "pct_of_200ms_slot": round(e2e_mean / 200.0 * 100.0, 4),
                        "meets_100ms_deadline": bool(st["max_ms"] + ececm_hotpath_mean_ms < 100.0),
                    }
                )

    trace_rows: List[Dict[str, Any]] = []
    for i in range(num_steps):
        row: Dict[str, Any] = {"step": i + 1}
        for k, arr in default_step_traces.items():
            row[k] = round(float(arr[i]), 4)
        trace_rows.append(row)

    return grid_rows, trace_rows


def run_exp5(
    gpu_ids: Optional[Sequence[int]] = None,
    output_dir: Path | str = PROJECT_ROOT / "results" / "raw",
    num_steps: int = 1000,
    warmup_steps: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run complete Exp 5 latency benchmark (ECECM + CPU/GPU Actor & Planner K x H grid)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gpus = detect_gpus(gpu_ids)
    gpu_dev = gpus[0].device if gpus else "cpu"

    cfg = load_yaml_config(PROJECT_ROOT / "configs" / "default.yaml")

    ececm_rows, nlls_trace, lgbm_trace = benchmark_ececm_latency(
        cfg=cfg,
        num_steps=num_steps,
        warmup_steps=warmup_steps,
        seed=seed,
    )
    atomic_write_csv(out_dir / "exp5_ececm_latency_summary.csv", ececm_rows)

    single_hotpath_row = next(
        (
            r
            for r in ececm_rows
            if r["num_agvs_batch"] == 1 and r["component"] == "ECECM_Total_PerSlot_HotPath"
        ),
        ececm_rows[-1],
    )
    ececm_hot_ms = float(single_hotpath_row["mean_ms"])

    planner_rows, trace_rows = benchmark_actor_and_planner_latency(
        cfg=cfg,
        gpu_device_str=gpu_dev,
        k_list=(5, 10, 16, 20),
        h_list=(1, 3, 5),
        num_steps=num_steps,
        warmup_steps=warmup_steps,
        seed=seed,
        ececm_hotpath_mean_ms=ececm_hot_ms,
    )
    atomic_write_csv(out_dir / "exp5_planner_kh_grid_latency.csv", planner_rows)

    for idx, r in enumerate(trace_rows):
        r["ececm_nlls_update_ms"] = round(float(nlls_trace[idx]), 4)
        r["ececm_lgbm_residual_ms"] = round(float(lgbm_trace[idx]), 4)
    atomic_write_csv(out_dir / "exp5_stepwise_raw_1000steps.csv", trace_rows)

    all_meet_deadline = all(bool(r["meets_100ms_deadline"]) for r in planner_rows)
    max_mean_e2e_ms = max(float(r["end_to_end_with_ececm_mean_ms"]) for r in planner_rows)

    summary_json = {
        "experiment": "exp5_latency_benchmark",
        "num_steps": int(num_steps),
        "warmup_steps": int(warmup_steps),
        "gpu_device": gpu_dev,
        "task_deadline_ref_ms": 100.0,
        "slot_duration_ms": 200.0,
        "all_configurations_under_100ms_deadline": all_meet_deadline,
        "worst_case_mean_end_to_end_ms": round(max_mean_e2e_ms, 4),
        "ececm_latency": ececm_rows,
        "planner_kh_grid_latency": planner_rows,
    }
    atomic_write_json(out_dir / "exp5_latency_benchmark.json", summary_json)
    return summary_json


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exp 5: Online Latency Benchmark (Reviewer R3.4)")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpus", nargs="*", type=int, default=None)
    p.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "results" / "raw"))
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    summary = run_exp5(
        gpu_ids=args.gpus,
        output_dir=Path(args.output_dir),
        num_steps=args.steps,
        warmup_steps=args.warmup,
        seed=args.seed,
    )
    print("\n=== Exp 5 Online Latency Summary (1000 continuous steps after warmup) ===")
    for r in summary["ececm_latency"]:
        if r["num_agvs_batch"] == 1:
            print(
                f"  [N=1] {r['component']:38s}: {r['mean_ms']:.4f} ± {r['std_ms']:.4f} ms "
                f"(P99={r['p99_ms']:.4f} ms)"
            )
    for r in summary["planner_kh_grid_latency"]:
        print(
            f"  [{r['hardware']:14s}] {r['module']:42s}: {r['mean_ms']:.4f} ± {r['std_ms']:.4f} ms "
            f"| E2E={r['end_to_end_with_ececm_mean_ms']:.4f} ms ({r['pct_of_100ms_deadline']:.2f}% of 100ms)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
