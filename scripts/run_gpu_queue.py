#!/usr/bin/env python3
"""Multi-GPU Concurrent Task Queue Scheduler for 4x RTX 3090 MARL Experiments.

Automatically detects all available NVIDIA GPUs (cuda:0 ~ cuda:3), spawns persistent
GPU-pinned worker slots in round-robin order across GPUs (default 3 workers/GPU = 12
concurrent processes), dispatches independent (algorithm, seed, AGV scale N, budget)
training/evaluation tasks from a priority task queue, and streams structured CSV/JSON
results in real time to `results/raw/`.
"""

from __future__ import annotations

import os

# Enforce single-threaded CPU BLAS/OpenMP before numpy/torch/lightgbm imports
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import csv
import dataclasses
import importlib
import json
import multiprocessing as mp
import queue
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch


@dataclass
class GPUDeviceInfo:
    """Detected CUDA GPU hardware metadata."""

    gpu_id: int
    device: str
    name: str
    total_memory_mb: float
    free_memory_mb: float
    compute_capability: str


@dataclass
class GPUTask:
    """Independent experiment task unit scheduled onto a single GPU worker slot."""

    task_id: str
    func_module: str
    func_name: str
    kwargs: Dict[str, Any] = field(default_factory=dict)
    priority: float = 1.0  # Higher priority (longer estimated runtime) runs first (LPT)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GPUTaskResult:
    """Structured execution outcome of a scheduled GPUTask."""

    task_id: str
    status: str  # "success" | "failed"
    gpu_id: int
    worker_slot: int
    device: str
    pid: int
    duration_s: float
    started_at: float
    finished_at: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    payload: Any = None
    error: Optional[str] = None


def detect_gpus(requested_gpus: Optional[Sequence[int]] = None) -> List[GPUDeviceInfo]:
    """Detect available CUDA GPUs and return structured hardware descriptors."""
    if not torch.cuda.is_available():
        return []

    count = torch.cuda.device_count()
    indices = (
        [int(g) for g in requested_gpus if 0 <= int(g) < count]
        if requested_gpus is not None
        else list(range(count))
    )

    infos: List[GPUDeviceInfo] = []
    for idx in indices:
        props = torch.cuda.get_device_properties(idx)
        total_mb = float(props.total_memory) / (1024.0 * 1024.0)
        try:
            free_b, _ = torch.cuda.mem_get_info(idx)
            free_mb = float(free_b) / (1024.0 * 1024.0)
        except Exception:
            free_mb = total_mb
        infos.append(
            GPUDeviceInfo(
                gpu_id=idx,
                device=f"cuda:{idx}",
                name=str(props.name),
                total_memory_mb=round(total_mb, 2),
                free_memory_mb=round(free_mb, 2),
                compute_capability=f"{props.major}.{props.minor}",
            )
        )
    return infos


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically write JSON data via temporary file rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def atomic_write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    """Atomically write a list of dict rows to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        return
    cols = list(fieldnames) if fieldnames is not None else list(rows[0].keys())
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in cols})
    os.replace(tmp_path, path)


def _persistent_gpu_worker(
    gpu_id: int,
    worker_slot: int,
    device_str: str,
    task_queue: Any,
    result_queue: Any,
) -> None:
    """Persistent worker process pinned to a single GPU device slot."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    torch.set_num_threads(1)
    if device_str.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)

    pid = os.getpid()
    fn_cache: Dict[Tuple[str, str], Callable[..., Any]] = {}

    while True:
        try:
            item = task_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        if item is None:
            break

        task: GPUTask = item
        t_start = time.time()
        t_perf = time.perf_counter()
        try:
            key = (task.func_module, task.func_name)
            if key not in fn_cache:
                mod = importlib.import_module(task.func_module)
                fn_cache[key] = getattr(mod, task.func_name)
            fn = fn_cache[key]

            call_kwargs = dict(task.kwargs)
            call_kwargs["device"] = device_str
            call_kwargs.setdefault("gpu_id", gpu_id)
            call_kwargs.setdefault("worker_slot", worker_slot)

            payload = fn(**call_kwargs)
            if device_str.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize(gpu_id)

            duration_s = time.perf_counter() - t_perf
            result_queue.put(
                GPUTaskResult(
                    task_id=task.task_id,
                    status="success",
                    gpu_id=gpu_id,
                    worker_slot=worker_slot,
                    device=device_str,
                    pid=pid,
                    duration_s=round(duration_s, 4),
                    started_at=t_start,
                    finished_at=time.time(),
                    metadata=task.metadata,
                    payload=payload,
                    error=None,
                )
            )
        except Exception:
            duration_s = time.perf_counter() - t_perf
            tb = traceback.format_exc()
            result_queue.put(
                GPUTaskResult(
                    task_id=task.task_id,
                    status="failed",
                    gpu_id=gpu_id,
                    worker_slot=worker_slot,
                    device=device_str,
                    pid=pid,
                    duration_s=round(duration_s, 4),
                    started_at=t_start,
                    finished_at=time.time(),
                    metadata=task.metadata,
                    payload=None,
                    error=tb,
                )
            )


class GPUQueueScheduler:
    """Multi-GPU task scheduler distributing independent MARL tasks across 4x RTX 3090."""

    def __init__(
        self,
        workers_per_gpu: int = 3,
        gpu_ids: Optional[Sequence[int]] = None,
        output_dir: Path | str = PROJECT_ROOT / "results" / "raw",
        suite_name: str = "suite",
        verbose: bool = True,
    ) -> None:
        if workers_per_gpu < 1:
            raise ValueError(f"workers_per_gpu must be >= 1, got {workers_per_gpu}")
        self.workers_per_gpu = int(workers_per_gpu)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.suite_name = str(suite_name)
        self.verbose = bool(verbose)

        self.gpus: List[GPUDeviceInfo] = detect_gpus(gpu_ids)
        self.use_cpu_fallback = len(self.gpus) == 0

    def build_worker_slots(self, max_slots: Optional[int] = None) -> List[Tuple[int, int, str]]:
        """Build round-robin (gpu_id, slot_idx, device_str) list so load balances evenly."""
        if self.use_cpu_fallback:
            slots = [(-1, s, "cpu") for s in range(self.workers_per_gpu)]
        else:
            slots = []
            for slot_idx in range(self.workers_per_gpu):
                for g in self.gpus:
                    slots.append((g.gpu_id, slot_idx, g.device))
        if max_slots is not None and max_slots > 0:
            return slots[: min(len(slots), int(max_slots))]
        return slots

    def save_hardware_manifest(self) -> Path:
        """Persist detected GPU hardware info to results/raw/gpu_hardware_info.json."""
        manifest_path = self.output_dir / "gpu_hardware_info.json"
        data = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "num_gpus": len(self.gpus),
            "workers_per_gpu": self.workers_per_gpu,
            "max_concurrent_processes": len(self.build_worker_slots()),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpus": [dataclasses.asdict(g) for g in self.gpus],
        }
        atomic_write_json(manifest_path, data)
        return manifest_path

    def run_tasks(
        self,
        tasks: Sequence[GPUTask],
        sort_by_priority: bool = True,
        fail_fast: bool = False,
        on_result: Optional[Callable[[GPUTaskResult], None]] = None,
    ) -> List[GPUTaskResult]:
        """Execute all GPUTask items concurrently across the multi-GPU worker pool."""
        total_tasks = len(tasks)
        if total_tasks == 0:
            return []

        ordered_tasks = list(tasks)
        if sort_by_priority:
            ordered_tasks.sort(key=lambda t: float(t.priority), reverse=True)

        slots = self.build_worker_slots(max_slots=total_tasks)
        if self.verbose:
            gpu_desc = (
                ", ".join(f"{g.device} ({g.name}, {g.free_memory_mb:.0f}/{g.total_memory_mb:.0f} MB free)" for g in self.gpus)
                if self.gpus
                else "CPU fallback"
            )
            print(
                f"[GPUQueue:{self.suite_name}] Detected GPUs: {gpu_desc}\n"
                f"[GPUQueue:{self.suite_name}] Dispatching {total_tasks} tasks across "
                f"{len(slots)} concurrent worker processes ({self.workers_per_gpu}/GPU)...",
                flush=True,
            )

        ctx = mp.get_context("spawn")
        task_q = ctx.Queue()
        result_q = ctx.Queue()

        for t in ordered_tasks:
            task_q.put(t)
        for _ in slots:
            task_q.put(None)

        procs: List[mp.Process] = []
        for gpu_id, slot_idx, dev_str in slots:
            p = ctx.Process(
                target=_persistent_gpu_worker,
                args=(gpu_id, slot_idx, dev_str, task_q, result_q),
                daemon=False,
            )
            p.start()
            procs.append(p)

        results: List[GPUTaskResult] = []
        status_log_path = self.output_dir / f"queue_manifest_{self.suite_name}.json"
        suite_t0 = time.perf_counter()

        try:
            while len(results) < total_tasks:
                try:
                    res: GPUTaskResult = result_q.get(timeout=2.0)
                except queue.Empty:
                    alive = any(p.is_alive() for p in procs)
                    if not alive and result_q.empty():
                        raise RuntimeError(
                            f"All GPU worker processes exited prematurely after {len(results)}/{total_tasks} tasks."
                        )
                    continue

                results.append(res)
                if on_result is not None:
                    on_result(res)

                elapsed = time.perf_counter() - suite_t0
                if self.verbose:
                    tag = "OK" if res.status == "success" else "FAIL"
                    print(
                        f"[GPUQueue:{self.suite_name}] [{len(results):3d}/{total_tasks:3d}] "
                        f"{tag:4s} | {res.device:6s} (slot {res.worker_slot}) | "
                        f"{res.task_id} | task={res.duration_s:.1f}s | wall={elapsed:.1f}s",
                        flush=True,
                    )
                    if res.status != "success" and res.error:
                        print(f"--- ERROR in {res.task_id} ---\n{res.error}", file=sys.stderr, flush=True)

                # Stream real-time execution manifest to results/raw/
                per_gpu_counts: Dict[str, int] = {}
                for r in results:
                    per_gpu_counts[r.device] = per_gpu_counts.get(r.device, 0) + 1

                manifest = {
                    "suite_name": self.suite_name,
                    "completed_tasks": len(results),
                    "total_tasks": total_tasks,
                    "wall_elapsed_s": round(elapsed, 3),
                    "per_device_completed": per_gpu_counts,
                    "failed_tasks": [r.task_id for r in results if r.status != "success"],
                    "tasks": [
                        {
                            "task_id": r.task_id,
                            "status": r.status,
                            "device": r.device,
                            "worker_slot": r.worker_slot,
                            "pid": r.pid,
                            "duration_s": r.duration_s,
                            "metadata": r.metadata,
                            "error": r.error,
                        }
                        for r in results
                    ],
                }
                atomic_write_json(status_log_path, manifest)

                if fail_fast and res.status != "success":
                    break
        finally:
            for p in procs:
                p.join(timeout=5.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=2.0)

        failed = [r for r in results if r.status != "success"]
        if failed:
            failed_ids = ", ".join(r.task_id for r in failed)
            raise RuntimeError(
                f"{len(failed)}/{total_tasks} GPU tasks failed in suite {self.suite_name!r}: {failed_ids}"
            )

        # Preserve input task ordering in returned list
        order_map = {t.task_id: idx for idx, t in enumerate(tasks)}
        results.sort(key=lambda r: order_map.get(r.task_id, 0))
        return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="4x RTX 3090 Multi-GPU Concurrent Experiment Queue Scheduler"
    )
    parser.add_argument(
        "--suite",
        nargs="+",
        default=["all"],
        choices=["all", "exp1", "exp2", "exp3", "exp4", "exp5"],
        help="Experiment script(s) to execute.",
    )
    parser.add_argument(
        "--workers-per-gpu",
        type=int,
        default=3,
        help="Concurrent MARL worker processes per RTX 3090 GPU (default: 3 -> 12 total).",
    )
    parser.add_argument(
        "--gpus",
        nargs="*",
        type=int,
        default=None,
        help="Optional explicit GPU indices (default: auto-detect all GPUs cuda:0..cuda:3).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 1024, 2026],
        help="Random seeds for multi-seed statistical runs.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "results" / "raw"),
        help="Output directory for raw CSV/JSON experiment artifacts.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only detect GPUs, write hardware manifest JSON, and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    sched = GPUQueueScheduler(
        workers_per_gpu=args.workers_per_gpu,
        gpu_ids=args.gpus,
        output_dir=out_dir,
        suite_name="master",
    )
    hw_path = sched.save_hardware_manifest()
    print(f"[GPUQueue] Hardware manifest written to {hw_path}", flush=True)
    for g in sched.gpus:
        print(
            f"  - {g.device}: {g.name} | VRAM {g.free_memory_mb:.0f}/{g.total_memory_mb:.0f} MiB free | CC {g.compute_capability}",
            flush=True,
        )

    if args.check_only:
        return 0

    selected = (
        ["exp1", "exp2", "exp3", "exp4", "exp5"]
        if "all" in args.suite
        else list(dict.fromkeys(args.suite))
    )

    t0 = time.perf_counter()
    summary_records: List[Dict[str, Any]] = []

    for exp_key in selected:
        exp_t0 = time.perf_counter()
        print(f"\n{'=' * 76}\n[GPUQueue] Launching {exp_key.upper()} ...\n{'=' * 76}", flush=True)
        if exp_key == "exp1":
            from scripts import exp1_convergence
            exp1_convergence.run_exp1(
                seeds=args.seeds,
                workers_per_gpu=args.workers_per_gpu,
                gpu_ids=args.gpus,
                output_dir=out_dir,
            )
        elif exp_key == "exp2":
            from scripts import exp2_ececm_ablation
            exp2_ececm_ablation.run_exp2(
                seeds=args.seeds,
                workers_per_gpu=args.workers_per_gpu,
                gpu_ids=args.gpus,
                output_dir=out_dir,
            )
        elif exp_key == "exp3":
            from scripts import exp3_battery_sweep
            exp3_battery_sweep.run_exp3(
                seeds=args.seeds,
                workers_per_gpu=args.workers_per_gpu,
                gpu_ids=args.gpus,
                output_dir=out_dir,
            )
        elif exp_key == "exp4":
            from scripts import exp4_agv_scalability
            exp4_agv_scalability.run_exp4(
                seeds=args.seeds,
                workers_per_gpu=args.workers_per_gpu,
                gpu_ids=args.gpus,
                output_dir=out_dir,
            )
        elif exp_key == "exp5":
            from scripts import exp5_latency_benchmark
            exp5_latency_benchmark.run_exp5(
                gpu_ids=args.gpus,
                output_dir=out_dir,
            )
        exp_dt = time.perf_counter() - exp_t0
        summary_records.append({"experiment": exp_key, "duration_s": round(exp_dt, 3)})
        print(f"[GPUQueue] Completed {exp_key.upper()} in {exp_dt:.1f}s.", flush=True)

    total_dt = time.perf_counter() - t0
    atomic_write_json(
        out_dir / "master_suite_summary.json",
        {
            "selected_experiments": selected,
            "seeds": list(args.seeds),
            "workers_per_gpu": args.workers_per_gpu,
            "total_duration_s": round(total_dt, 3),
            "experiments": summary_records,
        },
    )
    print(f"\n[GPUQueue] ALL SELECTED EXPERIMENTS COMPLETED IN {total_dt:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
