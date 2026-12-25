# MEC-JTORA: Energy-Controlled Joint Task Offloading and Resource Allocation for MEC-IIoT

<p align="center">
  <b>English</b> | <a href="./README_CN.md">简体中文</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg" alt="PyTorch 2.0+">
  <img src="https://img.shields.io/badge/Target-IEEE%20TNSE-00629B.svg" alt="IEEE TNSE">
</p>

Official simulation and benchmark repository for **MEC-JTORA**, a two-tier framework combining **Energy-Controlled Energy Consumption Modeling (ECECM)** and **World-Model-Enhanced Energy-Efficient Cooperative Multi-Agent Deep Reinforcement Learning (WMEE-CMADRL)** for multi-task, battery-constrained Automated Guided Vehicle (AGV) networks in Industrial IoT (IIoT).

---

## Overview

- **Physical MEC-IIoT Environment**: A $50\,\text{m} \times 50\,\text{m}$ indoor factory workshop with 4 distributed RRUs, Gauss-Markov AGV mobility, 3GPP InF channel fading, $B_T = 20\,\text{MHz}$ orthogonal uplink bandwidth, and a 32-core $85\,\text{GHz}$ industrial MEC server supporting $N = 10 \sim 100$ concurrent AGVs.
- **ECECM Multi-Task Energy Controller**: Couples warm-started damped Gauss-Newton nonlinear least squares (NLLS) with an online 11-feature LightGBM residual corrector and reserve-protected feasibility fallback to allocate tight per-task energy budgets $\bar{E}_{n,m}$.
- **WMEE-CMADRL**: Uses Multi-Agent Shared Critic (MASC) centralized training with mean-field peer context and a decentralized, zero-communication World-Model MPC Planner ($K=16, H=3$) for real-time offloading, transmit power, and local CPU DVFS control.
- **Baselines Included**: `EE-CMADRL`, `MADDPG`, `MAPPO`, `MADDQN`, `MADQN`, `Greedy` (STEC), `EEA`, and Lyapunov Drift-Plus-Penalty (`L-DPP`).

---

## Repository Structure

```text
.
├── configs/
│   └── default.yaml                 # Physical workshop, ECECM, L-DPP & MARL hyperparameters
├── mec_jtora/
│   ├── constants.py                 # Physical constants and unit conversions
│   ├── envs/                        # MEC-IIoT simulator, Gauss-Markov mobility & feasibility projection
│   ├── energy_control/              # ECECM (NLLS + LightGBM), EEA, L-DPP & STEC controllers
│   ├── models/                      # 4-layer Actor, MASC Critic & Context-Conditioned World Model
│   ├── algos/                       # WMEE-CMADRL, MPC Planner, MADDPG, MAPPO, MADDQN/MADQN, Greedy
│   └── utils/                       # Sustained settling-time convergence detector & metrics
├── scripts/
│   ├── run_gpu_queue.py             # Multi-GPU concurrent task scheduler
│   ├── exp1_convergence.py          # Exp 1: MARL convergence comparison (Fig. 4)
│   ├── exp2_ececm_ablation.py       # Exp 2: ECECM accuracy, parameter evolution & ablation (Fig. 5)
│   ├── exp3_battery_sweep.py        # Exp 3: 50–100 J battery sweep & fallback ablation (Fig. 6–8)
│   ├── exp4_agv_scalability.py      # Exp 4: N = 10–100 AGV fleet scalability (Fig. 9)
│   ├── exp5_latency_benchmark.py    # Exp 5: Online CPU/GPU inference latency benchmark
│   └── plot_all.py                  # IEEE publication-grade PDF/PNG figure generator
├── results/
│   └── figures/                     # Pre-generated vector PDFs and 300-DPI PNG figures
├── tests/                           # Unit and integration tests (21 test cases)
└── pyproject.toml
```

---

## Installation

Python **3.10+** and a CUDA-capable GPU (optional; CPU execution is also supported) are recommended.

```bash
git clone <your-repo-url>
cd <your-repo-name>
pip install -e .
```

Verify the installation by running the test suite:

```bash
pytest -q tests/
```

---

## Reproducing Experiments & Figures

Running the experiment scripts automatically creates `results/raw/` and saves all trajectories, checkpoints, and aggregated CSV/JSON metrics. Multi-GPU scheduling is handled automatically via `--gpus` and `--workers-per-gpu`.

```bash
# 1. MARL convergence comparison across 3 seeds (Fig. 4)
python scripts/exp1_convergence.py --gpus 0 1 2 3 --workers-per-gpu 3

# 2. ECECM energy prediction accuracy, parameter evolution & ablation (Fig. 5 & Fig. 5-Extra)
python scripts/exp2_ececm_ablation.py --gpus 0 1 2 3 --workers-per-gpu 3

# 3. Battery budget sweep (50–100 J) & fallback ablation (Fig. 6, Fig. 7, Fig. 8)
python scripts/exp3_battery_sweep.py --gpus 0 1 2 3 --workers-per-gpu 3

# 4. Large-scale AGV scalability from N = 10 to N = 100 (Fig. 9)
python scripts/exp4_agv_scalability.py --gpus 0 1 2 3 --workers-per-gpu 3

# 5. Online single-step CPU/GPU latency benchmark (1,000 continuous slots)
python scripts/exp5_latency_benchmark.py --gpus 0

# 6. Regenerate all publication figures in results/figures/
python scripts/plot_all.py
```

> **Note**: For single-GPU or quick local runs, pass `--gpus 0 --workers-per-gpu 1` (or omit `--gpus` to auto-detect available devices).

---

## Key Results & Figures

Pre-rendered figures are available in [`results/figures/`](results/figures/):

| Figure | File | Highlight (3-Seed Mean, Seeds `42, 1024, 2026`) |
| :--- | :--- | :--- |
| **Fig. 4** | [`fig4_convergence.png`](results/figures/fig4_convergence.png) | `WMEE-CMADRL` settles at **Ep. 72** (**60.7%–95.3%** faster than `EE-CMADRL`, `MADDPG`, `MAPPO`, `MADDQN`, `MADQN`) with highest steady-state return (**190.34**) and System EE (**19.08 MB/J**). |
| **Fig. 5** | [`fig5_ececm_prediction.png`](results/figures/fig5_ececm_prediction.png) | `Full ECECM` achieves **$R^2 = 0.9770$**, **MAE = 1.91 mJ** (**-93.8%** vs. w/o Error Correction), and **RMSE = 6.07 mJ** (**-84.9%**). |
| **Fig. 5-Extra** | [`fig5_extra_ececm_ablation_and_params.png`](results/figures/fig5_extra_ececm_ablation_and_params.png) | Online convergence of $(\alpha_m, \beta_m, \kappa_m)$ over 2,500 continuous slots and dual prediction/EE ablation. |
| **Fig. 6–8** | [`fig6`](results/figures/fig6_completed_tasks_vs_battery.png) / [`fig7`](results/figures/fig7_allocated_energy_distribution.png) / [`fig8`](results/figures/fig8_ee_vs_battery.png) | At **100 J**, `MEC-JTORA + WMEE-CMADRL` completes **1589.68 MB** (**16.07 MB/J**), outperforming `w/o ErrCorr` (+16.1%), `EEA` (+29.7%), `L-DPP` baselines (+30.1%–48.1%), and `Greedy` (+159.2%). |
| **Fig. 9** | [`fig9_scalability_agvs.png`](results/figures/fig9_scalability_agvs.png) | Smooth scaling from $N=10$ (**15.98 MB/J**) to $N=100$ (**0.6100 MB/J**, **453.68 MB**), leading all 9 baselines across fleet sizes while avoiding myopic stampede collapse. |
| **Latency** | `exp5_latency_benchmark.py` | End-to-end per-slot decision + ECECM update takes **7.72 ms** (1-thread CPU) / **7.62 ms** (RTX 3090) at $(K=16, H=3)$ — **< 8%** of the 100 ms task deadline. |

---
