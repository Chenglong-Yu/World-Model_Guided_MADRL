# MEC-JTORA：面向多任务 MEC-IIoT 的能量受控联合任务卸载与资源分配框架

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg" alt="PyTorch 2.0+">
  <img src="https://img.shields.io/badge/Target-IEEE%20TNSE-00629B.svg" alt="IEEE TNSE">
</p>

本仓库为 **MEC-JTORA**（**ECECM + WMEE-CMADRL**）的官方仿真与实验复现代码库，面向工业物联网（IIoT）车间中电池能量受限的多任务自动导引车（AGV）网络，实现在线多任务能量控制与零通信分布式联合卸载/资源分配。

---

## 核心特性

- **工业 MEC-IIoT 物理仿真环境**：$50\,\text{m} \times 50\,\text{m}$ 室内工厂车间，包含 4 个分布式 RRU、Gauss-Markov AGV 移动模型、3GPP InF 信道衰落、$B_T = 20\,\text{MHz}$ 正交上行总带宽与 32 核 $85\,\text{GHz}$ 多核边缘服务器，支持 $N = 10 \sim 100$ 台 AGV 并发竞争仿真。
- **ECECM 在线多任务能量控制器**：融合热启动阻尼 Gauss-Newton 非线性最小二乘（NLLS）、11 维本地已知特征 LightGBM 残差修正器与受保护可行域回退机制，为每个任务分配紧致精准的能量预算 $\bar{E}_{n,m}$。
- **WMEE-CMADRL 协同多智能体强化学习**：训练期采用均值场增强的共享 Critic（MASC）中心化训练，执行期通过零通信分布式世界模型 MPC Planner（$K=16, H=3$）实时联合优化卸载模式、发射功率与本地 CPU 频率。
- **完整对比基线**：内置 `EE-CMADRL`、`MADDPG`、`MAPPO`、`MADDQN`、`MADQN`、`Greedy`（STEC）、等额能量分配（`EEA`）及 Lyapunov 漂移加惩罚（`L-DPP`）。

---

## 目录结构

```text
.
├── configs/
│   └── default.yaml                 # 车间物理参数、ECECM、L-DPP 与 MARL 超参数配置
├── mec_jtora/
│   ├── constants.py                 # 物理常量与单位换算约定
│   ├── envs/                        # MEC-IIoT 物理环境、AGV 移动模型与可行域参数化投影
│   ├── energy_control/              # ECECM (NLLS + LightGBM)、EEA、L-DPP 与 STEC 控制器
│   ├── models/                      # 4 层 Actor、MASC 共享 Critic 与竞争上下文世界模型
│   ├── algos/                       # WMEE-CMADRL、MPC Planner、MADDPG、MAPPO、MADDQN/MADQN、Greedy
│   └── utils/                       # 持续稳定收敛时间检测与评价指标工具
├── scripts/
│   ├── run_gpu_queue.py             # 多卡并发实验任务队列调度器
│   ├── exp1_convergence.py          # 实验 1：MARL 算法收敛性对比（Fig. 4）
│   ├── exp2_ececm_ablation.py       # 实验 2：ECECM 预测精度、参数在线演化与消融（Fig. 5）
│   ├── exp3_battery_sweep.py        # 实验 3：50–100 J 电池预算扫描与回退消融（Fig. 6–8）
│   ├── exp4_agv_scalability.py      # 实验 4：N = 10–100 大规模 AGV 扩展性测试（Fig. 9）
│   ├── exp5_latency_benchmark.py    # 实验 5：单步在线 CPU/GPU 推理与更新时延评测
│   └── plot_all.py                  # IEEE 出版级矢量 PDF 与 300 DPI PNG 图表生成脚本
├── results/
│   └── figures/                     # 已生成的出版级矢量 PDF 与 PNG 实验图表
├── tests/                           # 单元测试与物理/算法机制校验（共 21 项）
└── pyproject.toml
```

---

## 环境安装

建议使用 **Python 3.10+** 与支持 CUDA 的 GPU 环境（同时兼容纯 CPU 运行）：

```bash
git clone <your-repo-url>
cd <your-repo-name>
pip install -e .
```

运行单元测试验证环境与核心物理/算法模块：

```bash
pytest -q tests/
```

---

## 实验复现与图表生成

运行以下实验脚本会自动创建 `results/raw/` 目录并输出训练曲线、模型权重及汇总 CSV/JSON 数据；脚本内置多卡并行调度，可通过 `--gpus` 与 `--workers-per-gpu` 灵活指定硬件资源：

```bash
# 1. 6 种 MARL 算法 3 随机种子收敛对比（Fig. 4）
python scripts/exp1_convergence.py --gpus 0 1 2 3 --workers-per-gpu 3

# 2. ECECM 能耗预测精度、参数在线演化与误差修正消融（Fig. 5 & Fig. 5-Extra）
python scripts/exp2_ececm_ablation.py --gpus 0 1 2 3 --workers-per-gpu 3

# 3. 50–100 J 多电池预算对比与受保护回退消融（Fig. 6、Fig. 7、Fig. 8）
python scripts/exp3_battery_sweep.py --gpus 0 1 2 3 --workers-per-gpu 3

# 4. N = 10 ~ 100 大规模 AGV 并发扩展性测试（Fig. 9）
python scripts/exp4_agv_scalability.py --gpus 0 1 2 3 --workers-per-gpu 3

# 5. 1000 连续时隙单步在线推理与更新时延实测（CPU 单核 & GPU）
python scripts/exp5_latency_benchmark.py --gpus 0

# 6. 基于实验结果重新绘制全部矢量图表至 results/figures/
python scripts/plot_all.py
```

> **提示**：单卡或本地轻量测试时可使用 `--gpus 0 --workers-per-gpu 1`（或省略 `--gpus` 自动检测可用设备）。

---

## 主要实验结果与图表

仓库已在 [`results/figures/`](results/figures/) 中附带完整高清结果图：

| 图号 | 文件链接 | 核心结果摘要（3 随机种子均值，Seeds `42, 1024, 2026`） |
| :--- | :--- | :--- |
| **Fig. 4** | [`fig4_convergence.png`](results/figures/fig4_convergence.png) | `WMEE-CMADRL` 在 **Ep. 72** 稳定收敛（较其余 5 种基线提速 **60.7% ~ 95.3%**），取得最高稳态回报（**190.34**）与系统能效（**19.08 MB/J**）。 |
| **Fig. 5** | [`fig5_ececm_prediction.png`](results/figures/fig5_ececm_prediction.png) | `Full ECECM` 在未见测试集上达到 **$R^2 = 0.9770$**、**MAE = 1.91 mJ**（较无误差修正降低 **93.8%**）、**RMSE = 6.07 mJ**（降低 **84.9%**）。 |
| **Fig. 5-Extra** | [`fig5_extra_ececm_ablation_and_params.png`](results/figures/fig5_extra_ececm_ablation_and_params.png) | 连续 2,500 时隙车间移动下参数 $(\alpha_m, \beta_m, \kappa_m)$ 在线收敛演化，以及误差修正对下游系统能效的消融对比。 |
| **Fig. 6–8** | [`fig6`](results/figures/fig6_completed_tasks_vs_battery.png) / [`fig7`](results/figures/fig7_allocated_energy_distribution.png) / [`fig8`](results/figures/fig8_ee_vs_battery.png) | 在 **100 J** 预算下完成数据量达 **1589.68 MB**（能效 **16.07 MB/J**），显著领先 `w/o ErrCorr`（+16.1%）、`EEA`（+29.7%）、`L-DPP` 系列（+30.1% ~ +48.1%）及 `Greedy`（+159.2%）。 |
| **Fig. 9** | [`fig9_scalability_agvs.png`](results/figures/fig9_scalability_agvs.png) | 车队规模从 $N=10$（**15.98 MB/J**）扩展至 $N=100$（**0.6100 MB/J**，完成 **453.68 MB**）全程平滑递减且全面领先，避免短视贪心的并发踩踏崩溃。 |
| **实时时延** | `exp5_latency_benchmark.py` | 默认配置 $(K=16, H=3)$ 含 ECECM 在线更新的端到端单步时延在单核 CPU 上仅 **7.72 ms**（RTX 3090 上 **7.62 ms**），低于 100 ms 截止期的 **8%**。 |

---
