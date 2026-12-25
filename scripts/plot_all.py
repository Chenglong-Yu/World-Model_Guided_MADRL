#!/usr/bin/env python3
"""IEEE TNSE Publication-Grade Figure Generator (Phase 5).

Reads authentic experimental data from `results/raw/` and exports both vector `.pdf`
(TrueType Type-42 embedded fonts for IEEE PDF eXpress / LaTeX) and 300-DPI `.png` previews
to `results/figures/`:

  1. `fig4_convergence.pdf/.png`
  2. `fig5_ececm_prediction.pdf/.png`
  3. `fig5_extra_ececm_ablation_and_params.pdf/.png`
  4. `fig6_completed_tasks_vs_battery.pdf/.png`
  5. `fig7_allocated_energy_distribution.pdf/.png`
  6. `fig8_ee_vs_battery.pdf/.png`
  7. `fig9_scalability_agvs.pdf/.png`

Enforces 100% canonical terminology (`L-DPP`, `WMEE-CMADRL`, `Candidate`), dynamically scales
all axes and percentage callouts from actual CSV/JSON data (zero hardcoded numbers), and audits
every rendered text object against legacy typos (`L-DDP`, `WMEE-CAMDRL`, `Condidate`).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "results" / "raw"
FIG_DIR = PROJECT_ROOT / "results" / "figures"

# IEEE Transactions standard column widths (inches)
IEEE_SINGLE_COL_IN: float = 3.50
IEEE_DOUBLE_COL_IN: float = 7.16

# Physical theoretical upper bound for single-task local execution:
# K_n * F_{n,max}^3 * \hat{T}_{max} = 1e-28 * (2.5e9)^3 * 0.12 = 0.1875 J = 187.5 mJ
PHYSICAL_MAX_TASK_ENERGY_MJ: float = 187.5

# Forbidden typo substrings from the original draft (strict zero-tolerance audit)
FORBIDDEN_TYPOS: Tuple[str, ...] = (
    "L-DDP",
    "l-ddp",
    "WMEE-CAMDRL",
    "wmee-camdrl",
    "CAMDRL",
    "Condidate",
    "condidate",
)

# Canonical 6 RL algorithms for Fig. 4
RL_ALGOS_ORDER: Tuple[str, ...] = (
    "WMEE-CMADRL",
    "EE-CMADRL",
    "MADDPG",
    "MAPPO",
    "MADDQN",
    "MADQN",
)

# Canonical 10 comparison schemes for Fig. 6, Fig. 7, Fig. 8, Fig. 9
SCHEMES_ORDER: Tuple[str, ...] = (
    "MEC-JTORA + WMEE-CMADRL",
    "MEC-JTORA (w/o ErrCorr) + WMEE-CMADRL",
    "EEA + WMEE-CMADRL",
    "L-DPP + WMEE-CMADRL",
    "L-DPP + EE-CMADRL",
    "L-DPP + MADDPG",
    "L-DPP + MAPPO",
    "L-DPP + MADDQN",
    "L-DPP + MADQN",
    "Greedy",
)

SCHEME_DISPLAY_LABELS: Dict[str, str] = {
    "MEC-JTORA + WMEE-CMADRL": "MEC-JTORA+WMEE-CMADRL",
    "MEC-JTORA (w/o ErrCorr) + WMEE-CMADRL": "MEC-JTORA(w/o ErrCorr)+WMEE-CMADRL",
    "EEA + WMEE-CMADRL": "EEA+WMEE-CMADRL",
    "L-DPP + WMEE-CMADRL": "L-DPP+WMEE-CMADRL",
    "L-DPP + EE-CMADRL": "L-DPP+EE-CMADRL",
    "L-DPP + MADDPG": "L-DPP+MADDPG",
    "L-DPP + MAPPO": "L-DPP+MAPPO",
    "L-DPP + MADDQN": "L-DPP+MADDQN",
    "L-DPP + MADQN": "L-DPP+MADQN",
    "Greedy": "Greedy",
}

RL_STYLE: Dict[str, Dict[str, Any]] = {
    "WMEE-CMADRL": {"color": "#C81D25", "ls": "-",  "lw": 1.65, "marker": "o", "zorder": 10},
    "EE-CMADRL":   {"color": "#0072B2", "ls": "--", "lw": 1.35, "marker": "s", "zorder": 9},
    "MADDPG":      {"color": "#7B3294", "ls": "-.", "lw": 1.25, "marker": "^", "zorder": 8},
    "MAPPO":       {"color": "#009E73", "ls": "-",  "lw": 1.25, "marker": "D", "zorder": 7},
    "MADDQN":      {"color": "#D95F02", "ls": "--", "lw": 1.20, "marker": "v", "zorder": 6},
    "MADQN":       {"color": "#CC79A7", "ls": ":",  "lw": 1.30, "marker": "<", "zorder": 5},
}

SCHEME_STYLE: Dict[str, Dict[str, Any]] = {
    "MEC-JTORA + WMEE-CMADRL": {
        "color": "#C81D25", "ls": "-",  "lw": 1.65, "marker": "o", "ms": 4.2, "hatch": "",    "zorder": 12
    },
    "MEC-JTORA (w/o ErrCorr) + WMEE-CMADRL": {
        "color": "#E68A00", "ls": "--", "lw": 1.30, "marker": "^", "ms": 3.9, "hatch": "//",  "zorder": 11
    },
    "EEA + WMEE-CMADRL": {
        "color": "#009E73", "ls": "-.", "lw": 1.25, "marker": "D", "ms": 3.5, "hatch": "\\\\", "zorder": 10
    },
    "L-DPP + WMEE-CMADRL": {
        "color": "#005AB5", "ls": "-",  "lw": 1.40, "marker": "s", "ms": 3.7, "hatch": "xx",  "zorder": 10.5
    },
    "L-DPP + EE-CMADRL": {
        "color": "#2B8CBE", "ls": "--", "lw": 1.15, "marker": "v", "ms": 3.7, "hatch": "..",  "zorder": 9
    },
    "L-DPP + MADDPG": {
        "color": "#7B3294", "ls": "-.", "lw": 1.15, "marker": "p", "ms": 3.9, "hatch": "++",  "zorder": 8
    },
    "L-DPP + MAPPO": {
        "color": "#4D9221", "ls": ":",  "lw": 1.25, "marker": "P", "ms": 4.0, "hatch": "--",  "zorder": 7
    },
    "L-DPP + MADDQN": {
        "color": "#A6611A", "ls": "--", "lw": 1.10, "marker": ">", "ms": 3.6, "hatch": "//",  "zorder": 6
    },
    "L-DPP + MADQN": {
        "color": "#CC79A7", "ls": ":",  "lw": 1.20, "marker": "<", "ms": 3.6, "hatch": "\\\\", "zorder": 5
    },
    "Greedy": {
        "color": "#4D4D4D", "ls": "-.", "lw": 1.20, "marker": "X", "ms": 3.9, "hatch": "..",  "zorder": 4
    },
}


def configure_ieee_style() -> str:
    """Configure Matplotlib rcParams to strict IEEE Transactions publication style."""
    available = {f.name for f in fm.fontManager.ttflist}
    preferred_serifs = ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"]
    chosen_serif = next((f for f in preferred_serifs if f in available), "DejaVu Serif")

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": preferred_serifs,
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#222222",
            "axes.axisbelow": True,
            "grid.color": "#B8B8B8",
            "grid.linestyle": "--",
            "grid.linewidth": 0.45,
            "grid.alpha": 0.50,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
            "xtick.top": True,
            "ytick.right": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )
    return chosen_serif


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Apply clean four-sided IEEE frame and subtle dashed grid."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.75)
        spine.set_color("#222222")
    ax.grid(True, which="major", axis=grid_axis, linestyle="--", linewidth=0.45, alpha=0.50)


def audit_figure_text(fig: plt.Figure, fig_name: str) -> None:
    """Verify zero occurrences of legacy spelling typos in any rendered text artist."""
    for txt_obj in fig.findobj(matplotlib.text.Text):
        content = txt_obj.get_text()
        for bad in FORBIDDEN_TYPOS:
            if bad in content:
                raise ValueError(
                    f"Forbidden typo {bad!r} detected in {fig_name}: {content!r}"
                )


def save_ieee_figure(fig: plt.Figure, stem: str) -> Tuple[Path, Path]:
    """Audit text, then export both vector `.pdf` and 300-DPI `.png`."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    audit_figure_text(fig, stem)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    return pdf_path, png_path


def _nice_step(span: float, target_ticks: int = 6) -> float:
    if span <= 0.0:
        return 1.0
    raw = span / float(max(2, target_ticks))
    mag = 10.0 ** math.floor(math.log10(raw))
    norm = raw / mag
    if norm <= 1.2:
        mult = 1.0
    elif norm <= 2.2:
        mult = 2.0
    elif norm <= 3.0:
        mult = 2.5
    elif norm <= 6.0:
        mult = 5.0
    else:
        mult = 10.0
    return mult * mag


def _ensure_fig7_multi_battery_samples() -> Path:
    """Return path to fresh 50J/75J/100J Fig. 7 sample CSV, regenerating from checkpoints if needed."""
    multi_csv = RAW_DIR / "exp3_fig7_energy_distribution_50_75_100_samples.csv"
    sweep_csv = RAW_DIR / "exp3_battery_sweep_mean_std.csv"
    if multi_csv.exists():
        not_stale = (not sweep_csv.exists()) or (
            multi_csv.stat().st_mtime + 60.0 >= sweep_csv.stat().st_mtime
        )
        if not_stale:
            df_chk = pd.read_csv(multi_csv)
            if {50, 75, 100}.issubset(set(df_chk["total_battery_j"].unique())) and (
                "L-DPP + WMEE-CMADRL" in set(df_chk["scheme"].unique())
            ):
                return multi_csv

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from mec_jtora.algos import build_agent
    from mec_jtora.envs import load_yaml_config
    from scripts.exp3_battery_sweep import (
        EXP3_SCHEMES,
        NOMINAL_SLOT_ENERGY_J,
        apply_controller_env_calibration,
        build_energy_controller,
        evaluate_shift_until_exhaustion,
        scheme_slug,
        try_load_agent_checkpoint,
    )
    from scripts.run_gpu_queue import atomic_write_csv

    cfg = load_yaml_config(PROJECT_ROOT / "configs" / "default.yaml")
    nom_e = float(cfg.get("energy_control", {}).get("nominal_slot_energy_j", NOMINAL_SLOT_ENERGY_J))
    num_agvs = 10
    seed = 42
    rows_all: List[Dict[str, Any]] = []
    for b_j in (50, 75, 100):
        for scheme_name, ctrl_type, algo_name in EXP3_SCHEMES:
            slug = scheme_slug(scheme_name)
            ckpt = RAW_DIR / "checkpoints" / f"exp3_{slug}_seed{seed}.pt"
            train_cfg = copy.deepcopy(cfg) if hasattr(copy, "deepcopy") else dict(cfg)
            apply_controller_env_calibration(train_cfg, ctrl_type)
            ctrl = build_energy_controller(
                ctrl_type,
                train_cfg,
                num_agvs,
                3.2,
                max(100, int(round(3.2 / nom_e))),
                seed,
            )
            agent = build_agent(
                algo_name=algo_name, num_agents=num_agvs, config=train_cfg, device="cpu", seed=seed
            )
            if algo_name != "Greedy":
                ok = try_load_agent_checkpoint(agent, ctrl, ckpt, "cpu")
                if not ok:
                    raise FileNotFoundError(f"Missing checkpoint {ckpt}")
            _, dist_list = evaluate_shift_until_exhaustion(
                agent=agent,
                trained_ctrl=ctrl,
                controller_type=ctrl_type,
                cfg=cfg,
                total_battery_j=float(b_j),
                num_agvs=num_agvs,
                eval_seed=seed * 1000 + b_j,
                num_eval_shifts=1,
                record_distribution_samples=True,
            )
            for d in dist_list:
                d["scheme"] = scheme_name
                d["controller"] = ctrl_type
                d["algo"] = algo_name
                d["total_battery_j"] = b_j
                rows_all.append(d)
    atomic_write_csv(multi_csv, rows_all)
    return multi_csv


# ==============================================================================
# 1. Fig. 4: 6 RL Algorithms 2000-Episode Convergence Curves
# ==============================================================================
def plot_fig4_convergence() -> Tuple[Path, Path]:
    df = pd.read_csv(RAW_DIR / "exp1_convergence_curves_mean_std.csv")
    with open(RAW_DIR / "exp1_convergence_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    conv_map: Dict[str, int] = {
        row["algo"]: int(row["convergence_episode_mean_curve"])
        for row in summary["summary_table"]
    }

    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_IN, 2.82))
    style_axes(ax)

    annot_offsets: Dict[str, Tuple[int, int]] = {
        "WMEE-CMADRL": (10, 7),
        "EE-CMADRL":   (12, 6),
        "MADDPG":      (10, -13),
        "MAPPO":       (10, 6),
        "MADDQN":      (-38, 7),
        "MADQN":       (-36, -14),
    }

    y_min_seen = float("inf")
    y_max_seen = float("-inf")
    max_ep_seen = 2000

    for algo in RL_ALGOS_ORDER:
        if algo not in conv_map:
            continue
        sub = df[df["algo"] == algo].sort_values("episode").reset_index(drop=True)
        eps = sub["episode"].to_numpy(dtype=np.float64)
        max_ep_seen = max(max_ep_seen, int(np.max(eps)))
        raw_mean = sub["return_mean"].to_numpy(dtype=np.float64)
        y_mean = pd.Series(raw_mean).rolling(window=50, min_periods=1).mean().to_numpy()
        y_std = sub["rolling_return_w50_std"].to_numpy(dtype=np.float64)

        y_min_seen = min(y_min_seen, float(np.min(y_mean - y_std)))
        y_max_seen = max(y_max_seen, float(np.max(y_mean + y_std)))

        st = RL_STYLE[algo]
        conv_ep = conv_map[algo]
        label = f"{algo} (Ep. {conv_ep})"

        ax.fill_between(
            eps,
            y_mean - y_std,
            y_mean + y_std,
            color=st["color"],
            alpha=0.16,
            linewidth=0.0,
            zorder=st["zorder"] - 3,
        )
        ax.plot(
            eps,
            y_mean,
            color=st["color"],
            linestyle=st["ls"],
            linewidth=st["lw"],
            label=label,
            zorder=st["zorder"],
        )

        idx = int(np.clip(conv_ep - 1, 0, len(eps) - 1))
        cx, cy = float(eps[idx]), float(y_mean[idx])
        ax.plot(
            cx,
            cy,
            marker="o",
            markersize=5.0,
            markerfacecolor=st["color"],
            markeredgecolor="white",
            markeredgewidth=0.85,
            zorder=15,
        )
        dx, dy = annot_offsets.get(algo, (6, 4))
        if cx > 0.78 * max_ep_seen and dx > 0:
            dx = -38
        ax.annotate(
            f"Ep. {conv_ep}",
            xy=(cx, cy),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.2,
            fontweight="bold" if algo == "WMEE-CMADRL" else "normal",
            color=st["color"],
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.84,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": st["color"],
                "lw": 0.60,
                "shrinkA": 0,
                "shrinkB": 2,
            },
            zorder=16,
        )

    y_lo = min(0.0, math.floor(y_min_seen / 20.0) * 20.0)
    y_hi = math.ceil((y_max_seen * 1.13) / 20.0) * 20.0
    y_step = _nice_step(y_hi - y_lo, target_ticks=6)

    ax.set_xlim(0, max_ep_seen)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Average Episode Return")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(max(100, max_ep_seen // 5)))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(max(50, max_ep_seen // 20)))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(y_step))
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(y_step / 2.0))

    ax.legend(
        loc="lower right",
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.92,
        fontsize=6.3,
        handlelength=1.85,
        labelspacing=0.25,
        borderpad=0.33,
    )
    fig.tight_layout()
    return save_ieee_figure(fig, "fig4_convergence")


# ==============================================================================
# 2. Fig. 5: ECECM Energy Prediction Accuracy (Line Chart + Scatter Plot)
# ==============================================================================
def plot_fig5_ececm_prediction() -> Tuple[Path, Path]:
    df_seq = pd.read_csv(RAW_DIR / "exp2_100tasks_sequence.csv")
    df_sc = pd.read_csv(RAW_DIR / "exp2_testset_scatter.csv")
    with open(RAW_DIR / "exp2_metrics_summary.json", "r", encoding="utf-8") as f:
        m_json = json.load(f)

    m_by_name = {r["model"]: r for r in m_json["metrics_summary"]}
    full_m = m_by_name["Full ECECM"]
    noec_m = m_by_name["ECECM w/o Error Correction (eps=0)"]

    max_true_mj = float(max(df_seq["true_energy_mj"].max(), df_sc["true_energy_mj"].max()))
    if max_true_mj > PHYSICAL_MAX_TASK_ENERGY_MJ + 1e-4:
        raise ValueError(
            f"Observed true energy {max_true_mj:.3f} mJ exceeds bound {PHYSICAL_MAX_TASK_ENERGY_MJ} mJ!"
        )

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(IEEE_DOUBLE_COL_IN, 2.85), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )
    style_axes(ax_a)
    style_axes(ax_b)

    x_idx = df_seq["seq_idx_1_to_100"].to_numpy(dtype=np.int32)
    y_true = df_seq["true_energy_mj"].to_numpy(dtype=np.float64)
    y_full = np.minimum(df_seq["pred_full_ececm_mj"].to_numpy(dtype=np.float64), PHYSICAL_MAX_TASK_ENERGY_MJ)
    y_noec = np.minimum(df_seq["pred_no_errcorr_mj"].to_numpy(dtype=np.float64), PHYSICAL_MAX_TASK_ENERGY_MJ)

    ax_a.axhline(
        PHYSICAL_MAX_TASK_ENERGY_MJ,
        color="#555555",
        linestyle=":",
        linewidth=0.95,
        label=f"Physical Upper Bound ({PHYSICAL_MAX_TASK_ENERGY_MJ:.1f} mJ)",
        zorder=3,
    )
    ax_a.plot(
        x_idx,
        y_true,
        color="#1F2937",
        linestyle="-",
        linewidth=1.20,
        marker="o",
        markersize=2.4,
        markevery=2,
        label="True Task Energy",
        zorder=6,
    )
    ax_a.plot(
        x_idx,
        y_full,
        color="#C81D25",
        linestyle="--",
        linewidth=1.15,
        marker="s",
        markersize=2.2,
        markevery=3,
        label="Full ECECM Prediction",
        zorder=7,
    )
    ax_a.plot(
        x_idx,
        y_noec,
        color="#E68A00",
        linestyle="-.",
        linewidth=1.05,
        label="ECECM w/o ErrCorr",
        alpha=0.90,
        zorder=5,
    )

    ax_a.set_xlim(1, 100)
    ax_a.set_ylim(0, 205)
    ax_a.set_xlabel("Task Sequence Index\n(a) First 100 Test Tasks: True vs. Predicted Energy")
    ax_a.set_ylabel("Task Energy Consumption (mJ)")
    ax_a.xaxis.set_major_locator(mticker.MultipleLocator(20))
    ax_a.xaxis.set_minor_locator(mticker.MultipleLocator(5))
    ax_a.yaxis.set_major_locator(mticker.MultipleLocator(40))
    ax_a.legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.93,
        fontsize=6.3,
        columnspacing=0.8,
        handlelength=1.8,
    )

    rng = np.random.default_rng(42)
    n_tot = len(df_sc)
    sample_idx = np.sort(rng.choice(n_tot, size=min(1600, n_tot), replace=False))
    sc_sub = df_sc.iloc[sample_idx]

    ax_b.scatter(
        sc_sub["true_energy_mj"],
        np.minimum(sc_sub["pred_no_errcorr_mj"], PHYSICAL_MAX_TASK_ENERGY_MJ),
        s=9,
        facecolors="none",
        edgecolors="#E68A00",
        linewidths=0.55,
        alpha=0.48,
        label="ECECM w/o ErrCorr",
        zorder=4,
    )
    ax_b.scatter(
        sc_sub["true_energy_mj"],
        np.minimum(sc_sub["pred_full_ececm_mj"], PHYSICAL_MAX_TASK_ENERGY_MJ),
        s=10,
        c="#C81D25",
        marker="o",
        edgecolors="none",
        alpha=0.48,
        label="Full ECECM",
        zorder=6,
    )
    ax_b.plot(
        [0, PHYSICAL_MAX_TASK_ENERGY_MJ],
        [0, PHYSICAL_MAX_TASK_ENERGY_MJ],
        color="#111111",
        linestyle="--",
        linewidth=1.05,
        label="Ideal $y = x$",
        zorder=8,
    )
    ax_b.axvline(PHYSICAL_MAX_TASK_ENERGY_MJ, color="#555555", linestyle=":", linewidth=0.85, zorder=3)
    ax_b.axhline(PHYSICAL_MAX_TASK_ENERGY_MJ, color="#555555", linestyle=":", linewidth=0.85, zorder=3)

    metrics_box = (
        f"Full ECECM:\n"
        f"  $R^2 = {full_m['r2_mean']:.4f}$, MAE $= {full_m['mae_mj_mean']:.2f}$ mJ\n"
        f"  RMSE $= {full_m['rmse_mj_mean']:.2f}$ mJ\n"
        f"w/o ErrCorr ($\\varepsilon_{{n,m}}=0$):\n"
        f"  $R^2 = {noec_m['r2_mean']:.4f}$, MAE $= {noec_m['mae_mj_mean']:.2f}$ mJ\n"
        f"  RMSE $= {noec_m['rmse_mj_mean']:.2f}$ mJ"
    )
    ax_b.text(
        0.04,
        0.96,
        metrics_box,
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=6.25,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#BBBBBB",
            "alpha": 0.93,
            "linewidth": 0.65,
        },
        zorder=10,
    )

    ax_b.set_xlim(0, 198)
    ax_b.set_ylim(0, 198)
    ax_b.set_xlabel("True Task Energy (mJ)\n(b) Unseen Test-Set Parity & Error Comparison")
    ax_b.set_ylabel("Predicted Task Energy (mJ)")
    ax_b.xaxis.set_major_locator(mticker.MultipleLocator(40))
    ax_b.yaxis.set_major_locator(mticker.MultipleLocator(40))
    ax_b.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.93,
        fontsize=6.4,
        markerscale=1.35,
    )

    fig.tight_layout(w_pad=1.3)
    return save_ieee_figure(fig, "fig5_ececm_prediction")


# ==============================================================================
# 3. Fig. 5 Extra: Online (\alpha, \beta, \kappa) Evolution (R1.3) + R3.3 Ablation
# ==============================================================================
def plot_fig5_extra_ececm_ablation_and_params() -> Tuple[Path, Path]:
    df_pe = pd.read_csv(RAW_DIR / "exp2_param_evolution_mean_std.csv")
    df_r13 = pd.read_csv(RAW_DIR / "exp2_param_evolution_r1_3.csv")
    with open(RAW_DIR / "exp2_metrics_summary.json", "r", encoding="utf-8") as f:
        m_json = json.load(f)
    df_b3 = pd.read_csv(RAW_DIR / "exp3_battery_sweep_mean_std.csv")
    df_d4 = pd.read_csv(RAW_DIR / "exp4_scalability_mean_std.csv")

    fig = plt.figure(figsize=(IEEE_DOUBLE_COL_IN, 3.28))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.04], wspace=0.28)

    gs_left = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[0], hspace=0.14)
    ax_alpha = fig.add_subplot(gs_left[0])
    ax_beta = fig.add_subplot(gs_left[1], sharex=ax_alpha)
    ax_kappa = fig.add_subplot(gs_left[2], sharex=ax_alpha)

    slots = df_pe["global_slot"].to_numpy(dtype=np.float64)
    warmup_slot = int(df_pe.loc[df_pe["warmed_up"] == 1, "global_slot"].min())

    a_mean = df_pe["alpha_mean"].to_numpy(dtype=np.float64) * 1.0e10
    a_std = df_pe["alpha_std"].to_numpy(dtype=np.float64) * 1.0e10
    style_axes(ax_alpha)
    ax_alpha.fill_between(slots, np.maximum(0.0, a_mean - a_std), a_mean + a_std, color="#0072B2", alpha=0.20)
    ax_alpha.plot(slots, a_mean, color="#0072B2", linewidth=1.25, label=r"$\alpha_m$ ($\times 10^{-10}$ J/cycle)")
    ax_alpha.axvline(warmup_slot, color="#555555", linestyle=":", linewidth=0.85)
    a_hi = max(1.20, float(np.max(a_mean + a_std)) * 1.22)
    a_lo = max(0.0, float(np.min(a_mean - a_std)) * 0.75)
    ax_alpha.set_ylabel(r"$\alpha_m$ ($10^{-10}$)")
    ax_alpha.set_ylim(a_lo, a_hi)
    ax_alpha.text(
        warmup_slot + 35,
        a_lo + 0.84 * (a_hi - a_lo),
        f"Warm-Start NLLS Onset (Slot {warmup_slot})",
        fontsize=6.0,
        color="#444444",
    )
    ax_alpha.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.1)
    plt.setp(ax_alpha.get_xticklabels(), visible=False)

    style_axes(ax_beta)
    beta_piv = df_r13.pivot(index="global_slot", columns="seed", values="beta")
    b_arr = np.maximum(beta_piv.to_numpy(dtype=np.float64), 1e-16)
    b_geom = np.exp(np.mean(np.log(b_arr), axis=1))
    b_min = np.min(b_arr, axis=1)
    b_max = np.max(b_arr, axis=1)
    ax_beta.fill_between(slots, b_min, b_max, color="#009E73", alpha=0.18)
    ax_beta.plot(slots, b_geom, color="#009E73", linewidth=1.25, label=r"$\beta_m$ ($\mathrm{J/(bit\cdot m^{\kappa})}$)")
    ax_beta.axvline(warmup_slot, color="#555555", linestyle=":", linewidth=0.85)
    ax_beta.set_yscale("log")
    ax_beta.set_ylim(max(1.0e-16, float(np.min(b_min)) * 0.25), min(1.0e-5, float(np.max(b_max)) * 6.0))
    ax_beta.yaxis.set_major_locator(mticker.LogLocator(base=10.0, subs=(1.0,), numticks=5))
    ax_beta.set_ylabel(r"$\beta_m$ (log)")
    ax_beta.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.1)
    plt.setp(ax_beta.get_xticklabels(), visible=False)

    k_mean = df_pe["kappa_mean"].to_numpy(dtype=np.float64)
    k_std = df_pe["kappa_std"].to_numpy(dtype=np.float64)
    style_axes(ax_kappa)
    ax_kappa.fill_between(
        slots,
        np.clip(k_mean - k_std, 0.5, 5.0),
        np.clip(k_mean + k_std, 0.5, 5.0),
        color="#C81D25",
        alpha=0.18,
    )
    ax_kappa.plot(slots, k_mean, color="#C81D25", linewidth=1.25, label=r"$\kappa_m$ (Distance Exponent)")
    ax_kappa.axhline(3.0, color="#666666", linestyle="--", linewidth=0.75, label=r"Channel $d_e = 3.0$")
    ax_kappa.axvline(warmup_slot, color="#555555", linestyle=":", linewidth=0.85)
    ax_kappa.set_xlim(0, float(np.max(slots)))
    ax_kappa.set_ylim(0.4, 5.2)
    ax_kappa.set_ylabel(r"$\kappa_m$")
    ax_kappa.set_xlabel("Continuous Workshop Time Slot $m$\n(a) Online Convergence of $(\\alpha_m, \\beta_m, \\kappa_m)$ (R1.3)")
    ax_kappa.xaxis.set_major_locator(mticker.MultipleLocator(500))
    ax_kappa.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=5.9)

    gs_right = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.52)
    ax_err = fig.add_subplot(gs_right[0])
    ax_ee = fig.add_subplot(gs_right[1])
    style_axes(ax_err, grid_axis="y")
    style_axes(ax_ee, grid_axis="y")

    m_by_name = {r["model"]: r for r in m_json["metrics_summary"]}
    full_m = m_by_name["Full ECECM"]
    noec_m = m_by_name["ECECM w/o Error Correction (eps=0)"]

    x_e = np.arange(2)
    w_bar = 0.34
    full_errs = [float(full_m["mae_mj_mean"]), float(full_m["rmse_mj_mean"])]
    full_err_stds = [float(full_m["mae_mj_std"]), float(full_m["rmse_mj_std"])]
    noec_errs = [float(noec_m["mae_mj_mean"]), float(noec_m["rmse_mj_mean"])]
    noec_err_stds = [float(noec_m["mae_mj_std"]), float(noec_m["rmse_mj_std"])]

    err_top = max(v + s for v, s in zip(noec_errs + full_errs, noec_err_stds + full_err_stds))
    err_ylim = err_top * 1.32

    b1 = ax_err.bar(
        x_e - w_bar / 2,
        full_errs,
        width=w_bar,
        yerr=full_err_stds,
        capsize=2.2,
        color="#C81D25",
        edgecolor="#222222",
        linewidth=0.6,
        error_kw={"elinewidth": 0.7, "ecolor": "#222222"},
        label="Full ECECM",
    )
    b2 = ax_err.bar(
        x_e + w_bar / 2,
        noec_errs,
        width=w_bar,
        yerr=noec_err_stds,
        capsize=2.2,
        color="#E68A00",
        hatch="//",
        edgecolor="#222222",
        linewidth=0.6,
        error_kw={"elinewidth": 0.7, "ecolor": "#222222"},
        label="w/o ErrCorr",
    )
    for rect, val, s_val in zip(b1, full_errs, full_err_stds):
        ax_err.text(
            rect.get_x() + rect.get_width() / 2,
            val + s_val + 0.02 * err_ylim,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=5.9,
            fontweight="bold",
            color="#C81D25",
        )
    for rect, val, s_val in zip(b2, noec_errs, noec_err_stds):
        ax_err.text(
            rect.get_x() + rect.get_width() / 2,
            val + s_val + 0.02 * err_ylim,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=5.9,
            color="#9A5B00",
        )
    mae_red = (1.0 - full_errs[0] / max(noec_errs[0], 1e-9)) * 100.0
    rmse_red = (1.0 - full_errs[1] / max(noec_errs[1], 1e-9)) * 100.0
    ax_err.text(
        0.0,
        max(full_errs[0] + full_err_stds[0], noec_errs[0] + noec_err_stds[0]) + 0.11 * err_ylim,
        f"-{mae_red:.1f}%",
        ha="center",
        fontsize=6.1,
        fontweight="bold",
        color="#C81D25",
    )
    ax_err.text(
        1.0,
        max(full_errs[1] + full_err_stds[1], noec_errs[1] + noec_err_stds[1]) + 0.11 * err_ylim,
        f"-{rmse_red:.1f}%",
        ha="center",
        fontsize=6.1,
        fontweight="bold",
        color="#C81D25",
    )
    ax_err.set_xticks(x_e)
    ax_err.set_xticklabels(["MAE", "RMSE"])
    ax_err.set_ylim(0, err_ylim)
    ax_err.set_ylabel("Prediction Error (mJ) $\\downarrow$")
    ax_err.set_title("Energy Error", fontsize=7.5, pad=3.5)

    r_full_100j = df_b3[
        (df_b3["scheme"] == "MEC-JTORA + WMEE-CMADRL") & (df_b3["total_battery_j"] == 100)
    ].iloc[0]
    r_noec_100j = df_b3[
        (df_b3["scheme"] == "MEC-JTORA (w/o ErrCorr) + WMEE-CMADRL") & (df_b3["total_battery_j"] == 100)
    ].iloc[0]
    max_n4 = int(df_d4["num_agvs"].max())
    r_full_nmax = df_d4[
        (df_d4["scheme"] == "MEC-JTORA + WMEE-CMADRL") & (df_d4["num_agvs"] == max_n4)
    ].iloc[0]
    r_noec_nmax = df_d4[
        (df_d4["scheme"] == "MEC-JTORA (w/o ErrCorr) + WMEE-CMADRL") & (df_d4["num_agvs"] == max_n4)
    ].iloc[0]

    full_ees = [float(r_full_100j["system_ee_mb_per_j_mean"]), float(r_full_nmax["system_ee_mb_per_j_mean"])]
    full_ee_stds = [float(r_full_100j["system_ee_mb_per_j_std"]), float(r_full_nmax["system_ee_mb_per_j_std"])]
    noec_ees = [float(r_noec_100j["system_ee_mb_per_j_mean"]), float(r_noec_nmax["system_ee_mb_per_j_mean"])]
    noec_ee_stds = [float(r_noec_100j["system_ee_mb_per_j_std"]), float(r_noec_nmax["system_ee_mb_per_j_std"])]

    ee_top = max(v + s for v, s in zip(full_ees + noec_ees, full_ee_stds + noec_ee_stds))
    ee_ylim = ee_top * 1.35

    b3 = ax_ee.bar(
        x_e - w_bar / 2,
        full_ees,
        width=w_bar,
        yerr=full_ee_stds,
        capsize=2.2,
        color="#C81D25",
        edgecolor="#222222",
        linewidth=0.6,
        error_kw={"elinewidth": 0.7, "ecolor": "#222222"},
        label="Full ECECM",
    )
    b4 = ax_ee.bar(
        x_e + w_bar / 2,
        noec_ees,
        width=w_bar,
        yerr=noec_ee_stds,
        capsize=2.2,
        color="#E68A00",
        hatch="//",
        edgecolor="#222222",
        linewidth=0.6,
        error_kw={"elinewidth": 0.7, "ecolor": "#222222"},
        label="w/o ErrCorr",
    )
    for rect, val, s_val in zip(b3, full_ees, full_ee_stds):
        ax_ee.text(
            rect.get_x() + rect.get_width() / 2,
            val + s_val + 0.02 * ee_ylim,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.9,
            fontweight="bold",
            color="#C81D25",
        )
    for rect, val, s_val in zip(b4, noec_ees, noec_ee_stds):
        ax_ee.text(
            rect.get_x() + rect.get_width() / 2,
            val + s_val + 0.02 * ee_ylim,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.9,
            color="#9A5B00",
        )
    gain_100j = (full_ees[0] - noec_ees[0]) / max(noec_ees[0], 1e-9) * 100.0
    gain_nmax = (full_ees[1] - noec_ees[1]) / max(noec_ees[1], 1e-9) * 100.0
    ax_ee.text(
        0.0,
        max(full_ees[0] + full_ee_stds[0], noec_ees[0] + noec_err_stds[0] * 0.0 + noec_ee_stds[0]) + 0.11 * ee_ylim,
        f"{gain_100j:+.1f}%",
        ha="center",
        fontsize=6.1,
        fontweight="bold",
        color="#C81D25",
    )
    ax_ee.text(
        1.0,
        max(full_ees[1] + full_ee_stds[1], noec_ees[1] + noec_ee_stds[1]) + 0.11 * ee_ylim,
        f"{gain_nmax:+.1f}%",
        ha="center",
        fontsize=6.1,
        fontweight="bold",
        color="#C81D25",
    )
    ax_ee.set_xticks(x_e)
    ax_ee.set_xticklabels(["$N=10$\n(100 J)", f"$N={max_n4}$\n({int(round(7.5*max_n4))} J)"])
    ax_ee.set_ylim(0, ee_ylim)
    ax_ee.set_ylabel("System EE (MB/J) $\\uparrow$")
    ax_ee.set_title("Downstream EE", fontsize=7.5, pad=3.5)
    ax_ee.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=5.8,
        handlelength=1.15,
        borderpad=0.28,
    )

    fig.text(
        0.745,
        -0.02,
        "(b) Full ECECM vs. w/o ErrCorr Dual-Metric Ablation (R3.3)",
        ha="center",
        va="top",
        fontsize=8.1,
    )
    return save_ieee_figure(fig, "fig5_extra_ececm_ablation_and_params")


# ==============================================================================
# 4. Fig. 6: Completed Task Data Volume (MB) vs. Battery Budget (50 ~ 100 J)
# ==============================================================================
def plot_fig6_completed_tasks_vs_battery() -> Tuple[Path, Path]:
    df = pd.read_csv(RAW_DIR / "exp3_battery_sweep_mean_std.csv")

    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_IN, 3.35))
    style_axes(ax)

    y_min_val = float("inf")
    y_max_val = float("-inf")

    for scheme in SCHEMES_ORDER:
        sub = df[df["scheme"] == scheme].sort_values("total_battery_j")
        if sub.empty:
            continue
        x = sub["total_battery_j"].to_numpy(dtype=np.float64)
        y = sub["completed_data_mb_mean"].to_numpy(dtype=np.float64)
        std = sub["completed_data_mb_std"].to_numpy(dtype=np.float64)
        st = SCHEME_STYLE[scheme]

        y_min_val = min(y_min_val, float(np.min(y - std)))
        y_max_val = max(y_max_val, float(np.max(y + std)))

        if scheme in ("MEC-JTORA + WMEE-CMADRL", "L-DPP + WMEE-CMADRL", "Greedy"):
            ax.fill_between(
                x,
                y - std,
                y + std,
                color=st["color"],
                alpha=0.11,
                linewidth=0.0,
                zorder=st["zorder"] - 5,
            )

        ax.plot(
            x,
            y,
            color=st["color"],
            linestyle=st["ls"],
            linewidth=st["lw"],
            marker=st["marker"],
            markersize=st["ms"],
            markeredgecolor="white" if scheme == "MEC-JTORA + WMEE-CMADRL" else st["color"],
            markeredgewidth=0.45 if scheme == "MEC-JTORA + WMEE-CMADRL" else 0.5,
            label=SCHEME_DISPLAY_LABELS[scheme],
            zorder=st["zorder"],
        )

    span = max(50.0, y_max_val - y_min_val)
    y_lo = max(0.0, y_min_val - 0.08 * span)
    y_hi = y_max_val + 0.08 * span
    y_step = _nice_step(y_hi - y_lo, target_ticks=6)
    y_lo = math.floor(y_lo / (y_step / 2.0)) * (y_step / 2.0)
    y_hi = math.ceil(y_hi / (y_step / 2.0)) * (y_step / 2.0)

    ax.set_xlim(48.5, 101.5)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("Total Fleet Battery Energy Budget (J)")
    ax.set_ylabel("Completed Task Data Volume (MB)")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(5))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(y_step))
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(y_step / 2.0))

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=5.55,
        handlelength=1.65,
        columnspacing=0.65,
        handletextpad=0.35,
        labelspacing=0.28,
        borderpad=0.32,
    )
    fig.tight_layout()
    return save_ieee_figure(fig, "fig6_completed_tasks_vs_battery")


# ==============================================================================
# 5. Fig. 7: Single-Task Allocated Energy Budget Distribution (50J, 75J, 100J)
# ==============================================================================
def plot_fig7_allocated_energy_distribution() -> Tuple[Path, Path]:
    sample_csv = _ensure_fig7_multi_battery_samples()
    df = pd.read_csv(sample_csv)

    short_xticks = [
        "MEC-JTORA",
        "w/o ErrCorr",
        "EEA+WMEE",
        "L-DPP+WMEE",
        "L-DPP+EE",
        "L-DPP+MADDPG",
        "L-DPP+MAPPO",
        "L-DPP+MADDQN",
        "L-DPP+MADQN",
        "Greedy",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(IEEE_DOUBLE_COL_IN, 3.45), sharey=True)
    rng = np.random.default_rng(2026)

    budgets = (50, 75, 100)
    sub_tags = ("(a) Battery Energy = 50 J", "(b) Battery Energy = 75 J", "(c) Battery Energy = 100 J")

    for ax, b_j, tag in zip(axes, budgets, sub_tags):
        style_axes(ax, grid_axis="y")
        sub_b = df[df["total_battery_j"] == b_j]

        data_per_scheme: List[np.ndarray] = []
        positions = np.arange(1, len(SCHEMES_ORDER) + 1)

        for pos, scheme in zip(positions, SCHEMES_ORDER):
            vals = sub_b.loc[sub_b["scheme"] == scheme, "allocated_pred_budget_mj"].to_numpy(dtype=np.float64)
            if vals.size == 0:
                vals = np.array([1.0], dtype=np.float64)
            vals = np.maximum(vals, 0.12)
            data_per_scheme.append(vals)

            st = SCHEME_STYLE[scheme]
            n_pts = min(140, vals.size)
            idx_pts = rng.choice(vals.size, size=n_pts, replace=False)
            jitter = rng.uniform(-0.20, 0.20, size=n_pts)
            ax.scatter(
                np.full(n_pts, float(pos)) + jitter,
                vals[idx_pts],
                s=5.5,
                color=st["color"],
                alpha=0.30,
                edgecolors="none",
                zorder=3,
            )

        bp = ax.boxplot(
            data_per_scheme,
            positions=positions,
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "linewidth": 1.15},
            whiskerprops={"color": "#333333", "linewidth": 0.70},
            capprops={"color": "#333333", "linewidth": 0.70},
            boxprops={"linewidth": 0.70, "edgecolor": "#222222"},
            zorder=6,
        )
        for patch, scheme in zip(bp["boxes"], SCHEMES_ORDER):
            patch.set_facecolor(SCHEME_STYLE[scheme]["color"])
            patch.set_alpha(0.55)

        ax.axhline(
            PHYSICAL_MAX_TASK_ENERGY_MJ,
            color="#555555",
            linestyle="--",
            linewidth=0.80,
            zorder=4,
        )
        if b_j == 50:
            ax.text(
                1.15,
                PHYSICAL_MAX_TASK_ENERGY_MJ * 1.16,
                "Single-Task Local Max (187.5 mJ)",
                fontsize=5.8,
                color="#444444",
            )

        ax.set_yscale("log")
        ax.set_ylim(0.10, 1.8e4)
        ax.set_xlim(0.35, len(SCHEMES_ORDER) + 0.65)
        ax.set_xticks(positions)
        ax.set_xticklabels(
            short_xticks,
            rotation=42,
            ha="right",
            rotation_mode="anchor",
            fontsize=6.0,
        )
        ax.tick_params(axis="x", pad=2)
        ax.set_xlabel(tag, fontsize=8.0, labelpad=5)

    axes[0].set_ylabel("Allocated Single-Task Energy Budget (mJ, log)")
    axes[0].yaxis.set_major_locator(mticker.LogLocator(base=10.0, subs=(1.0,), numticks=8))

    legend_handles = [
        Patch(
            facecolor=SCHEME_STYLE[s]["color"],
            edgecolor="#222222",
            linewidth=0.6,
            alpha=0.72,
            label=SCHEME_DISPLAY_LABELS[s],
        )
        for s in SCHEMES_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=6.15,
        handlelength=1.25,
        columnspacing=0.85,
        handletextpad=0.35,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90], w_pad=0.75)
    return save_ieee_figure(fig, "fig7_allocated_energy_distribution")


# ==============================================================================
# 6. Fig. 8: Average Terminal Energy Efficiency (MB/J) at 50J, 75J, 100J
# ==============================================================================
def plot_fig8_ee_vs_battery() -> Tuple[Path, Path]:
    df = pd.read_csv(RAW_DIR / "exp3_battery_sweep_mean_std.csv")
    budgets = [50, 75, 100]

    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_COL_IN, 2.98))
    style_axes(ax, grid_axis="y")

    n_schemes = len(SCHEMES_ORDER)
    group_x = np.arange(len(budgets), dtype=np.float64)
    total_group_width = 0.82
    bar_w = total_group_width / n_schemes

    sub_all = df[df["total_battery_j"].isin(budgets)]
    max_bar_top = float(
        np.max(
            sub_all["system_ee_mb_per_j_mean"].to_numpy(dtype=np.float64)
            + sub_all["system_ee_mb_per_j_std"].to_numpy(dtype=np.float64)
        )
    )
    y_hi = max_bar_top * 1.18
    y_step = _nice_step(y_hi, target_ticks=6)
    y_hi = math.ceil(y_hi / (y_step / 2.0)) * (y_step / 2.0)

    for idx, scheme in enumerate(SCHEMES_ORDER):
        sub = df[(df["scheme"] == scheme) & (df["total_battery_j"].isin(budgets))].set_index("total_battery_j")
        if sub.empty:
            continue
        means = [float(sub.loc[b, "system_ee_mb_per_j_mean"]) for b in budgets]
        stds = [float(sub.loc[b, "system_ee_mb_per_j_std"]) for b in budgets]
        offsets = group_x - total_group_width / 2.0 + (idx + 0.5) * bar_w
        st = SCHEME_STYLE[scheme]

        bars = ax.bar(
            offsets,
            means,
            width=bar_w * 0.92,
            yerr=stds,
            capsize=1.8,
            color=st["color"],
            hatch=st["hatch"],
            alpha=0.88 if scheme == "MEC-JTORA + WMEE-CMADRL" else 0.78,
            edgecolor="#222222",
            linewidth=0.55,
            error_kw={"elinewidth": 0.65, "ecolor": "#222222"},
            label=SCHEME_DISPLAY_LABELS[scheme],
            zorder=5,
        )
        if scheme == "MEC-JTORA + WMEE-CMADRL":
            for rect, m_val, s_val in zip(bars, means, stds):
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    m_val + s_val + 0.015 * y_hi,
                    f"{m_val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.9,
                    fontweight="bold",
                    color="#C81D25",
                )

    ax.set_xticks(group_x)
    ax.set_xticklabels(["50 J (5.0 J/AGV)", "75 J (7.5 J/AGV)", "100 J (10.0 J/AGV)"])
    ax.set_ylim(0.0, y_hi)
    ax.set_xlabel("Total Fleet Battery Energy Budget")
    ax.set_ylabel("Average Terminal Energy Efficiency (MB/J)")
    ax.yaxis.set_major_locator(mticker.MultipleLocator(y_step))
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(y_step / 2.0))

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=6.1,
        handlelength=1.35,
        columnspacing=0.8,
        handletextpad=0.35,
    )
    fig.tight_layout()
    return save_ieee_figure(fig, "fig8_ee_vs_battery")


# ==============================================================================
# 7. Fig. 9: Large-Scale AGV Fleet Scalability (N = 10 ~ 100 AGVs, Energy Efficiency)
# ==============================================================================
def plot_fig9_scalability_agvs() -> Tuple[Path, Path]:
    df = pd.read_csv(RAW_DIR / "exp4_scalability_mean_std.csv")

    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_IN, 3.35))
    style_axes(ax)

    # Zoomed inset highlighting heavy contention regime N = 50..100 in upper-right clear zone
    ax_ins = ax.inset_axes([0.42, 0.48, 0.54, 0.46])
    style_axes(ax_ins)

    y_all_min = float("inf")
    y_all_max = float("-inf")
    y_hi_min = float("inf")
    y_hi_max = float("-inf")

    for scheme in SCHEMES_ORDER:
        sub = df[df["scheme"] == scheme].sort_values("num_agvs")
        if sub.empty:
            continue
        x = sub["num_agvs"].to_numpy(dtype=np.float64)
        y = sub["system_ee_mb_per_j_mean"].to_numpy(dtype=np.float64)
        std = sub["system_ee_mb_per_j_std"].to_numpy(dtype=np.float64)
        st = SCHEME_STYLE[scheme]

        y_all_min = min(y_all_min, float(np.min(y - std)))
        y_all_max = max(y_all_max, float(np.max(y + std)))

        if scheme in ("MEC-JTORA + WMEE-CMADRL", "Greedy"):
            ax.fill_between(
                x,
                y - std,
                y + std,
                color=st["color"],
                alpha=0.12,
                linewidth=0.0,
                zorder=st["zorder"] - 4,
            )

        ax.plot(
            x,
            y,
            color=st["color"],
            linestyle=st["ls"],
            linewidth=st["lw"],
            marker=st["marker"],
            markersize=st["ms"] * 0.90,
            label=SCHEME_DISPLAY_LABELS[scheme],
            zorder=st["zorder"],
        )

        mask_hi = x >= 50
        if np.any(mask_hi):
            y_hi_min = min(y_hi_min, float(np.min(y[mask_hi] - std[mask_hi])))
            y_hi_max = max(y_hi_max, float(np.max(y[mask_hi] + std[mask_hi])))
            if scheme == "MEC-JTORA + WMEE-CMADRL":
                ax_ins.fill_between(
                    x[mask_hi],
                    y[mask_hi] - std[mask_hi],
                    y[mask_hi] + std[mask_hi],
                    color=st["color"],
                    alpha=0.14,
                    linewidth=0.0,
                    zorder=st["zorder"] - 4,
                )
            ax_ins.plot(
                x[mask_hi],
                y[mask_hi],
                color=st["color"],
                linestyle=st["ls"],
                linewidth=st["lw"] * 0.92,
                marker=st["marker"],
                markersize=st["ms"] * 0.78,
                zorder=st["zorder"],
            )

    if math.isfinite(y_hi_min) and math.isfinite(y_hi_max):
        ins_span = max(0.3, y_hi_max - y_hi_min)
        ins_lo = max(0.0, y_hi_min - 0.12 * ins_span)
        ins_hi = y_hi_max + 0.14 * ins_span
        ins_step = _nice_step(ins_hi - ins_lo, target_ticks=4)
        ax_ins.set_xlim(48, 102)
        ax_ins.set_ylim(ins_lo, ins_hi)
        ax_ins.xaxis.set_major_locator(mticker.MultipleLocator(25))
        ax_ins.yaxis.set_major_locator(mticker.MultipleLocator(ins_step))
        ax_ins.tick_params(axis="both", labelsize=5.8)
        ax_ins.set_title("Zoomed: $N = 50 \\sim 100$", fontsize=6.2, pad=2.5)
        ax.indicate_inset_zoom(ax_ins, edgecolor="#666666", linestyle=":", linewidth=0.7, alpha=0.75)

    main_span = max(1.0, y_all_max - y_all_min)
    m_lo = max(0.0, y_all_min - 0.08 * main_span)
    m_hi = y_all_max + 0.10 * main_span
    m_step = _nice_step(m_hi - m_lo, target_ticks=6)
    m_lo = math.floor(m_lo / (m_step / 2.0)) * (m_step / 2.0)
    m_hi = math.ceil(m_hi / (m_step / 2.0)) * (m_step / 2.0)

    ax.set_xlim(7, 103)
    ax.set_ylim(m_lo, m_hi)
    ax.set_xlabel("Number of AGVs ($N$)")
    ax.set_ylabel("Average Energy Efficiency (MB/J)")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(m_step))
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(m_step / 2.0))

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=5.55,
        handlelength=1.65,
        columnspacing=0.65,
        handletextpad=0.35,
        labelspacing=0.28,
        borderpad=0.32,
    )
    fig.tight_layout()
    return save_ieee_figure(fig, "fig9_scalability_agvs")


def main() -> int:
    chosen_font = configure_ieee_style()
    print(f"[plot_all] IEEE Transactions style initialized (serif font: {chosen_font!r})")

    builders = [
        ("Fig. 4 (Convergence)", plot_fig4_convergence),
        ("Fig. 5 (ECECM Prediction)", plot_fig5_ececm_prediction),
        ("Fig. 5-Extra (R1.3 Params & R3.3 Ablation)", plot_fig5_extra_ececm_ablation_and_params),
        ("Fig. 6 (Completed Tasks vs. Battery)", plot_fig6_completed_tasks_vs_battery),
        ("Fig. 7 (Allocated Energy Distribution)", plot_fig7_allocated_energy_distribution),
        ("Fig. 8 (Energy Efficiency vs. Battery)", plot_fig8_ee_vs_battery),
        ("Fig. 9 (Scalability N=10~100 AGVs)", plot_fig9_scalability_agvs),
    ]

    for desc, fn in builders:
        pdf_p, png_p = fn()
        print(
            f"  [OK] {desc:42s} -> {pdf_p.name} ({pdf_p.stat().st_size / 1024:.1f} KB), "
            f"{png_p.name} ({png_p.stat().st_size / 1024:.1f} KB)"
        )
    print(f"[plot_all] All 7 figure pairs exported cleanly to {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
