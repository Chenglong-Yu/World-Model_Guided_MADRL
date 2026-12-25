r"""Standard Lyapunov Drift-Plus-Penalty (L-DPP) Energy Controller (Reviewer R5.6).

Mathematical Formulation (for Section VI of the revised IEEE TNSE manuscript):
  1. Virtual Energy Deficit Queue per AGV n in {1, ..., N}:
         Q_{n,m+1} = \max(Q_{n,m} + e_{n,m} - \bar{e}_{target}, 0),
     where the target per-slot average energy consumption rate is
         \bar{e}_{target} = E_n / M_{ref}.

  2. Quadratic Lyapunov Function & One-Slot Drift-Plus-Penalty Upper Bound:
     With L(Q_m) = \frac{1}{2} \sum_{n=1}^N Q_{n,m}^2, minimizing the per-AGV drift-plus-penalty
     term at slot m corresponds to minimizing:
         \Phi_{n,m}(e_{n,m}) = (Q_{n,m} + q_{\epsilon}) * e_{n,m} - V * EE_{n,m},
     where EE_{n,m} = L_{n,m}^{(MB)} / e_{n,m} (MB/J), V > 0 (J^3 / MB) is the explicit Lyapunov
     control-utility trade-off weight, and q_{\epsilon} > 0 (J) is a small baseline regularizer
     preventing unbounded allocation when Q_{n,m} = 0.

  3. Closed-Form Dynamic Queue-Driven Energy Budget E_{n,m}^{L-DPP}:
     Enforcing the non-positive drift-plus-penalty admissibility condition \Phi_{n,m}(e_{n,m}) <= 0:
         (Q_{n,m} + q_{\epsilon}) * e_{n,m} <= V * (L_{n,m}^{(MB)} / e_{n,m})
         <=> e_{n,m} <= \sqrt{ \frac{V * L_{n,m}^{(MB)}}{Q_{n,m} + q_{\epsilon}} }.
     Intersecting with physical hardware ceiling E_{max} and remaining battery E_{n,m}^{rem} yields:
         E_{n,m}^{L-DPP} = \min\left(
             E_{n,m}^{rem},\;
             E_{max},\;
             \sqrt{\frac{V * L_{n,m}^{(MB)}}{Q_{n,m} + q_{\epsilon}}}
         \right).
     When queue backlog Q_{n,m} is low, E_{n,m}^{L-DPP} grants generous energy headroom; when
     Q_{n,m} accumulates, E_{n,m}^{L-DPP} monotonically tightens as O(Q_{n,m}^{-1/2}), stabilizing
     the virtual deficit queue while coupling directly with the queue drift penalty signal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from mec_jtora.constants import BITS_PER_MB, DEFAULT_MAX_LOCAL_ENERGY_J, EPS


@dataclass
class LyapunovDPPConfig:
    """Configuration for the Lyapunov Drift-Plus-Penalty energy controller."""

    initial_battery_j: float = 4.0
    reference_horizon_slots: int = 100
    control_v: float = 0.005
    queue_reg_eps_j: float = 0.02
    initial_queue_j: float = 0.0
    max_slot_budget_j: float = DEFAULT_MAX_LOCAL_ENERGY_J
    penalty_weight: float = 1.0

    @classmethod
    def from_dict(cls, cfg_dict: Dict[str, Any]) -> "LyapunovDPPConfig":
        """Construct LyapunovDPPConfig from nested YAML dictionary."""
        ec_root = cfg_dict.get("energy_control", cfg_dict)
        sub = ec_root.get("lyapunov_dpp", ec_root)
        agv_cfg = cfg_dict.get("agv", {})
        return cls(
            initial_battery_j=float(
                agv_cfg.get("initial_battery_j", sub.get("initial_battery_j", 4.0))
            ),
            reference_horizon_slots=int(
                sub.get("reference_horizon_slots", ec_root.get("slots_per_episode", 100))
            ),
            control_v=float(sub.get("control_v", 0.005)),
            queue_reg_eps_j=float(sub.get("queue_reg_eps_j", 0.02)),
            initial_queue_j=float(sub.get("initial_queue_j", 0.0)),
            max_slot_budget_j=float(
                sub.get("max_slot_budget_j", DEFAULT_MAX_LOCAL_ENERGY_J)
            ),
            penalty_weight=float(sub.get("penalty_weight", 1.0)),
        )


class LyapunovDPPController:
    r"""Lyapunov Drift-Plus-Penalty virtual energy deficit queue controller."""

    def __init__(
        self,
        num_agvs: int,
        config: Optional[LyapunovDPPConfig] = None,
    ) -> None:
        if num_agvs < 1:
            raise ValueError(f"num_agvs must be >= 1, got {num_agvs}")
        self.num_agvs = int(num_agvs)
        self.cfg = config or LyapunovDPPConfig()
        if self.cfg.control_v <= 0.0:
            raise ValueError(f"control_v (V) must be > 0, got {self.cfg.control_v}")
        if self.cfg.queue_reg_eps_j <= 0.0:
            raise ValueError(
                f"queue_reg_eps_j must be > 0, got {self.cfg.queue_reg_eps_j}"
            )
        if self.cfg.reference_horizon_slots < 1:
            raise ValueError(
                f"reference_horizon_slots must be >= 1, got {self.cfg.reference_horizon_slots}"
            )

        self.queues_j = np.full(
            self.num_agvs, max(0.0, self.cfg.initial_queue_j), dtype=np.float64
        )
        self.queue_history: List[np.ndarray] = [self.queues_j.copy()]

    @property
    def target_energy_rate_j(self) -> float:
        r"""Target per-slot energy consumption rate \bar{e}_{target} = E_n / M_{ref} (J)."""
        return self.cfg.initial_battery_j / float(self.cfg.reference_horizon_slots)

    def reset(
        self,
        initial_battery_j: Optional[float] = None,
        reference_horizon_slots: Optional[int] = None,
    ) -> np.ndarray:
        """Reset all AGV virtual deficit queues Q_{n,0} for a new episode."""
        if initial_battery_j is not None:
            self.cfg.initial_battery_j = float(initial_battery_j)
        if reference_horizon_slots is not None:
            self.cfg.reference_horizon_slots = int(reference_horizon_slots)
        self.queues_j = np.full(
            self.num_agvs, max(0.0, self.cfg.initial_queue_j), dtype=np.float64
        )
        self.queue_history = [self.queues_j.copy()]
        return self.queues_j.copy()

    def allocate_budgets(
        self,
        data_bits: np.ndarray,
        rem_energy_j: np.ndarray,
    ) -> np.ndarray:
        r"""Compute dynamic queue-driven budget E_{n,m}^{L-DPP} for slot m."""
        L_bits = np.asarray(data_bits, dtype=np.float64)
        rem = np.maximum(0.0, np.asarray(rem_energy_j, dtype=np.float64))
        if L_bits.shape != (self.num_agvs,) or rem.shape != (self.num_agvs,):
            raise ValueError(
                f"Expected shapes {(self.num_agvs,)}, got data_bits={L_bits.shape}, rem={rem.shape}"
            )

        data_mb = np.maximum(0.0, L_bits) / BITS_PER_MB
        effective_q = self.queues_j + self.cfg.queue_reg_eps_j
        raw_dpp_budget = np.sqrt((self.cfg.control_v * data_mb) / np.maximum(effective_q, EPS))
        capped = np.minimum(self.cfg.max_slot_budget_j, raw_dpp_budget)
        return np.minimum(rem, capped)

    def compute_dpp_surrogate_and_penalty(
        self,
        energies_j: np.ndarray,
        raw_ee_mb_per_j: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        r"""Evaluate DPP objective Q_{n,m} * e_{n,m} - V * EE_{n,m} and normalized queue penalty.

        Returns:
            dpp_objective: float64 (N,) value of Q_{n,m} * e_{n,m} - V * EE_{n,m} (to be minimized).
            queue_penalty_signal: float64 (N,) additive reward shaping penalty <= 0 when queue > 0
                and energy exceeds target rate, suitable for queue-coupled RL / DPP reward shaping:
                    -penalty_weight * (Q_{n,m} * e_{n,m}) / max(bar_e_target^2, EPS).
        """
        e = np.maximum(0.0, np.asarray(energies_j, dtype=np.float64))
        ee = np.asarray(raw_ee_mb_per_j, dtype=np.float64)
        dpp_obj = self.queues_j * e - self.cfg.control_v * ee
        ref_scale = max(self.target_energy_rate_j**2, EPS)
        penalty_signal = -self.cfg.penalty_weight * (self.queues_j * e) / ref_scale
        return dpp_obj, penalty_signal

    def update_queues(self, energies_j: np.ndarray) -> np.ndarray:
        r"""Advance virtual deficit queues: Q_{n,m+1} = max(Q_{n,m} + e_{n,m} - \bar{e}_{target}, 0)."""
        e = np.maximum(0.0, np.asarray(energies_j, dtype=np.float64))
        if e.shape != (self.num_agvs,):
            raise ValueError(f"Expected energies_j shape {(self.num_agvs,)}, got {e.shape}")
        self.queues_j = np.maximum(self.queues_j + e - self.target_energy_rate_j, 0.0)
        self.queue_history.append(self.queues_j.copy())
        return self.queues_j.copy()

    def update(self, step_info: Dict[str, Any]) -> Dict[str, Any]:
        """Update virtual queues and return DPP diagnostics from MECIIoTEnv step_info."""
        q_before = self.queues_j.copy()
        dpp_obj, pen_sig = self.compute_dpp_surrogate_and_penalty(
            energies_j=step_info["energy_j"],
            raw_ee_mb_per_j=step_info["raw_ee_mb_per_j"],
        )
        q_after = self.update_queues(step_info["energy_j"])
        return {
            "queues_before_j": q_before,
            "queues_after_j": q_after,
            "mean_queue_j": float(np.mean(q_after)),
            "dpp_objective": dpp_obj,
            "queue_penalty_signal": pen_sig,
        }

    def __call__(self, ctx: Dict[str, np.ndarray]) -> np.ndarray:
        """Callable hook compatible with MECIIoTEnv.set_budget_predictor."""
        return self.allocate_budgets(
            data_bits=ctx["data_bits"],
            rem_energy_j=ctx["rem_energy_j"],
        )
