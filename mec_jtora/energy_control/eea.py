r"""Heuristic energy budget allocation baselines: EEA and STEC.

Provides clean, exact baseline implementations corresponding to the manuscript:
  - EqualEnergyAllocator (EEA):
        E_{n,m} = \min(E_{n,m}^{rem}, E_n / M_{expected})
  - SingleTaskEnergyController (STEC, single-task unconstrained sub-budget):
        E_{n,m} = E_{n,m}^{rem}
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


class EqualEnergyAllocator:
    r"""Equal Energy Allocation (EEA): E_{n,m} = E_n / M_{expected} (capped by E_{n,m}^{rem})."""

    def __init__(
        self,
        initial_battery_j: float = 4.0,
        expected_slots: int = 100,
    ) -> None:
        if initial_battery_j <= 0.0:
            raise ValueError(f"initial_battery_j must be > 0, got {initial_battery_j}")
        if expected_slots < 1:
            raise ValueError(f"expected_slots must be >= 1, got {expected_slots}")
        self.initial_battery_j = float(initial_battery_j)
        self.expected_slots = int(expected_slots)

    @property
    def slot_quota_j(self) -> float:
        """Constant nominal per-slot equal energy quota E_n / M_{expected} (J)."""
        return self.initial_battery_j / float(self.expected_slots)

    def reset(
        self,
        initial_battery_j: Optional[float] = None,
        expected_slots: Optional[int] = None,
    ) -> None:
        """Reset episode configuration if updated."""
        if initial_battery_j is not None:
            self.initial_battery_j = float(initial_battery_j)
        if expected_slots is not None:
            self.expected_slots = int(expected_slots)

    def allocate_budgets(
        self,
        rem_energy_j: np.ndarray,
        initial_battery_j: Optional[float] = None,
        expected_slots: Optional[int] = None,
    ) -> np.ndarray:
        """Compute per-AGV slot energy budget E_{n,m}^{EEA} = min(E_{n,m}^{rem}, E_n / M_{expected})."""
        rem = np.maximum(0.0, np.asarray(rem_energy_j, dtype=np.float64))
        e_total = self.initial_battery_j if initial_battery_j is None else float(initial_battery_j)
        m_exp = self.expected_slots if expected_slots is None else max(1, int(expected_slots))
        quota = e_total / float(m_exp)
        return np.minimum(rem, quota)

    def update(self, step_info: Dict[str, Any]) -> None:
        """No-op state update for polymorphic compatibility with stateful controllers."""
        _ = step_info

    def __call__(self, ctx: Dict[str, np.ndarray]) -> np.ndarray:
        """Callable hook compatible with MECIIoTEnv.set_budget_predictor."""
        e_total = (
            float(ctx["initial_battery_j"])
            if "initial_battery_j" in ctx
            else self.initial_battery_j
        )
        return self.allocate_budgets(rem_energy_j=ctx["rem_energy_j"], initial_battery_j=e_total)


class SingleTaskEnergyController:
    r"""Single-Task Energy Control (STEC): no per-slot sub-budget restriction, E_{n,m} = E_{n,m}^{rem}."""

    def reset(self) -> None:
        """No-op reset for polymorphic compatibility."""

    def allocate_budgets(self, rem_energy_j: np.ndarray) -> np.ndarray:
        """Allocate full remaining battery E_{n,m}^{rem} as the current slot budget."""
        return np.maximum(0.0, np.asarray(rem_energy_j, dtype=np.float64)).copy()

    def update(self, step_info: Dict[str, Any]) -> None:
        """No-op state update for polymorphic compatibility."""
        _ = step_info

    def __call__(self, ctx: Dict[str, np.ndarray]) -> np.ndarray:
        """Callable hook compatible with MECIIoTEnv.set_budget_predictor."""
        return self.allocate_budgets(rem_energy_j=ctx["rem_energy_j"])
