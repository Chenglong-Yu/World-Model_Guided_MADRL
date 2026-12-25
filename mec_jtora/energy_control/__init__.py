"""Multi-task energy control layer for MEC-JTORA.

Includes:
  - ECECM: Error-Corrected Energy Consumption Model (fast warm-started constrained NLLS + LightGBM
    residual regressor, with `use_error_correction` ablation switch for R3.3 and full parameter
    trajectory tracking for R1.3).
  - LyapunovDPPController: Standard Lyapunov Drift-Plus-Penalty virtual energy deficit queue
    controller (addressing R5.6).
  - EqualEnergyAllocator (EEA) & SingleTaskEnergyController (STEC): Heuristic energy baselines.
"""

from mec_jtora.energy_control.ececm import ECECM, ECECMConfig, RegressionMetrics
from mec_jtora.energy_control.eea import EqualEnergyAllocator, SingleTaskEnergyController
from mec_jtora.energy_control.lyapunov_dpp import LyapunovDPPConfig, LyapunovDPPController

__all__ = [
    "ECECM",
    "ECECMConfig",
    "EqualEnergyAllocator",
    "LyapunovDPPConfig",
    "LyapunovDPPController",
    "RegressionMetrics",
    "SingleTaskEnergyController",
]
