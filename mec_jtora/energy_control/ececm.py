r"""Error-Corrected Energy Consumption Model (ECECM) and its ablation variants.

Addresses Reviewer R1.3, R2.10, and R3.3:
  1. Parametric + residual energy prediction formula (Eq. 13, using distance exponent \kappa to
     avoid notational collision with RL discount factor \gamma):
         E_{n,m}^{predict} = \alpha * (L_{n,m} * c_{n,m}) + \beta * (L_{n,m} * d_{n,m}^{\kappa}) + \varepsilon_{n,m}
  2. Cold-start historical collection via Equal Energy Allocation (EEA).
  3. Every-slot warm-started constrained Nonlinear Least Squares (NLLS) on a sliding window of
     length W_{nls}, enforcing \alpha > 0, \beta > 0, \kappa in [0.5, 5.0] in sub-millisecond
     time and recording the full (\alpha_m, \beta_m, \kappa_m) evolution trajectory (R1.3).
  4. LightGBM residual regressor (\varepsilon_{n,m}) over the complete 11D pre-decision locally
     known feature vector:
         [L, c, d, T_hat, h, R_prev, L*c, L*(d**\kappa), (L*c)/T_hat, K_n*((L*c)**3)/(T_hat**2), E_rem_ratio]
     enabling accurate identification of the local/offload mode-switching boundary f^{min} = (L*c)/T_hat
     and cubic local DVFS energy scaling without inter-AGV communication.
  5. Tight adaptive budget margin (1.08 * E^{predict} + 0.5 * MAE_running, zero artificial 2.8 mJ floor)
     paired with built-in ablation switch `use_error_correction: bool` (R3.3).
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Literal, Optional, Tuple

import lightgbm as lgb
import numpy as np
from scipy.optimize import least_squares

from mec_jtora.constants import EPS, FOUR_PI, SPEED_OF_LIGHT
from mec_jtora.energy_control.eea import EqualEnergyAllocator

NLSSolverType = Literal["damped_gauss_newton", "scipy_trf"]

# Dimensionless scaling constants for well-conditioned O(1) NLLS Jacobians:
#   a = \alpha * _SCALE_LC,   b = \beta * _SCALE_L * (_REF_DIST_M ** \kappa)
_SCALE_LC: float = 1.0e8
_SCALE_L: float = 1.0e5
_REF_DIST_M: float = 10.0

DEFAULT_T_HAT_S: float = 0.10
DEFAULT_K_CHIP: float = 1.0e-28


def _default_lgbm_params() -> Dict[str, Any]:
    """Default LightGBM hyperparameters matching configs/default.yaml (Reviewer R2.10)."""
    return {
        "n_estimators": 120,
        "max_depth": 6,
        "num_leaves": 28,
        "learning_rate": 0.06,
        "min_child_samples": 18,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 1.0,
        "reg_alpha": 1.0e-4,
        "reg_lambda": 0.2,
        "n_jobs": 1,
    }


def channel_gain_from_distance_3d(
    distances_m: np.ndarray,
    antenna_gain: float = 3.0,
    carrier_freq_hz: float = 915.0e6,
    path_loss_exponent: float = 3.0,
) -> np.ndarray:
    """Compute h_{n,m} = A_d * (3e8 / (4 * pi * f_c * d_{n,m}))^{d_e}."""
    d = np.maximum(np.asarray(distances_m, dtype=np.float64), 0.1)
    base = SPEED_OF_LIGHT / (FOUR_PI * carrier_freq_hz * d)
    return antenna_gain * np.power(base, path_loss_exponent)


def distance_from_channel_gain(
    channel_gains: np.ndarray,
    antenna_gain: float = 3.0,
    carrier_freq_hz: float = 915.0e6,
    path_loss_exponent: float = 3.0,
) -> np.ndarray:
    """Invert h_{n,m} = A_d * (3e8 / (4 * pi * f_c * d_{n,m}))^{d_e} to recover 3D distance d_{n,m}."""
    h = np.maximum(np.asarray(channel_gains, dtype=np.float64), 1.0e-30)
    wavelength_term = SPEED_OF_LIGHT / (FOUR_PI * carrier_freq_hz)
    return wavelength_term * np.power(antenna_gain / h, 1.0 / path_loss_exponent)


@dataclass
class ECECMConfig:
    """Configuration for ECECM and its R3.3 ablation variant."""

    use_error_correction: bool = True
    window_size_nls: int = 1000
    window_size_lgbm: int = 5000
    cold_start_samples: int = 100
    min_lgbm_samples: int = 200
    lgbm_retrain_interval: int = 50
    nls_solver: NLSSolverType = "damped_gauss_newton"
    nls_max_iters: int = 15
    alpha_bounds: Tuple[float, float] = (1.0e-15, 1.0e-7)
    beta_bounds: Tuple[float, float] = (1.0e-16, 1.0e-5)
    kappa_bounds: Tuple[float, float] = (0.5, 5.0)
    init_alpha: float = 1.0e-10
    init_beta: float = 5.0e-11
    init_kappa: float = 2.0
    budget_margin_factor: float = 1.08
    running_mae_weight: float = 0.50
    min_budget_floor_j: float = 0.0
    max_rem_share: float = 1.0
    post_warmup_nls_interval: int = 1
    initial_battery_j: float = 4.0
    expected_slots: int = 100
    k_chip: float = DEFAULT_K_CHIP
    seed: int = 42
    lgbm_params: Dict[str, Any] = field(default_factory=_default_lgbm_params)

    @classmethod
    def from_dict(cls, cfg_dict: Dict[str, Any]) -> "ECECMConfig":
        """Construct ECECMConfig from nested YAML dictionary (full config or ececm block)."""
        ec_root = cfg_dict.get("energy_control", cfg_dict)
        sub = ec_root.get("ececm", ec_root)
        agv_cfg = cfg_dict.get("agv", {})
        eea_cfg = ec_root.get("eea", {})

        lgbm_p = _default_lgbm_params()
        if isinstance(sub.get("lgbm_params"), dict):
            lgbm_p.update(sub["lgbm_params"])

        return cls(
            use_error_correction=bool(sub.get("use_error_correction", True)),
            window_size_nls=int(sub.get("window_size_nls", 1000)),
            window_size_lgbm=int(sub.get("window_size_lgbm", 5000)),
            cold_start_samples=int(sub.get("cold_start_samples", 100)),
            min_lgbm_samples=int(sub.get("min_lgbm_samples", 200)),
            lgbm_retrain_interval=int(sub.get("lgbm_retrain_interval", 50)),
            nls_solver=sub.get("nls_solver", "damped_gauss_newton"),
            nls_max_iters=int(sub.get("nls_max_iters", 15)),
            alpha_bounds=tuple(map(float, sub.get("alpha_bounds", (1.0e-15, 1.0e-7)))),  # type: ignore[arg-type]
            beta_bounds=tuple(map(float, sub.get("beta_bounds", (1.0e-16, 1.0e-5)))),  # type: ignore[arg-type]
            kappa_bounds=tuple(map(float, sub.get("kappa_bounds", (0.5, 5.0)))),  # type: ignore[arg-type]
            init_alpha=float(sub.get("init_alpha", 1.0e-10)),
            init_beta=float(sub.get("init_beta", 5.0e-11)),
            init_kappa=float(sub.get("init_kappa", 2.0)),
            budget_margin_factor=float(sub.get("budget_margin_factor", 1.08)),
            running_mae_weight=float(sub.get("running_mae_weight", 0.50)),
            min_budget_floor_j=float(sub.get("min_budget_floor_j", 0.0)),
            post_warmup_nls_interval=max(1, int(sub.get("post_warmup_nls_interval", 1))),
            initial_battery_j=float(
                agv_cfg.get("initial_battery_j", sub.get("initial_battery_j", 4.0))
            ),
            expected_slots=int(
                eea_cfg.get(
                    "expected_slots",
                    ec_root.get("slots_per_episode", sub.get("expected_slots", 100)),
                )
            ),
            k_chip=float(agv_cfg.get("k_chip", sub.get("k_chip", DEFAULT_K_CHIP))),
            seed=int(cfg_dict.get("seed", sub.get("seed", 42))),
            lgbm_params=lgbm_p,
        )


@dataclass(frozen=True)
class RegressionMetrics:
    """Out-of-sample evaluation metrics for energy consumption prediction."""

    r2: float
    rmse_j: float
    mae_j: float
    rmse_mj: float
    mae_mj: float
    num_samples: int


def compute_regression_metrics(y_true_j: np.ndarray, y_pred_j: np.ndarray) -> RegressionMetrics:
    """Compute R^2, RMSE (J & mJ), and MAE (J & mJ)."""
    yt = np.asarray(y_true_j, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred_j, dtype=np.float64).reshape(-1)
    if yt.size != yp.size or yt.size == 0:
        raise ValueError(f"Mismatched or empty arrays: y_true={yt.shape}, y_pred={yp.shape}")

    err = yt - yp
    mse = float(np.mean(err * err))
    rmse = math.sqrt(mse)
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))
    r2 = 1.0 - (ss_res / max(ss_tot, EPS))
    return RegressionMetrics(
        r2=r2,
        rmse_j=rmse,
        mae_j=mae,
        rmse_mj=rmse * 1.0e3,
        mae_mj=mae * 1.0e3,
        num_samples=int(yt.size),
    )


class ECECM:
    r"""Error-Corrected Energy Consumption Model (ECECM).

    Predicts per-task energy demand:
        E_{n,m}^{predict} = \alpha * (L_{n,m} * c_{n,m}) + \beta * (L_{n,m} * d_{n,m}^{\kappa}) + \varepsilon_{n,m}
    where (\alpha, \beta, \kappa) are updated online via warm-started constrained NLLS on a
    sliding window of length W_{nls}, and \varepsilon_{n,m} is predicted by LightGBM over
    11D locally known pre-decision features when `use_error_correction=True`.
    """

    NUM_LGBM_FEATURES: int = 11

    def __init__(
        self,
        config: Optional[ECECMConfig] = None,
        use_error_correction: Optional[bool] = None,
    ) -> None:
        self.cfg = config or ECECMConfig()
        if use_error_correction is not None:
            self.cfg.use_error_correction = bool(use_error_correction)

        if self.cfg.alpha_bounds[0] <= 0.0 or self.cfg.alpha_bounds[0] >= self.cfg.alpha_bounds[1]:
            raise ValueError(f"alpha_bounds must satisfy 0 < min < max, got {self.cfg.alpha_bounds}")
        if self.cfg.beta_bounds[0] <= 0.0 or self.cfg.beta_bounds[0] >= self.cfg.beta_bounds[1]:
            raise ValueError(f"beta_bounds must satisfy 0 < min < max, got {self.cfg.beta_bounds}")
        if self.cfg.kappa_bounds[0] < 0.5 or self.cfg.kappa_bounds[1] > 5.0:
            raise ValueError(
                f"kappa_bounds must lie within [0.5, 5.0], got {self.cfg.kappa_bounds}"
            )

        self.use_error_correction: bool = bool(self.cfg.use_error_correction)

        # Cold-start Equal Energy Allocator
        self.eea = EqualEnergyAllocator(
            initial_battery_j=self.cfg.initial_battery_j,
            expected_slots=self.cfg.expected_slots,
        )

        # Current parametric parameters (\alpha, \beta, \kappa)
        self.alpha: float = float(
            np.clip(self.cfg.init_alpha, self.cfg.alpha_bounds[0], self.cfg.alpha_bounds[1])
        )
        self.beta: float = float(
            np.clip(self.cfg.init_beta, self.cfg.beta_bounds[0], self.cfg.beta_bounds[1])
        )
        self.kappa: float = float(
            np.clip(self.cfg.init_kappa, self.cfg.kappa_bounds[0], self.cfg.kappa_bounds[1])
        )
        self._nls_fitted: bool = False

        # LightGBM residual model state & running residual MAE for tight adaptive budget margin
        self._lgbm_model: Optional[lgb.LGBMRegressor] = None
        self._lgbm_fitted: bool = False
        self._lgbm_alpha: float = self.alpha
        self._lgbm_beta: float = self.beta
        self._lgbm_kappa: float = self.kappa
        self.running_mae_j: float = 0.0005

        # Sliding history buffers storing complete 11D-source task tuples
        max_buf = max(self.cfg.window_size_nls, self.cfg.window_size_lgbm)
        self._buf_L: Deque[float] = deque(maxlen=max_buf)
        self._buf_c: Deque[float] = deque(maxlen=max_buf)
        self._buf_d: Deque[float] = deque(maxlen=max_buf)
        self._buf_T_hat: Deque[float] = deque(maxlen=max_buf)
        self._buf_h: Deque[float] = deque(maxlen=max_buf)
        self._buf_R_prev: Deque[float] = deque(maxlen=max_buf)
        self._buf_E_rem_ratio: Deque[float] = deque(maxlen=max_buf)
        self._buf_e: Deque[float] = deque(maxlen=max_buf)

        # Tracking counters & parameter trajectory for Reviewer R1.3 plotting
        self.total_slots_seen: int = 0
        self._slots_since_lgbm_fit: int = 0
        self.param_history: List[Dict[str, float]] = []
        self._cached_slot_L: Optional[np.ndarray] = None
        self._cached_slot_pred: Optional[np.ndarray] = None

    @property
    def num_history_samples(self) -> int:
        """Current number of historical task samples stored in the sliding buffer."""
        return len(self._buf_e)

    @property
    def is_warmed_up(self) -> bool:
        """True once NLLS has been fitted after cold-start sample collection."""
        return self._nls_fitted

    def reset_episode(
        self,
        initial_battery_j: Optional[float] = None,
        expected_slots: Optional[int] = None,
    ) -> None:
        """Reset per-episode EEA quota metadata while retaining learned ECECM parameters & buffer."""
        self.eea.reset(initial_battery_j=initial_battery_j, expected_slots=expected_slots)

    def reset(
        self,
        clear_history: bool = False,
        initial_battery_j: Optional[float] = None,
        expected_slots: Optional[int] = None,
    ) -> None:
        """Reset episode state; optionally clear all historical samples & learned models."""
        self.reset_episode(initial_battery_j=initial_battery_j, expected_slots=expected_slots)
        if clear_history:
            self._buf_L.clear()
            self._buf_c.clear()
            self._buf_d.clear()
            self._buf_T_hat.clear()
            self._buf_h.clear()
            self._buf_R_prev.clear()
            self._buf_E_rem_ratio.clear()
            self._buf_e.clear()
            self.alpha = float(
                np.clip(self.cfg.init_alpha, self.cfg.alpha_bounds[0], self.cfg.alpha_bounds[1])
            )
            self.beta = float(
                np.clip(self.cfg.init_beta, self.cfg.beta_bounds[0], self.cfg.beta_bounds[1])
            )
            self.kappa = float(
                np.clip(self.cfg.init_kappa, self.cfg.kappa_bounds[0], self.cfg.kappa_bounds[1])
            )
            self._nls_fitted = False
            self._lgbm_model = None
            self._lgbm_fitted = False
            self._lgbm_alpha = self.alpha
            self._lgbm_beta = self.beta
            self._lgbm_kappa = self.kappa
            self.running_mae_j = 0.0005
            self.total_slots_seen = 0
            self._slots_since_lgbm_fit = 0
            self.param_history.clear()

    @staticmethod
    def build_lgbm_features(
        data_bits: np.ndarray,
        cycles_per_bit: np.ndarray,
        distances_m: np.ndarray,
        kappa: float,
        max_delay_s: Optional[np.ndarray] = None,
        channel_gains: Optional[np.ndarray] = None,
        prev_rate_bps: Optional[np.ndarray] = None,
        rem_energy_ratio: Optional[np.ndarray] = None,
        k_chip: float = DEFAULT_K_CHIP,
    ) -> np.ndarray:
        r"""Construct 11D locally-known pre-decision feature matrix of shape (K, 11):
        [L, c, d, T_hat, h, R_prev, L*c, L*(d**kappa), (L*c)/T_hat, K_n*((L*c)**3)/(T_hat**2), E_rem_ratio].
        """
        L = np.asarray(data_bits, dtype=np.float64).reshape(-1)
        k_len = L.size
        c = np.broadcast_to(np.asarray(cycles_per_bit, dtype=np.float64).reshape(-1), (k_len,))
        d = np.maximum(
            np.broadcast_to(np.asarray(distances_m, dtype=np.float64).reshape(-1), (k_len,)),
            EPS,
        )

        if max_delay_s is None:
            T_hat = np.full(k_len, DEFAULT_T_HAT_S, dtype=np.float64)
        else:
            T_hat = np.maximum(
                np.broadcast_to(np.asarray(max_delay_s, dtype=np.float64).reshape(-1), (k_len,)),
                EPS,
            )

        if channel_gains is None:
            h = channel_gain_from_distance_3d(d)
        else:
            h = np.maximum(
                np.broadcast_to(np.asarray(channel_gains, dtype=np.float64).reshape(-1), (k_len,)),
                1.0e-30,
            )

        if prev_rate_bps is None:
            R_prev = np.zeros(k_len, dtype=np.float64)
        else:
            R_prev = np.maximum(
                0.0,
                np.broadcast_to(np.asarray(prev_rate_bps, dtype=np.float64).reshape(-1), (k_len,)),
            )

        if rem_energy_ratio is None:
            E_ratio = np.ones(k_len, dtype=np.float64)
        else:
            E_ratio = np.clip(
                np.broadcast_to(
                    np.asarray(rem_energy_ratio, dtype=np.float64).reshape(-1), (k_len,)
                ),
                0.0,
                1.0,
            )

        lc = L * c
        ld_kappa = L * np.power(d, kappa)
        f_min_req = lc / T_hat
        e_local_min_est = float(k_chip) * (lc**3) / (T_hat**2)

        return np.column_stack(
            [
                L,
                c,
                d,
                T_hat,
                h,
                R_prev,
                lc,
                ld_kappa,
                f_min_req,
                e_local_min_est,
                E_ratio,
            ]
        )

    def predict_parametric(
        self,
        data_bits: np.ndarray,
        cycles_per_bit: np.ndarray,
        distances_m: np.ndarray,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        kappa: Optional[float] = None,
    ) -> np.ndarray:
        r"""Evaluate Eq. (13) parametric NLLS term \alpha * (L * c) + \beta * (L * d^{\kappa})."""
        L = np.asarray(data_bits, dtype=np.float64)
        c = np.asarray(cycles_per_bit, dtype=np.float64)
        d = np.maximum(np.asarray(distances_m, dtype=np.float64), EPS)
        a = self.alpha if alpha is None else float(alpha)
        b = self.beta if beta is None else float(beta)
        k = self.kappa if kappa is None else float(kappa)
        return a * (L * c) + b * (L * np.power(d, k))

    def predict_residual(
        self,
        data_bits: np.ndarray,
        cycles_per_bit: np.ndarray,
        distances_m: np.ndarray,
        max_delay_s: Optional[np.ndarray] = None,
        channel_gains: Optional[np.ndarray] = None,
        prev_rate_bps: Optional[np.ndarray] = None,
        rem_energy_ratio: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        r"""Evaluate residual correction \varepsilon_{n,m} (strictly 0 when disabled or unfitted)."""
        L = np.asarray(data_bits, dtype=np.float64)
        orig_shape = L.shape
        if (not self.use_error_correction) or (not self._lgbm_fitted) or (self._lgbm_model is None):
            return np.zeros(orig_shape, dtype=np.float64)

        X = self.build_lgbm_features(
            data_bits=data_bits,
            cycles_per_bit=cycles_per_bit,
            distances_m=distances_m,
            kappa=self._lgbm_kappa,
            max_delay_s=max_delay_s,
            channel_gains=channel_gains,
            prev_rate_bps=prev_rate_bps,
            rem_energy_ratio=rem_energy_ratio,
            k_chip=self.cfg.k_chip,
        )
        booster = self._lgbm_model.booster_
        eps_pred = np.asarray(booster.predict(X, num_threads=1), dtype=np.float64)
        return eps_pred.reshape(orig_shape)

    def predict(
        self,
        data_bits: np.ndarray,
        cycles_per_bit: np.ndarray,
        distances_m: np.ndarray,
        max_delay_s: Optional[np.ndarray] = None,
        channel_gains: Optional[np.ndarray] = None,
        prev_rate_bps: Optional[np.ndarray] = None,
        rem_energy_ratio: Optional[np.ndarray] = None,
        clip_non_negative: bool = True,
    ) -> np.ndarray:
        r"""Predict task energy E_{n,m}^{predict} = \alpha (L c) + \beta (L d^{\kappa}) + \varepsilon_{n,m}."""
        if self.use_error_correction and self._lgbm_fitted and self._lgbm_model is not None:
            e_param = self.predict_parametric(
                data_bits,
                cycles_per_bit,
                distances_m,
                alpha=self._lgbm_alpha,
                beta=self._lgbm_beta,
                kappa=self._lgbm_kappa,
            )
        else:
            e_param = self.predict_parametric(data_bits, cycles_per_bit, distances_m)
        e_res = self.predict_residual(
            data_bits=data_bits,
            cycles_per_bit=cycles_per_bit,
            distances_m=distances_m,
            max_delay_s=max_delay_s,
            channel_gains=channel_gains,
            prev_rate_bps=prev_rate_bps,
            rem_energy_ratio=rem_energy_ratio,
        )
        pred = e_param + e_res
        if clip_non_negative:
            return np.maximum(0.0, pred)
        return pred

    def _scaled_bounds(self, kappa_val: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Return scaled box bounds for a = alpha * _SCALE_LC and b = beta * _SCALE_L * d0^kappa."""
        a_lo = self.cfg.alpha_bounds[0] * _SCALE_LC
        a_hi = self.cfg.alpha_bounds[1] * _SCALE_LC
        scale_b = _SCALE_L * (_REF_DIST_M**kappa_val)
        b_lo = self.cfg.beta_bounds[0] * scale_b
        b_hi = self.cfg.beta_bounds[1] * scale_b
        return (a_lo, a_hi), (b_lo, b_hi)

    def _solve_2x2_bounded_linear_ls(
        self,
        u1: np.ndarray,
        u2: np.ndarray,
        y: np.ndarray,
        a_bounds: Tuple[float, float],
        b_bounds: Tuple[float, float],
    ) -> Tuple[float, float, float]:
        """Exact closed-form 2-variable box-constrained linear least squares min ||a*u1 + b*u2 - y||^2."""
        s11 = float(np.dot(u1, u1))
        s12 = float(np.dot(u1, u2))
        s22 = float(np.dot(u2, u2))
        y1 = float(np.dot(u1, y))
        y2 = float(np.dot(u2, y))

        det = s11 * s22 - s12 * s12
        candidates: List[Tuple[float, float]] = []
        if det > 1.0e-20:
            a_unc = (s22 * y1 - s12 * y2) / det
            b_unc = (s11 * y2 - s12 * y1) / det
            if a_bounds[0] <= a_unc <= a_bounds[1] and b_bounds[0] <= b_unc <= b_bounds[1]:
                r = a_unc * u1 + b_unc * u2 - y
                return a_unc, b_unc, float(np.dot(r, r))

        for a_fix in a_bounds:
            b_opt = (y2 - a_fix * s12) / max(s22, EPS)
            b_clamped = float(np.clip(b_opt, b_bounds[0], b_bounds[1]))
            candidates.append((a_fix, b_clamped))
        for b_fix in b_bounds:
            a_opt = (y1 - b_fix * s12) / max(s11, EPS)
            a_clamped = float(np.clip(a_opt, a_bounds[0], a_bounds[1]))
            candidates.append((a_clamped, b_fix))

        best_a, best_b, best_sse = candidates[0][0], candidates[0][1], float("inf")
        for ac, bc in candidates:
            r = ac * u1 + bc * u2 - y
            sse = float(np.dot(r, r))
            if sse < best_sse:
                best_a, best_b, best_sse = ac, bc, sse
        return best_a, best_b, best_sse

    def _fit_nls_arrays(
        self,
        L: np.ndarray,
        c: np.ndarray,
        d: np.ndarray,
        e: np.ndarray,
        warm_start: bool = True,
    ) -> float:
        r"""Fit (\alpha, \beta, \kappa) via constrained NLLS; returns fitted MSE (J^2)."""
        u1 = (L * c) / _SCALE_LC
        L_sc = L / _SCALE_L
        d_ratio = np.maximum(d, EPS) / _REF_DIST_M
        log_d_ratio = np.log(d_ratio)
        k_lo, k_hi = self.cfg.kappa_bounds

        if (not warm_start) or (not self._nls_fitted):
            grid_k = np.linspace(k_lo, k_hi, 13)
            best_sse = float("inf")
            a_cur, b_cur, k_cur = (
                self.alpha * _SCALE_LC,
                self.beta * _SCALE_L * (_REF_DIST_M**self.kappa),
                self.kappa,
            )
            for kv in grid_k:
                u2_g = L_sc * np.power(d_ratio, float(kv))
                ab_a, ab_b = self._scaled_bounds(float(kv))
                ac, bc, sse = self._solve_2x2_bounded_linear_ls(u1, u2_g, e, ab_a, ab_b)
                if sse < best_sse:
                    best_sse = sse
                    a_cur, b_cur, k_cur = ac, bc, float(kv)
        else:
            k_cur = float(np.clip(self.kappa, k_lo, k_hi))
            ab_a, ab_b = self._scaled_bounds(k_cur)
            a_cur = float(np.clip(self.alpha * _SCALE_LC, ab_a[0], ab_a[1]))
            b_cur = float(
                np.clip(self.beta * _SCALE_L * (_REF_DIST_M**k_cur), ab_b[0], ab_b[1])
            )

        if self.cfg.nls_solver == "scipy_trf":
            la_lo, la_hi = math.log(self.cfg.alpha_bounds[0]), math.log(self.cfg.alpha_bounds[1])
            lb_lo, lb_hi = math.log(self.cfg.beta_bounds[0]), math.log(self.cfg.beta_bounds[1])
            alpha0 = np.clip(a_cur / _SCALE_LC, self.cfg.alpha_bounds[0], self.cfg.alpha_bounds[1])
            beta0 = np.clip(
                b_cur / (_SCALE_L * (_REF_DIST_M**k_cur)),
                self.cfg.beta_bounds[0],
                self.cfg.beta_bounds[1],
            )
            x0 = np.array([math.log(alpha0), math.log(beta0), k_cur], dtype=np.float64)
            lc_raw = L * c
            d_pos = np.maximum(d, EPS)
            log_d_raw = np.log(d_pos)

            def _res_fn(x: np.ndarray) -> np.ndarray:
                al = math.exp(float(x[0]))
                be = math.exp(float(x[1]))
                ka = float(x[2])
                return al * lc_raw + be * (L * np.power(d_pos, ka)) - e

            def _jac_fn(x: np.ndarray) -> np.ndarray:
                al = math.exp(float(x[0]))
                be = math.exp(float(x[1]))
                ka = float(x[2])
                term1 = al * lc_raw
                term2 = be * (L * np.power(d_pos, ka))
                return np.column_stack([term1, term2, term2 * log_d_raw])

            sol = least_squares(
                _res_fn,
                x0=x0,
                jac=_jac_fn,
                bounds=([la_lo, lb_lo, k_lo], [la_hi, lb_hi, k_hi]),
                method="trf",
                ftol=1.0e-6,
                xtol=1.0e-6,
                gtol=1.0e-6,
                max_nfev=max(10, self.cfg.nls_max_iters * 2),
            )
            self.alpha = float(
                np.clip(math.exp(float(sol.x[0])), self.cfg.alpha_bounds[0], self.cfg.alpha_bounds[1])
            )
            self.beta = float(
                np.clip(math.exp(float(sol.x[1])), self.cfg.beta_bounds[0], self.cfg.beta_bounds[1])
            )
            self.kappa = float(np.clip(float(sol.x[2]), k_lo, k_hi))
            final_res = sol.fun
            self._nls_fitted = True
            return float(np.mean(final_res * final_res))

        u2 = L_sc * np.power(d_ratio, k_cur)
        ab_a, ab_b = self._scaled_bounds(k_cur)
        a_cur, b_cur, sse_cur = self._solve_2x2_bounded_linear_ls(u1, u2, e, ab_a, ab_b)
        res = a_cur * u1 + b_cur * u2 - e
        lam = 1.0e-3

        for _ in range(self.cfg.nls_max_iters):
            j2 = b_cur * u2 * log_d_ratio
            J = np.column_stack([u1, u2, j2])
            H = J.T @ J
            g = J.T @ res

            diag_h = np.maximum(np.diag(H), 1.0e-12)
            H_damped = H + lam * np.diag(diag_h)
            try:
                delta = np.linalg.solve(H_damped, -g)
            except np.linalg.LinAlgError:
                break

            k_cand = float(np.clip(k_cur + float(delta[2]), k_lo, k_hi))
            ab_a_c, ab_b_c = self._scaled_bounds(k_cand)
            a_cand = float(np.clip(a_cur + float(delta[0]), ab_a_c[0], ab_a_c[1]))
            b_cand = float(np.clip(b_cur + float(delta[1]), ab_b_c[0], ab_b_c[1]))

            u2_cand = L_sc * np.power(d_ratio, k_cand)
            res_cand = a_cand * u1 + b_cand * u2_cand - e
            sse_cand = float(np.dot(res_cand, res_cand))

            a_vp, b_vp, sse_vp = self._solve_2x2_bounded_linear_ls(
                u1, u2_cand, e, ab_a_c, ab_b_c
            )
            if sse_vp < sse_cand:
                a_cand, b_cand, sse_cand = a_vp, b_vp, sse_vp
                res_cand = a_cand * u1 + b_cand * u2_cand - e

            if sse_cand < sse_cur:
                rel_impr = (sse_cur - sse_cand) / max(sse_cur, EPS)
                k_delta = abs(k_cand - k_cur)
                a_cur, b_cur, k_cur = a_cand, b_cand, k_cand
                u2, res, sse_cur = u2_cand, res_cand, sse_cand
                lam = max(1.0e-7, lam * 0.5)
                if rel_impr < 1.0e-7 and k_delta < 1.0e-6:
                    break
            else:
                lam = min(1.0e5, lam * 5.0)

        self.kappa = float(np.clip(k_cur, k_lo, k_hi))
        self.alpha = float(
            np.clip(a_cur / _SCALE_LC, self.cfg.alpha_bounds[0], self.cfg.alpha_bounds[1])
        )
        self.beta = float(
            np.clip(
                b_cur / (_SCALE_L * (_REF_DIST_M**self.kappa)),
                self.cfg.beta_bounds[0],
                self.cfg.beta_bounds[1],
            )
        )
        self._nls_fitted = True
        return float(sse_cur / max(1, e.size))

    def _fit_lgbm_arrays(
        self,
        L: np.ndarray,
        c: np.ndarray,
        d: np.ndarray,
        e: np.ndarray,
        T_hat: Optional[np.ndarray] = None,
        h: Optional[np.ndarray] = None,
        R_prev: Optional[np.ndarray] = None,
        E_rem_ratio: Optional[np.ndarray] = None,
    ) -> None:
        r"""Fit LightGBM regressor on residuals \varepsilon = e - [\alpha (L*c) + \beta (L*d^{\kappa})]."""
        if not self.use_error_correction:
            self._lgbm_fitted = False
            self._lgbm_model = None
            return

        e_param = self.predict_parametric(L, c, d)
        residuals = e - e_param
        self._lgbm_alpha = self.alpha
        self._lgbm_beta = self.beta
        self._lgbm_kappa = self.kappa
        X = self.build_lgbm_features(
            data_bits=L,
            cycles_per_bit=c,
            distances_m=d,
            kappa=self._lgbm_kappa,
            max_delay_s=T_hat,
            channel_gains=h,
            prev_rate_bps=R_prev,
            rem_energy_ratio=E_rem_ratio,
            k_chip=self.cfg.k_chip,
        )

        params = dict(self.cfg.lgbm_params)
        params["min_child_samples"] = min(
            int(params.get("min_child_samples", 18)),
            max(5, L.size // 4),
        )
        params.setdefault("verbosity", -1)
        params.setdefault("random_state", self.cfg.seed)

        model = lgb.LGBMRegressor(**params)
        model.fit(X, residuals)
        self._lgbm_model = model
        self._lgbm_fitted = True
        self._slots_since_lgbm_fit = 0

        # Update running residual MAE estimate on recent tail samples
        tail = min(256, X.shape[0])
        eps_hat = np.asarray(model.booster_.predict(X[-tail:], num_threads=1), dtype=np.float64)
        pred_tail = np.maximum(0.0, e_param[-tail:] + eps_hat)
        mae_est = float(np.mean(np.abs(e[-tail:] - pred_tail)))
        self.running_mae_j = float(np.clip(mae_est, 1.0e-4, 0.004))

    def fit(
        self,
        data_bits: np.ndarray,
        cycles_per_bit: np.ndarray,
        distances_m: np.ndarray,
        energies_j: np.ndarray,
        max_delay_s: Optional[np.ndarray] = None,
        channel_gains: Optional[np.ndarray] = None,
        prev_rate_bps: Optional[np.ndarray] = None,
        rem_energy_ratio: Optional[np.ndarray] = None,
        warm_start: bool = False,
        record_to_buffer: bool = True,
    ) -> Dict[str, float]:
        r"""Batch fit NLLS parameters (\alpha, \beta, \kappa) and (if enabled) LightGBM residual model."""
        L = np.asarray(data_bits, dtype=np.float64).reshape(-1)
        c = np.asarray(cycles_per_bit, dtype=np.float64).reshape(-1)
        d = np.asarray(distances_m, dtype=np.float64).reshape(-1)
        e = np.asarray(energies_j, dtype=np.float64).reshape(-1)
        if not (L.size == c.size == d.size == e.size and L.size >= 4):
            raise ValueError(f"Expected matching arrays with >= 4 samples, got size {L.size}")

        T_arr = (
            np.full(L.size, DEFAULT_T_HAT_S, dtype=np.float64)
            if max_delay_s is None
            else np.asarray(max_delay_s, dtype=np.float64).reshape(-1)
        )
        h_arr = (
            channel_gain_from_distance_3d(d)
            if channel_gains is None
            else np.asarray(channel_gains, dtype=np.float64).reshape(-1)
        )
        R_arr = (
            np.zeros(L.size, dtype=np.float64)
            if prev_rate_bps is None
            else np.asarray(prev_rate_bps, dtype=np.float64).reshape(-1)
        )
        E_rat_arr = (
            np.ones(L.size, dtype=np.float64)
            if rem_energy_ratio is None
            else np.asarray(rem_energy_ratio, dtype=np.float64).reshape(-1)
        )

        if record_to_buffer:
            self.record_samples(
                data_bits=L,
                cycles_per_bit=c,
                distances_m=d,
                energies_j=e,
                max_delay_s=T_arr,
                channel_gains=h_arr,
                prev_rate_bps=R_arr,
                rem_energy_ratio=E_rat_arr,
            )

        t0 = time.perf_counter()
        w_nls = min(L.size, self.cfg.window_size_nls)
        nls_mse = self._fit_nls_arrays(
            L[-w_nls:], c[-w_nls:], d[-w_nls:], e[-w_nls:], warm_start=warm_start
        )
        nls_ms = (time.perf_counter() - t0) * 1.0e3

        if self.use_error_correction:
            w_lgbm = min(L.size, self.cfg.window_size_lgbm)
            self._fit_lgbm_arrays(
                L[-w_lgbm:],
                c[-w_lgbm:],
                d[-w_lgbm:],
                e[-w_lgbm:],
                T_hat=T_arr[-w_lgbm:],
                h=h_arr[-w_lgbm:],
                R_prev=R_arr[-w_lgbm:],
                E_rem_ratio=E_rat_arr[-w_lgbm:],
            )

        rec = {
            "slot_idx": float(self.total_slots_seen),
            "alpha": self.alpha,
            "beta": self.beta,
            "kappa": self.kappa,
            "nls_mse_j2": nls_mse,
            "nls_time_ms": nls_ms,
            "num_samples": float(w_nls),
        }
        self.param_history.append(rec)
        return rec

    def record_samples(
        self,
        data_bits: np.ndarray,
        cycles_per_bit: np.ndarray,
        distances_m: np.ndarray,
        energies_j: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
        max_delay_s: Optional[np.ndarray] = None,
        channel_gains: Optional[np.ndarray] = None,
        prev_rate_bps: Optional[np.ndarray] = None,
        rem_energy_ratio: Optional[np.ndarray] = None,
    ) -> int:
        """Append valid executed task tuples to the sliding window buffer."""
        L = np.asarray(data_bits, dtype=np.float64).reshape(-1)
        c = np.asarray(cycles_per_bit, dtype=np.float64).reshape(-1)
        d = np.asarray(distances_m, dtype=np.float64).reshape(-1)
        e = np.asarray(energies_j, dtype=np.float64).reshape(-1)
        T_arr = (
            np.full(L.size, DEFAULT_T_HAT_S, dtype=np.float64)
            if max_delay_s is None
            else np.asarray(max_delay_s, dtype=np.float64).reshape(-1)
        )
        h_arr = (
            channel_gain_from_distance_3d(d)
            if channel_gains is None
            else np.asarray(channel_gains, dtype=np.float64).reshape(-1)
        )
        R_arr = (
            np.zeros(L.size, dtype=np.float64)
            if prev_rate_bps is None
            else np.asarray(prev_rate_bps, dtype=np.float64).reshape(-1)
        )
        E_rat_arr = (
            np.ones(L.size, dtype=np.float64)
            if rem_energy_ratio is None
            else np.asarray(rem_energy_ratio, dtype=np.float64).reshape(-1)
        )

        if valid_mask is not None:
            mask = np.asarray(valid_mask, dtype=bool).reshape(-1)
        else:
            mask = np.isfinite(e) & (e > 0.0)

        self._buf_L.extend(L[mask].tolist())
        self._buf_c.extend(c[mask].tolist())
        self._buf_d.extend(d[mask].tolist())
        self._buf_T_hat.extend(T_arr[mask].tolist())
        self._buf_h.extend(h_arr[mask].tolist())
        self._buf_R_prev.extend(R_arr[mask].tolist())
        self._buf_E_rem_ratio.extend(E_rat_arr[mask].tolist())
        self._buf_e.extend(e[mask].tolist())
        return int(np.sum(mask))

    def _buffer_arrays(self) -> Dict[str, np.ndarray]:
        n_buf = self.num_history_samples
        return {
            "L": np.fromiter(self._buf_L, dtype=np.float64, count=n_buf),
            "c": np.fromiter(self._buf_c, dtype=np.float64, count=n_buf),
            "d": np.fromiter(self._buf_d, dtype=np.float64, count=n_buf),
            "T_hat": np.fromiter(self._buf_T_hat, dtype=np.float64, count=n_buf),
            "h": np.fromiter(self._buf_h, dtype=np.float64, count=n_buf),
            "R_prev": np.fromiter(self._buf_R_prev, dtype=np.float64, count=n_buf),
            "E_rem_ratio": np.fromiter(self._buf_E_rem_ratio, dtype=np.float64, count=n_buf),
            "e": np.fromiter(self._buf_e, dtype=np.float64, count=n_buf),
        }

    def export_history_dict(self) -> Dict[str, Any]:
        """Serialize learned ECECM parameters and full 11D sliding history buffers."""
        return {
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "kappa": float(self.kappa),
            "running_mae_j": float(self.running_mae_j),
            "nls_fitted": bool(self.is_warmed_up),
            "buf_L": list(self._buf_L),
            "buf_c": list(self._buf_c),
            "buf_d": list(self._buf_d),
            "buf_T_hat": list(self._buf_T_hat),
            "buf_h": list(self._buf_h),
            "buf_R_prev": list(self._buf_R_prev),
            "buf_E_rem_ratio": list(self._buf_E_rem_ratio),
            "buf_e": list(self._buf_e),
        }

    def load_history_dict(self, state_dict: Dict[str, Any], refit: bool = True) -> bool:
        """Restore ECECM historical samples from checkpoint dictionary and optionally refit."""
        buf_L = state_dict.get("buf_L", [])
        if len(buf_L) < 50:
            return False
        L = np.asarray(buf_L, dtype=np.float64)
        c = np.asarray(state_dict["buf_c"], dtype=np.float64)
        d = np.asarray(state_dict["buf_d"], dtype=np.float64)
        e = np.asarray(state_dict["buf_e"], dtype=np.float64)
        T_hat = (
            np.asarray(state_dict["buf_T_hat"], dtype=np.float64)
            if "buf_T_hat" in state_dict and len(state_dict["buf_T_hat"]) == L.size
            else None
        )
        h = (
            np.asarray(state_dict["buf_h"], dtype=np.float64)
            if "buf_h" in state_dict and len(state_dict["buf_h"]) == L.size
            else None
        )
        R_prev = (
            np.asarray(state_dict["buf_R_prev"], dtype=np.float64)
            if "buf_R_prev" in state_dict and len(state_dict["buf_R_prev"]) == L.size
            else None
        )
        E_rat = (
            np.asarray(state_dict["buf_E_rem_ratio"], dtype=np.float64)
            if "buf_E_rem_ratio" in state_dict and len(state_dict["buf_E_rem_ratio"]) == L.size
            else None
        )
        self.record_samples(
            data_bits=L,
            cycles_per_bit=c,
            distances_m=d,
            energies_j=e,
            max_delay_s=T_hat,
            channel_gains=h,
            prev_rate_bps=R_prev,
            rem_energy_ratio=E_rat,
        )
        if "running_mae_j" in state_dict:
            self.running_mae_j = float(state_dict["running_mae_j"])
        if refit and self.num_history_samples >= 4:
            arrs = self._buffer_arrays()
            self.fit(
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
        return True

    def update_online(
        self,
        data_bits: np.ndarray,
        cycles_per_bit: np.ndarray,
        distances_m: np.ndarray,
        energies_j: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
        max_delay_s: Optional[np.ndarray] = None,
        channel_gains: Optional[np.ndarray] = None,
        prev_rate_bps: Optional[np.ndarray] = None,
        rem_energy_ratio: Optional[np.ndarray] = None,
        force_lgbm_retrain: bool = False,
    ) -> Dict[str, Any]:
        """Record one slot's realized tasks, run warm-started NLLS update, and periodically retrain LightGBM."""
        t_start = time.perf_counter()

        # Track out-of-sample online prediction MAE on valid samples before updating parameters
        if self._nls_fitted:
            L_in = np.asarray(data_bits, dtype=np.float64).reshape(-1)
            e_in = np.asarray(energies_j, dtype=np.float64).reshape(-1)
            vm = (
                np.asarray(valid_mask, dtype=bool).reshape(-1)
                if valid_mask is not None
                else (np.isfinite(e_in) & (e_in > 0.0))
            )
            if np.any(vm):
                if (
                    self._cached_slot_pred is not None
                    and self._cached_slot_L is not None
                    and self._cached_slot_L.shape == L_in.shape
                    and np.array_equal(self._cached_slot_L, L_in)
                ):
                    pred_pre = self._cached_slot_pred[vm]
                else:
                    pred_pre = self.predict(
                        data_bits=L_in[vm],
                        cycles_per_bit=np.asarray(cycles_per_bit, dtype=np.float64).reshape(-1)[vm],
                        distances_m=np.asarray(distances_m, dtype=np.float64).reshape(-1)[vm],
                        max_delay_s=None
                        if max_delay_s is None
                        else np.asarray(max_delay_s, dtype=np.float64).reshape(-1)[vm],
                        channel_gains=None
                        if channel_gains is None
                        else np.asarray(channel_gains, dtype=np.float64).reshape(-1)[vm],
                        prev_rate_bps=None
                        if prev_rate_bps is None
                        else np.asarray(prev_rate_bps, dtype=np.float64).reshape(-1)[vm],
                        rem_energy_ratio=None
                        if rem_energy_ratio is None
                        else np.asarray(rem_energy_ratio, dtype=np.float64).reshape(-1)[vm],
                        clip_non_negative=True,
                    )
                slot_mae = float(np.mean(np.abs(e_in[vm] - pred_pre)))
                self.running_mae_j = float(
                    np.clip(0.92 * self.running_mae_j + 0.08 * slot_mae, 1.0e-4, 0.060)
                )
        self._cached_slot_L = None
        self._cached_slot_pred = None

        added = self.record_samples(
            data_bits=data_bits,
            cycles_per_bit=cycles_per_bit,
            distances_m=distances_m,
            energies_j=energies_j,
            valid_mask=valid_mask,
            max_delay_s=max_delay_s,
            channel_gains=channel_gains,
            prev_rate_bps=prev_rate_bps,
            rem_energy_ratio=rem_energy_ratio,
        )
        self.total_slots_seen += 1
        self._slots_since_lgbm_fit += 1

        n_buf = self.num_history_samples
        if n_buf < self.cfg.cold_start_samples:
            return {
                "warmed_up": False,
                "added_samples": added,
                "num_history_samples": n_buf,
                "nls_updated": False,
                "lgbm_retrained": False,
                "elapsed_ms": (time.perf_counter() - t_start) * 1.0e3,
            }

        run_nls = (
            (not self._nls_fitted)
            or (self.cfg.post_warmup_nls_interval <= 1)
            or (self.total_slots_seen <= 30)
            or ((self.total_slots_seen % max(1, self.cfg.post_warmup_nls_interval)) == 0)
        )
        should_retrain_lgbm = (
            self.use_error_correction
            and n_buf >= self.cfg.min_lgbm_samples
            and (
                force_lgbm_retrain
                or (not self._lgbm_fitted)
                or (self._slots_since_lgbm_fit >= self.cfg.lgbm_retrain_interval)
            )
        )

        nls_ms = 0.0
        nls_mse = float("nan")
        lgbm_retrained = False

        if run_nls or should_retrain_lgbm:
            arrs = self._buffer_arrays()
            if run_nls:
                t_nls0 = time.perf_counter()
                w_nls = min(n_buf, self.cfg.window_size_nls)
                nls_mse = self._fit_nls_arrays(
                    arrs["L"][-w_nls:],
                    arrs["c"][-w_nls:],
                    arrs["d"][-w_nls:],
                    arrs["e"][-w_nls:],
                    warm_start=self._nls_fitted,
                )
                nls_ms = (time.perf_counter() - t_nls0) * 1.0e3
                self.param_history.append(
                    {
                        "slot_idx": float(self.total_slots_seen),
                        "alpha": self.alpha,
                        "beta": self.beta,
                        "kappa": self.kappa,
                        "nls_mse_j2": nls_mse,
                        "nls_time_ms": nls_ms,
                        "num_samples": float(w_nls),
                    }
                )

            if should_retrain_lgbm:
                w_lgbm = min(n_buf, self.cfg.window_size_lgbm)
                self._fit_lgbm_arrays(
                    arrs["L"][-w_lgbm:],
                    arrs["c"][-w_lgbm:],
                    arrs["d"][-w_lgbm:],
                    arrs["e"][-w_lgbm:],
                    T_hat=arrs["T_hat"][-w_lgbm:],
                    h=arrs["h"][-w_lgbm:],
                    R_prev=arrs["R_prev"][-w_lgbm:],
                    E_rem_ratio=arrs["E_rem_ratio"][-w_lgbm:],
                )
                lgbm_retrained = True

        return {
            "warmed_up": True,
            "added_samples": added,
            "num_history_samples": n_buf,
            "nls_updated": run_nls,
            "lgbm_retrained": lgbm_retrained,
            "alpha": self.alpha,
            "beta": self.beta,
            "kappa": self.kappa,
            "running_mae_j": self.running_mae_j,
            "nls_mse_j2": nls_mse,
            "nls_time_ms": nls_ms,
            "elapsed_ms": (time.perf_counter() - t_start) * 1.0e3,
        }

    def update(self, step_info: Dict[str, Any]) -> Dict[str, Any]:
        """Update online from MECIIoTEnv step_info, keeping strictly successful admitted tasks."""
        admitted = step_info.get("admitted", step_info["energy_j"] > 0.0)
        succ = (
            (step_info["success"] == 1)
            if "success" in step_info
            else np.ones_like(admitted, dtype=bool)
        )
        valid = admitted & (step_info["energy_j"] > 0.0) & succ
        return self.update_online(
            data_bits=step_info["data_bits"],
            cycles_per_bit=step_info["cycles_per_bit"],
            distances_m=step_info["distances_3d_m"],
            energies_j=step_info["energy_j"],
            valid_mask=valid,
            max_delay_s=step_info.get("max_delay_s"),
            channel_gains=step_info.get("channel_gains"),
            prev_rate_bps=step_info.get("pre_prev_rate_bps"),
            rem_energy_ratio=step_info.get("pre_rem_energy_ratio"),
        )

    def allocate_budgets(
        self,
        data_bits: np.ndarray,
        cycles_per_bit: np.ndarray,
        distances_m: np.ndarray,
        rem_energy_j: np.ndarray,
        initial_battery_j: Optional[float] = None,
        max_delay_s: Optional[np.ndarray] = None,
        channel_gains: Optional[np.ndarray] = None,
        prev_rate_bps: Optional[np.ndarray] = None,
        rem_energy_ratio: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Allocate tight per-slot energy budgets E_{n,m} (EEA during cold-start, ECECM afterward)."""
        rem = np.maximum(0.0, np.asarray(rem_energy_j, dtype=np.float64))
        if not self._nls_fitted:
            return self.eea.allocate_budgets(
                rem_energy_j=rem, initial_battery_j=initial_battery_j
            )

        e_tot = self.cfg.initial_battery_j if initial_battery_j is None else float(initial_battery_j)
        e_rat = rem / max(e_tot, EPS) if rem_energy_ratio is None else rem_energy_ratio

        pred_e = self.predict(
            data_bits=data_bits,
            cycles_per_bit=cycles_per_bit,
            distances_m=distances_m,
            max_delay_s=max_delay_s,
            channel_gains=channel_gains,
            prev_rate_bps=prev_rate_bps,
            rem_energy_ratio=e_rat,
            clip_non_negative=True,
        )
        self._cached_slot_L = np.asarray(data_bits, dtype=np.float64).reshape(-1).copy()
        self._cached_slot_pred = np.asarray(pred_e, dtype=np.float64).reshape(-1).copy()
        mae_pad = (
            self.cfg.running_mae_weight * self.running_mae_j
            if self._nls_fitted
            else 0.0
        )
        budget = np.maximum(
            self.cfg.budget_margin_factor * pred_e + mae_pad,
            self.cfg.min_budget_floor_j,
        )
        cap_rem = rem * min(1.0, max(0.0, float(self.cfg.max_rem_share)))
        return np.clip(budget, 0.0, cap_rem)

    def get_parameter_trajectory(self) -> Dict[str, np.ndarray]:
        r"""Export recorded (\alpha_m, \beta_m, \kappa_m) evolution arrays for Reviewer R1.3 figures."""
        if not self.param_history:
            empty = np.empty(0, dtype=np.float64)
            return {
                "slot_idx": empty,
                "alpha": empty,
                "beta": empty,
                "kappa": empty,
                "nls_mse_j2": empty,
                "nls_time_ms": empty,
            }
        keys = ("slot_idx", "alpha", "beta", "kappa", "nls_mse_j2", "nls_time_ms")
        return {
            k: np.array([row[k] for row in self.param_history], dtype=np.float64) for k in keys
        }

    def evaluate(
        self,
        data_bits: np.ndarray,
        cycles_per_bit: np.ndarray,
        distances_m: np.ndarray,
        energies_j: np.ndarray,
        max_delay_s: Optional[np.ndarray] = None,
        channel_gains: Optional[np.ndarray] = None,
        prev_rate_bps: Optional[np.ndarray] = None,
        rem_energy_ratio: Optional[np.ndarray] = None,
    ) -> RegressionMetrics:
        """Evaluate R^2, RMSE, and MAE against ground-truth task energy consumption."""
        y_pred = self.predict(
            data_bits=data_bits,
            cycles_per_bit=cycles_per_bit,
            distances_m=distances_m,
            max_delay_s=max_delay_s,
            channel_gains=channel_gains,
            prev_rate_bps=prev_rate_bps,
            rem_energy_ratio=rem_energy_ratio,
            clip_non_negative=True,
        )
        return compute_regression_metrics(energies_j, y_pred)

    def __call__(self, ctx: Dict[str, np.ndarray]) -> np.ndarray:
        """Callable hook compatible with MECIIoTEnv.set_budget_predictor."""
        if "distances_3d_m" in ctx:
            d_m = ctx["distances_3d_m"]
        else:
            d_m = distance_from_channel_gain(ctx["channel_gains"])
        e_total = (
            float(ctx["initial_battery_j"])
            if "initial_battery_j" in ctx
            else self.cfg.initial_battery_j
        )
        return self.allocate_budgets(
            data_bits=ctx["data_bits"],
            cycles_per_bit=ctx["cycles_per_bit"],
            distances_m=d_m,
            rem_energy_j=ctx["rem_energy_j"],
            initial_battery_j=e_total,
            max_delay_s=ctx.get("max_delay_s"),
            channel_gains=ctx.get("channel_gains"),
            prev_rate_bps=ctx.get("prev_rate_bps"),
            rem_energy_ratio=ctx.get("rem_energy_ratio"),
        )
