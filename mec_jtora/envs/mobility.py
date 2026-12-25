r"""3GPP TR 38.901 InF indoor factory AGV mobility and distributed RRU channel model.

Models a 50m x 50m (2500 m^2) industrial workshop with 4 assembly lines and 4
symmetrically deployed distributed RRUs at:
    (12.5, 12.5), (12.5, 37.5), (37.5, 12.5), (37.5, 37.5) m
with antenna height difference 1.5 m, yielding 3D distance d_{n,m} in [1.5, 17.7412] m.
AGVs follow a smooth bounded 2D Markov random waypoint trajectory with speed in
[0.8, 1.5] m/s and slot duration \Delta t = 0.2 s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from mec_jtora.constants import FOUR_PI, SPEED_OF_LIGHT


@dataclass(frozen=True)
class WorkshopChannelConfig:
    """Configuration for the 50m x 50m industrial workshop, mobility, and RRU channel."""

    width_m: float = 50.0
    height_m: float = 50.0
    rru_positions: Tuple[Tuple[float, float], ...] = (
        (12.5, 12.5),
        (12.5, 37.5),
        (37.5, 12.5),
        (37.5, 37.5),
    )
    antenna_height_diff_m: float = 1.5
    slot_duration_s: float = 0.2
    speed_min_mps: float = 0.8
    speed_max_mps: float = 1.5
    markov_memory: float = 0.85
    waypoint_reach_radius_m: float = 1.0
    heading_noise_std_rad: float = 0.12
    antenna_gain: float = 3.0
    carrier_freq_hz: float = 915.0e6
    path_loss_exponent: float = 3.0


def _wrap_to_pi(angles: np.ndarray) -> np.ndarray:
    """Wrap angles in radians into (-pi, pi]."""
    return (angles + np.pi) % (2.0 * np.pi) - np.pi


class IndustrialWorkshopMobility:
    """Smooth bounded 2D Markov random waypoint mobility & distributed RRU channel model."""

    def __init__(
        self,
        num_agvs: int,
        config: Optional[WorkshopChannelConfig] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        if num_agvs < 1:
            raise ValueError(f"num_agvs must be >= 1, got {num_agvs}")
        self.num_agvs = int(num_agvs)
        self.cfg = config or WorkshopChannelConfig()
        self.rng = rng if rng is not None else np.random.default_rng(42)

        self.rru_xy = np.asarray(self.cfg.rru_positions, dtype=np.float64)
        if self.rru_xy.ndim != 2 or self.rru_xy.shape[1] != 2:
            raise ValueError(f"rru_positions must have shape (R, 2), got {self.rru_xy.shape}")

        # Theoretical min/max 3D distances and corresponding channel gains on [0, W] x [0, H]
        self.min_3d_dist_m = float(self.cfg.antenna_height_diff_m)
        corners = np.array(
            [
                [0.0, 0.0],
                [0.0, self.cfg.height_m],
                [self.cfg.width_m, 0.0],
                [self.cfg.width_m, self.cfg.height_m],
                [0.5 * self.cfg.width_m, 0.5 * self.cfg.height_m],
            ],
            dtype=np.float64,
        )
        corner_d2 = np.min(
            np.sum((corners[:, None, :] - self.rru_xy[None, :, :]) ** 2, axis=-1),
            axis=-1,
        )
        self.max_3d_dist_m = float(
            math.sqrt(float(np.max(corner_d2)) + self.cfg.antenna_height_diff_m**2)
        )
        self.max_channel_gain = float(self.channel_gain_from_distance(np.array([self.min_3d_dist_m]))[0])
        self.min_channel_gain = float(self.channel_gain_from_distance(np.array([self.max_3d_dist_m]))[0])

        # Dynamic state variables initialized in reset()
        self.positions = np.zeros((self.num_agvs, 2), dtype=np.float64)
        self.waypoints = np.zeros((self.num_agvs, 2), dtype=np.float64)
        self.speeds = np.zeros(self.num_agvs, dtype=np.float64)
        self.headings = np.zeros(self.num_agvs, dtype=np.float64)
        self.assembly_lines = np.arange(self.num_agvs, dtype=np.int64) % 4

        self.reset()

    def _sample_waypoints(self, indices: Sequence[int] | np.ndarray) -> np.ndarray:
        """Sample waypoints across the 4 assembly-line bays (80% intra-bay, 20% cross-bay)."""
        idx = np.asarray(indices, dtype=np.int64)
        k = idx.size
        if k == 0:
            return np.empty((0, 2), dtype=np.float64)

        bay_height = self.cfg.height_m / 4.0
        lines = self.assembly_lines[idx]
        cross_bay = self.rng.random(k) < 0.20

        wx = self.rng.uniform(0.0, self.cfg.width_m, size=k)
        wy_intra = (lines + self.rng.uniform(0.0, 1.0, size=k)) * bay_height
        wy_cross = self.rng.uniform(0.0, self.cfg.height_m, size=k)
        wy = np.where(cross_bay, wy_cross, wy_intra)
        return np.stack([wx, wy], axis=-1)

    def reset(
        self,
        rng: Optional[np.random.Generator] = None,
        initial_positions: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reset AGV positions, speeds, headings, and return (positions, distances_3d, channel_gains)."""
        if rng is not None:
            self.rng = rng

        if initial_positions is not None:
            pos = np.asarray(initial_positions, dtype=np.float64)
            if pos.shape != (self.num_agvs, 2):
                raise ValueError(f"Expected initial_positions shape {(self.num_agvs, 2)}, got {pos.shape}")
            self.positions = np.clip(
                pos,
                [0.0, 0.0],
                [self.cfg.width_m, self.cfg.height_m],
            )
        else:
            # Stratified initial placement across the 4 assembly lines covering [0, W] x [0, H]
            bay_height = self.cfg.height_m / 4.0
            x0 = self.rng.uniform(0.0, self.cfg.width_m, size=self.num_agvs)
            y0 = (self.assembly_lines + self.rng.uniform(0.0, 1.0, size=self.num_agvs)) * bay_height
            self.positions = np.stack([x0, y0], axis=-1)

        all_idx = np.arange(self.num_agvs, dtype=np.int64)
        self.waypoints = self._sample_waypoints(all_idx)
        # Ensure initial waypoints are not already within reach radius
        for _ in range(5):
            too_close = (
                np.linalg.norm(self.waypoints - self.positions, axis=-1)
                <= self.cfg.waypoint_reach_radius_m
            )
            if not np.any(too_close):
                break
            self.waypoints[too_close] = self._sample_waypoints(np.flatnonzero(too_close))

        self.speeds = self.rng.uniform(
            self.cfg.speed_min_mps,
            self.cfg.speed_max_mps,
            size=self.num_agvs,
        )
        delta = self.waypoints - self.positions
        self.headings = np.arctan2(delta[:, 1], delta[:, 0])

        d3d, gains = self.compute_distances_and_gains(self.positions)
        return self.positions.copy(), d3d, gains

    def step(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""Advance all AGVs by one slot (\Delta t) using smooth 2D Gauss-Markov waypoint dynamics."""
        # Resample waypoints for AGVs that have reached their target
        dist_to_wp = np.linalg.norm(self.waypoints - self.positions, axis=-1)
        reached = np.flatnonzero(dist_to_wp <= self.cfg.waypoint_reach_radius_m)
        if reached.size > 0:
            self.waypoints[reached] = self._sample_waypoints(reached)

        # Desired heading toward current target waypoint
        delta = self.waypoints - self.positions
        desired_headings = np.arctan2(delta[:, 1], delta[:, 0])
        heading_diff = _wrap_to_pi(desired_headings - self.headings)

        # 1st-order Gauss-Markov speed update bounded in [v_min, v_max]
        alpha = self.cfg.markov_memory
        v_mean = 0.5 * (self.cfg.speed_min_mps + self.cfg.speed_max_mps)
        v_std = 0.25 * (self.cfg.speed_max_mps - self.cfg.speed_min_mps)
        speed_noise = self.rng.normal(0.0, v_std * math.sqrt(max(0.0, 1.0 - alpha**2)), size=self.num_agvs)
        self.speeds = np.clip(
            alpha * self.speeds + (1.0 - alpha) * v_mean + speed_noise,
            self.cfg.speed_min_mps,
            self.cfg.speed_max_mps,
        )

        # Smooth Markov steering toward waypoint + small Gaussian perturbation
        heading_noise = self.rng.normal(0.0, self.cfg.heading_noise_std_rad, size=self.num_agvs)
        self.headings = _wrap_to_pi(
            self.headings + (1.0 - alpha + 0.15) * heading_diff + heading_noise
        )

        # Advance position over \Delta t
        step_dist = self.speeds * self.cfg.slot_duration_s
        vel_xy = np.stack([np.cos(self.headings), np.sin(self.headings)], axis=-1) * step_dist[:, None]
        next_pos = self.positions + vel_xy

        # Smooth specular reflection on workshop boundaries [0, width_m] x [0, height_m]
        vx = vel_xy[:, 0].copy()
        vy = vel_xy[:, 1].copy()

        hit_left = next_pos[:, 0] < 0.0
        if np.any(hit_left):
            next_pos[hit_left, 0] = -next_pos[hit_left, 0]
            vx[hit_left] = -vx[hit_left]

        hit_right = next_pos[:, 0] > self.cfg.width_m
        if np.any(hit_right):
            next_pos[hit_right, 0] = 2.0 * self.cfg.width_m - next_pos[hit_right, 0]
            vx[hit_right] = -vx[hit_right]

        hit_bottom = next_pos[:, 1] < 0.0
        if np.any(hit_bottom):
            next_pos[hit_bottom, 1] = -next_pos[hit_bottom, 1]
            vy[hit_bottom] = -vy[hit_bottom]

        hit_top = next_pos[:, 1] > self.cfg.height_m
        if np.any(hit_top):
            next_pos[hit_top, 1] = 2.0 * self.cfg.height_m - next_pos[hit_top, 1]
            vy[hit_top] = -vy[hit_top]

        # Safety clamp against multi-bounce corner edge cases (step_dist <= 0.3m << 50m)
        self.positions = np.clip(
            next_pos,
            [0.0, 0.0],
            [self.cfg.width_m, self.cfg.height_m],
        )
        self.headings = np.arctan2(vy, vx)

        d3d, gains = self.compute_distances_and_gains(self.positions)
        return self.positions.copy(), d3d, gains

    def channel_gain_from_distance(self, distance_3d_m: np.ndarray) -> np.ndarray:
        """Compute h_{n,m} = A_d * (3e8 / (4 * pi * f_c * d_{n,m}))^{d_e}."""
        d = np.asarray(distance_3d_m, dtype=np.float64)
        base = SPEED_OF_LIGHT / (FOUR_PI * self.cfg.carrier_freq_hz * d)
        return self.cfg.antenna_gain * np.power(base, self.cfg.path_loss_exponent)

    def compute_distances_and_gains(
        self, positions: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute 3D distance to nearest RRU and channel gain for each AGV."""
        pos = self.positions if positions is None else np.asarray(positions, dtype=np.float64)
        diff = pos[:, None, :] - self.rru_xy[None, :, :]  # (N, R, 2)
        min_d2_2d = np.min(np.sum(diff * diff, axis=-1), axis=-1)  # (N,)
        d3d = np.sqrt(min_d2_2d + self.cfg.antenna_height_diff_m**2)
        gains = self.channel_gain_from_distance(d3d)
        return d3d, gains
