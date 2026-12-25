r"""Comprehensive unit tests for Phase 1: Physics, Multi-AGV Coupling, and Closed-Form Projection.

Verifies all hard physical and mathematical requirements for the IEEE TNSE resubmission:
  1. Decimal data units (1 KB = 8e3 bits, 1 MB = 8e6 bits), 50m x 50m InF workshop geometry
     (d_{n,m} in [1.5, 17.7412] m), smooth 2D Markov mobility temporal correlation, and channel gain.
  2. Offloading communication energy bound: every successful offloading task strictly satisfies
         e_{n,m}^{comm} <= P_{n,max} * \hat{T}_{n,m} <= 0.024 J.
  3. Local computing energy bound (R5.5): every successful local computing task strictly satisfies
         e_{n,m}^{local} <= K_n * F_{n,max}^3 * \hat{T}_{n,m} <= 0.1875 J.
  4. Battery non-overdraft invariant: cumulative consumed energy of every AGV strictly satisfies
         \sum_m e_{n,m} <= E_n  and  E_{n,m}^{rem} >= 0.
  5. Multi-AGV resource sharing coupling monotonicity (R2.2, R4.1, R5.1): under fixed per-AGV
     conditions, increasing concurrent offloading AGVs from N = 1 -> 10 -> 50 strictly decreases
     per-AGV bandwidth B_{n,m}, strictly increases edge delay T^{process}, and monotonically
     decreases average system energy efficiency.
  6. Closed-form feasible region projection \Pi_{A_{n,m}}: <1e-7 bisection precision, automatic
     cross-mode switching, mandatory admission (no strategic dropping), R3.2 fallback modes,
     9D normalized observation invertibility, and non-cumulative cooperative rewards.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from mec_jtora.constants import (
    BITS_PER_KB,
    BITS_PER_MB,
    BYTES_PER_KB,
    BYTES_PER_MB,
    DEFAULT_MAX_COMM_ENERGY_J,
    DEFAULT_MAX_LOCAL_ENERGY_J,
    FOUR_PI,
    SPEED_OF_LIGHT,
    kb_to_bits,
    kb_to_mb,
)
from mec_jtora.envs.feasibility import (
    FeasibilityProjector,
    compute_comm_delay_and_energy,
)
from mec_jtora.envs.mec_iiot_env import MECIIoTEnv


def test_units_workshop_geometry_and_markov_mobility() -> None:
    """Verify unit definitions, 3D RRU distance bounds, channel formula, and Markov mobility."""
    assert BYTES_PER_KB == 1.0e3
    assert BITS_PER_KB == 8.0e3
    assert BYTES_PER_MB == 1.0e6
    assert BITS_PER_MB == 8.0e6
    assert kb_to_bits(1.0) == 8.0e3
    assert kb_to_mb(1000.0) == 1.0

    env = MECIIoTEnv(num_agvs=20, seed=123)
    # Reference full-bandwidth noise power: B_T * N_0 = 20e6 * 5e-17 = 1.0e-9 W
    assert math.isclose(
        env.total_bandwidth_hz * env.noise_psd_w_per_hz, 1.0e-9, rel_tol=1e-12
    )

    # Check exact 3D distance extremes on 50m x 50m floor with 4 symmetric RRUs
    assert math.isclose(env.mobility.min_3d_dist_m, 1.5, rel_tol=1e-12)
    expected_max_d = math.sqrt(12.5**2 + 12.5**2 + 1.5**2)  # 17.741194999... m
    assert math.isclose(env.mobility.max_3d_dist_m, expected_max_d, rel_tol=1e-12)
    assert 17.74 < env.mobility.max_3d_dist_m < 17.75

    # Verify channel gain formula h = A_d * (3e8 / (4 * pi * f_c * d))^{d_e}
    test_d = np.array([1.5, 10.0, expected_max_d])
    expected_h = 3.0 * (SPEED_OF_LIGHT / (FOUR_PI * 915.0e6 * test_d)) ** 3.0
    np.testing.assert_allclose(env.mobility.channel_gain_from_distance(test_d), expected_h, rtol=1e-12)

    # Simulate 200 mobility steps and verify bounds + smooth temporal correlation
    pos_prev, d_prev, h_prev = env.mobility.reset()
    log_h_history = [np.log(h_prev)]
    for _ in range(200):
        pos_next, d_next, h_next = env.mobility.step()
        assert np.all(pos_next >= 0.0) and np.all(pos_next <= 50.0)
        assert np.all(env.mobility.speeds >= 0.8) and np.all(env.mobility.speeds <= 1.5)
        assert np.all(d_next >= 1.5 - 1e-12) and np.all(d_next <= expected_max_d + 1e-12)

        # Single-slot Euclidean displacement cannot exceed v_max * \Delta t = 1.5 * 0.2 = 0.30 m
        disp = np.linalg.norm(pos_next - pos_prev, axis=-1)
        assert np.all(disp <= 1.5 * 0.2 + 1e-12)

        pos_prev = pos_next
        log_h_history.append(np.log(h_next))

    # Lag-1 autocorrelation of log channel gain across trajectory must be strongly positive
    arr = np.stack(log_h_history, axis=0)  # (201, 20)
    x0 = arr[:-1].reshape(-1)
    x1 = arr[1:].reshape(-1)
    corr = float(np.corrcoef(x0, x1)[0, 1])
    assert corr > 0.95, f"Expected high temporal channel correlation, got {corr:.4f}"


def test_strict_physical_energy_and_delay_bounds_random_and_extreme_policies() -> None:
    """Verify strict physical upper bounds on comm energy (<= 0.024 J) and local energy (<= 0.1875 J)."""
    env = MECIIoTEnv(num_agvs=10, seed=2026)
    rng = np.random.default_rng(2026)

    total_succ_offload = 0
    total_succ_local = 0

    # Test random continuous actions, all-max offload actions, and all-max local actions
    policy_modes = ["random", "random", "max_power_offload", "max_freq_local", "tight_battery"]

    for ep_idx, mode in enumerate(policy_modes):
        cur_env = (
            MECIIoTEnv(config={"agv": {"initial_battery_j": 0.35}}, num_agvs=10, seed=100 + ep_idx)
            if mode == "tight_battery"
            else env
        )
        obs, _ = cur_env.reset(seed=500 + ep_idx)
        assert obs.shape == (10, 9)
        assert np.all(obs >= 0.0) and np.all(obs <= 1.0)

        ep_energy_accum = np.zeros(cur_env.num_agvs, dtype=np.float64)

        for _ in range(cur_env.slots_per_episode):
            if mode == "random" or mode == "tight_battery":
                actions = rng.uniform(0.0, 1.0, size=(cur_env.num_agvs, 3))
            elif mode == "max_power_offload":
                actions = np.tile(np.array([[0.0, 1.0, 1.0]]), (cur_env.num_agvs, 1))
            else:  # "max_freq_local"
                # Generous slot budget to test true hardware/delay local energy ceiling
                cur_env.set_current_energy_budgets(np.full(cur_env.num_agvs, 0.50))
                actions = np.tile(np.array([[1.0, 1.0, 1.0]]), (cur_env.num_agvs, 1))

            obs, rewards, terminated, truncated, info = cur_env.step(actions)
            assert obs.shape == (10, 9)
            assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
            assert rewards.shape == (10,)
            assert np.all(np.isfinite(rewards))

            energy_j = info["energy_j"]
            t_hat = info["max_delay_s"]
            succ = info["success"] == 1
            off_succ = succ & info["offload_mask"]
            loc_succ = succ & info["local_mask"]

            # 1. All successful offloading tasks: e^{comm} <= P_{n,max} * \hat{T}_{n,m} <= 0.024 J
            if np.any(off_succ):
                total_succ_offload += int(np.sum(off_succ))
                comm_ub = cur_env.p_max_w * t_hat[off_succ]
                assert np.all(energy_j[off_succ] > 0.0)
                assert np.all(energy_j[off_succ] <= comm_ub + 1e-15)
                assert np.all(comm_ub <= DEFAULT_MAX_COMM_ENERGY_J + 1e-15)
                assert np.all(energy_j[off_succ] <= DEFAULT_MAX_COMM_ENERGY_J)
                assert np.all(info["total_delay_s"][off_succ] <= t_hat[off_succ] + 1e-12)

            # 2. All successful local tasks: e^{local} <= K_n * F_{n,max}^3 * \hat{T}_{n,m} <= 0.1875 J
            if np.any(loc_succ):
                total_succ_local += int(np.sum(loc_succ))
                local_ub = cur_env.k_chip * (cur_env.f_max_hz**3) * t_hat[loc_succ]
                assert np.all(energy_j[loc_succ] > 0.0)
                assert np.all(energy_j[loc_succ] <= local_ub + 1e-15)
                assert np.all(local_ub <= DEFAULT_MAX_LOCAL_ENERGY_J + 1e-15)
                assert np.all(energy_j[loc_succ] <= DEFAULT_MAX_LOCAL_ENERGY_J)
                assert np.all(info["total_delay_s"][loc_succ] <= t_hat[loc_succ] + 1e-12)

            # 3. Cumulative energy of every AGV strictly <= E_n, remaining battery >= 0
            ep_energy_accum += energy_j
            assert np.all(info["rem_energy_j"] >= 0.0)
            assert np.all(info["used_energy_j"] <= cur_env.initial_battery_j)
            assert np.all(ep_energy_accum <= cur_env.initial_battery_j)

            if terminated or truncated:
                break

        # Verify tight_battery episode actually reached near-zero remaining battery without overdraft
        if mode == "tight_battery":
            assert np.min(cur_env.rem_energy_j) < 0.05
            assert np.all(cur_env.rem_energy_j >= 0.0)
            assert np.all(ep_energy_accum <= cur_env.initial_battery_j)

    assert total_succ_offload > 500
    assert total_succ_local > 200


def test_multi_agv_congestion_monotonicity_1_10_50() -> None:
    """Verify bandwidth decreases, edge delay increases, and average system EE monotonically
    decreases as concurrent offloading AGVs scale from N = 1 -> 10 -> 50 under fixed conditions.
    """
    agv_counts = [1, 10, 50]
    bw_list = []
    t_proc_list = []
    sys_ee_list = []
    mean_ee_list = []

    fixed_L_bits = kb_to_bits(10.0)  # 8.0e4 bits (0.010 MB)
    fixed_c = 500.0                  # 4.0e7 cycles/task -> at N=50, T_proc = 2.0e9 / 2.5e10 = 0.080 s
    fixed_t_hat = 0.12               # 120 ms deadline (T_comm ~ 28 ms + T_proc 80 ms = 108 ms <= 120 ms)

    for n_agvs in agv_counts:
        env = MECIIoTEnv(num_agvs=n_agvs, seed=77)
        fixed_pos = np.tile(np.array([[20.0, 20.0]]), (n_agvs, 1))
        env.reset(seed=77, initial_positions=fixed_pos)

        # Hold per-AGV task & generous slot budget completely identical across N = 1, 10, 50
        env.data_bits = np.full(n_agvs, fixed_L_bits, dtype=np.float64)
        env.cycles_per_bit = np.full(n_agvs, fixed_c, dtype=np.float64)
        env.max_delay_s = np.full(n_agvs, fixed_t_hat, dtype=np.float64)
        env.set_current_energy_budgets(np.full(n_agvs, 0.05, dtype=np.float64))

        # All N AGVs choose offloading (\tilde{x} = 0.0) at identical transmit power (\tilde{P} = 0.5 -> 0.1 W)
        actions = np.tile(np.array([[0.0, 0.5, 0.5]]), (n_agvs, 1))
        _, _, _, _, info = env.step(actions, use_oracle_congestion_in_projection=True)

        assert info["num_offloading"] == n_agvs
        assert np.all(info["success"] == 1), f"Expected all tasks to succeed at N={n_agvs}"

        bw = float(np.mean(info["bandwidth_hz"]))
        t_proc = float(np.mean(info["edge_proc_delay_s"]))
        sys_ee = float(info["system_ee_mb_per_j"])
        mean_ee = float(info["mean_agv_ee_mb_per_j"])

        # Exact single-AGV degeneration check: T^{process} == L * c / f_e
        if n_agvs == 1:
            assert math.isclose(
                t_proc, (fixed_L_bits * fixed_c) / env.f_edge_hz, rel_tol=1e-12
            )

        bw_list.append(bw)
        t_proc_list.append(t_proc)
        sys_ee_list.append(sys_ee)
        mean_ee_list.append(mean_ee)

    # Strict monotonicity assertions across N = 1 -> 10 -> 50
    assert bw_list[0] > bw_list[1] > bw_list[2]
    assert math.isclose(bw_list[0], 20.0e6)
    assert math.isclose(bw_list[1], 2.0e6)
    assert math.isclose(bw_list[2], 0.4e6)

    assert t_proc_list[0] < t_proc_list[1] < t_proc_list[2]
    assert sys_ee_list[0] > sys_ee_list[1] > sys_ee_list[2]
    assert mean_ee_list[0] > mean_ee_list[1] > mean_ee_list[2]


def test_projection_bisection_precision_switching_and_fallback_modes() -> None:
    """Verify <1e-7 bisection precision, automatic mode switching, mandatory admission, and R3.2 fallbacks."""
    proj = FeasibilityProjector()

    # 1. Vectorized bisection precision (< 1e-7) when energy budget tightly binds P_{max}
    L_bits = np.array([kb_to_bits(35.0)])
    c_cpb = np.array([700.0])
    t_hat = np.array([0.11])
    h_gain = np.array([4.0e-8])
    bw_hz = np.array([2.0e6])
    t_proc = np.array([0.04])

    _, _, e_at_pmax = compute_comm_delay_and_energy(
        np.array([0.2]), L_bits, h_gain, bw_hz, proj.noise_psd_w_per_hz
    )
    # Pick a tight budget strictly inside (e_min, e_at_pmax)
    tight_budget = np.array([0.45 * float(e_at_pmax[0])])
    res = proj.project(
        raw_actions=np.array([[0.1, 1.0, 0.5]]),  # Requests max power 0.2 W in offload mode
        data_bits=L_bits,
        cycles_per_bit=c_cpb,
        max_delay_s=t_hat,
        channel_gain=h_gain,
        rem_energy_j=np.array([2.0]),
        pred_budget_j=tight_budget,
        est_bandwidth_hz=bw_hz,
        est_edge_delay_s=t_proc,
    )
    assert res.admitted[0] and res.x_exec[0] == 0
    _, _, e_proj = compute_comm_delay_and_energy(
        res.p_exec_w, L_bits, h_gain, bw_hz, proj.noise_psd_w_per_hz
    )
    assert e_proj[0] <= tight_budget[0]
    assert abs(float(tight_budget[0] - e_proj[0])) < 1.0e-7

    # 2. Automatic mode switching & mandatory admission (no strategic packet dropping)
    # Case A: Prefers local (\tilde{x} = 0.9), but L*c / \hat{T} = 3.6e8 / 0.085 = 4.235 GHz > F_{max} (2.5 GHz)
    res_a = proj.project(
        raw_actions=np.array([[0.9, 0.5, 0.8]]),
        data_bits=np.array([kb_to_bits(45.0)]),
        cycles_per_bit=np.array([1000.0]),
        max_delay_s=np.array([0.085]),
        channel_gain=np.array([2.0e-7]),
        rem_energy_j=np.array([2.0]),
        pred_budget_j=np.array([0.05]),
        est_bandwidth_hz=np.array([4.0e6]),
        est_edge_delay_s=np.array([0.03]),
    )
    assert res_a.admitted[0]
    assert not res_a.local_feasible[0] and res_a.offload_feasible[0]
    assert res_a.x_exec[0] == 0 and res_a.mode_switched[0]

    # Case B: Prefers offload (\tilde{x} = 0.1), but est_edge_delay_s = 0.115 s > \hat{T} = 0.10 s
    res_b = proj.project(
        raw_actions=np.array([[0.1, 0.5, 0.6]]),
        data_bits=np.array([kb_to_bits(20.0)]),
        cycles_per_bit=np.array([600.0]),
        max_delay_s=np.array([0.10]),
        channel_gain=np.array([2.0e-7]),
        rem_energy_j=np.array([2.0]),
        pred_budget_j=np.array([0.08]),
        est_bandwidth_hz=np.array([1.0e6]),
        est_edge_delay_s=np.array([0.115]),
    )
    assert res_b.admitted[0]
    assert res_b.local_feasible[0] and not res_b.offload_feasible[0]
    assert res_b.x_exec[0] == 1 and res_b.mode_switched[0]

    # 3. R3.2 fallback ablation switches: "no_fallback" vs "protected" vs "unbounded_fallback"
    # Force offload infeasible so local e_min (~0.0092 J) is the task's minimum energy,
    # while predicted budget E_{n,m} = 0.002 J < e_min and E_{n,m}^{rem} = 1.0 J.
    common_kwargs = dict(
        raw_actions=np.array([[0.8, 0.5, 1.0]]),
        data_bits=np.array([kb_to_bits(20.0)]),
        cycles_per_bit=np.array([600.0]),
        max_delay_s=np.array([0.10]),
        channel_gain=np.array([1.0e-7]),
        rem_energy_j=np.array([1.0]),
        pred_budget_j=np.array([0.002]),
        est_bandwidth_hz=np.array([1.0e6]),
        est_edge_delay_s=np.array([0.12]),  # Offload infeasible
    )
    r_none = proj.project(**common_kwargs, fallback_mode="no_fallback")
    r_prot = proj.project(**common_kwargs, fallback_mode="protected")
    r_unbd = proj.project(**common_kwargs, fallback_mode="unbounded_fallback")

    assert not r_none.admitted[0]
    assert r_prot.admitted[0] and r_prot.fallback_triggered[0]
    assert r_unbd.admitted[0] and r_unbd.fallback_triggered[0]
    assert math.isclose(
        float(r_prot.effective_budget_j[0]),
        1.25 * float(r_prot.min_task_energy_j[0]),
        rel_tol=1e-12,
    )
    assert float(r_prot.effective_budget_j[0]) <= 0.20 * 1.0
    assert math.isclose(float(r_unbd.effective_budget_j[0]), 1.0, rel_tol=1e-12)
    assert float(r_unbd.f_exec_hz[0]) > float(r_prot.f_exec_hz[0])


def test_observation_bijection_and_cooperative_reward_structure() -> None:
    """Verify exact analytical invertibility of 9D observations and immediate cooperative reward."""
    env = MECIIoTEnv(num_agvs=10, seed=999)
    obs, _ = env.reset(seed=999)
    raw = env.get_raw_observations()
    reconstructed = env.denormalize_obs(obs)
    np.testing.assert_allclose(reconstructed, raw, rtol=1e-11, atol=1e-15)

    # Step once and verify non-cumulative immediate reward formula:
    # r_{n,m} = (1 - \lambda_{coop}) * \widetilde{EE}_{n,m} + \lambda_{coop} * mean_j(\widetilde{EE}_{j,m})
    actions = np.random.default_rng(999).uniform(0.0, 1.0, size=(10, 3))
    next_obs, rewards, _, _, info = env.step(actions)
    np.testing.assert_allclose(env.denormalize_obs(next_obs), env.get_raw_observations(), rtol=1e-11, atol=1e-15)

    scaled_ee = info["scaled_ee"]
    expected_rewards = (1.0 - env.lambda_coop) * scaled_ee + env.lambda_coop * np.mean(scaled_ee)
    np.testing.assert_allclose(rewards, expected_rewards, rtol=1e-12, atol=1e-12)
