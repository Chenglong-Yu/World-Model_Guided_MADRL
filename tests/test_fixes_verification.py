"""Unit tests verifying the 4 targeted physical & algorithmic fixes."""

from __future__ import annotations

import numpy as np

from mec_jtora.algos import MADDQNAgent, MADQNAgent
from mec_jtora.constants import kb_to_bits
from mec_jtora.energy_control import ECECM, ECECMConfig, EqualEnergyAllocator
from mec_jtora.envs import FeasibilityProjector, MECIIoTEnv
from mec_jtora.utils.metrics import detect_convergence_episode


def test_fix1_calibrated_85ghz_mec_capacity() -> None:
    """Verify default MEC compute capacity is calibrated to 85 GHz (8.5e10 cycles/s)."""
    env = MECIIoTEnv(num_agvs=20, seed=42)
    assert np.isclose(env.f_edge_hz, 8.5e10)


def test_fix2_linear_parameterized_projection_and_strict_discrete_dqn() -> None:
    """Verify [min, max(E_bar)] linear mapping (no zero-clip free optimum) & discrete DQN levels."""
    proj = FeasibilityProjector()

    # Identical interior action \tilde{P} = 0.25, \tilde{f} = 0.25 must consume strictly MORE
    # energy under a loose budget than under a tight ECECM budget!
    common = dict(
        raw_actions=np.array([[0.1, 0.25, 0.25]]),
        data_bits=np.array([kb_to_bits(30.0)]),
        cycles_per_bit=np.array([750.0]),
        max_delay_s=np.array([0.10]),
        channel_gain=np.array([5.0e-8]),
        rem_energy_j=np.array([2.0]),
        est_bandwidth_hz=np.array([2.0e6]),
        est_edge_delay_s=np.array([0.02]),
        fallback_mode="no_fallback",
    )
    res_tight = proj.project(**common, pred_budget_j=np.array([0.0012]))
    res_loose = proj.project(**common, pred_budget_j=np.array([0.0200]))
    assert res_tight.admitted[0] and res_loose.admitted[0]
    assert float(res_loose.p_exec_w[0]) > float(res_tight.p_exec_w[0]) * 1.5

    # Discrete MADDQN / MADQN must strictly execute predefined discrete hardware levels
    env = MECIIoTEnv(num_agvs=10, seed=101)
    obs, _ = env.reset(seed=101)
    for cls in (MADDQNAgent, MADQNAgent):
        agent = cls(num_agents=10, config=env.cfg, device="cpu", seed=101)
        actions, _ = agent.select_actions(obs, env=env, explore=False)
        obs, _, _, _, info = env.step(actions)
        adm = info["admitted"]
        off = adm & (info["x_exec"] == 0)
        loc = adm & (info["x_exec"] == 1)
        if np.any(off):
            for p_val in info["p_exec_w"][off]:
                assert np.min(np.abs(agent.p_levels_w - p_val)) < 1.0e-11
        if np.any(loc):
            for f_val in info["f_exec_hz"][loc]:
                assert np.min(np.abs(agent.f_levels_hz - f_val)) < 1.0e-3


def test_fix3_ececm_11d_features_high_r2() -> None:
    """Verify 11D locally-known feature LightGBM achieves R^2 >= 0.93 on deterministic mixed modes."""
    eea = EqualEnergyAllocator(initial_battery_j=15.0, expected_slots=100)
    env = MECIIoTEnv(
        config={"agv": {"initial_battery_j": 15.0}},
        num_agvs=10,
        seed=42,
        budget_predictor=eea,
    )
    ececm_full = ECECM(ECECMConfig.from_dict(env.cfg), use_error_correction=True)
    ececm_noec = ECECM(ECECMConfig.from_dict(env.cfg), use_error_correction=False)

    for ep in range(12):
        obs, _ = env.reset(seed=200 + ep)
        for _ in range(100):
            f_req = (env.data_bits * env.cycles_per_bit) / env.max_delay_s
            pref_loc = (f_req <= 0.98 * env.f_max_hz) & ((obs[:, 1] >= 0.65) | (obs[:, 3] < 0.28))
            act = np.stack(
                [
                    np.where(pref_loc, 0.85, 0.15),
                    0.12 + 0.20 * obs[:, 0] + 0.22 * (1.0 - obs[:, 3]),
                    0.08 + 0.10 * (obs[:, 0] * obs[:, 1]),
                ],
                axis=-1,
            )
            obs, _, _, _, info = env.step(act)
            ececm_full.update(info)
            ececm_noec.update(info)

    arrs = ececm_full._buffer_arrays()
    ececm_full.fit(
        arrs["L"],
        arrs["c"],
        arrs["d"],
        arrs["e"],
        max_delay_s=arrs["T_hat"],
        channel_gains=arrs["h"],
        prev_rate_bps=arrs["R_prev"],
        rem_energy_ratio=arrs["E_rem_ratio"],
        warm_start=True,
        record_to_buffer=False,
    )
    ececm_noec.fit(
        arrs["L"],
        arrs["c"],
        arrs["d"],
        arrs["e"],
        warm_start=True,
        record_to_buffer=False,
    )

    yt_list, yf_list, yn_list = [], [], []
    for tep in range(3):
        obs, _ = env.reset(seed=900 + tep)
        for _ in range(100):
            L_s, c_s, d_s = env.data_bits.copy(), env.cycles_per_bit.copy(), env.distances_3d_m.copy()
            T_s, h_s, R_s = env.max_delay_s.copy(), env.channel_gains.copy(), env.prev_rate_bps.copy()
            E_r = (env.rem_energy_j / env.initial_battery_j).copy()
            pf = ececm_full.predict(L_s, c_s, d_s, T_s, h_s, R_s, E_r)
            pn = ececm_noec.predict(L_s, c_s, d_s, T_s, h_s, R_s, E_r)

            f_req = (L_s * c_s) / T_s
            pref_loc = (f_req <= 0.98 * env.f_max_hz) & ((obs[:, 1] >= 0.65) | (obs[:, 3] < 0.28))
            act = np.stack(
                [
                    np.where(pref_loc, 0.85, 0.15),
                    0.12 + 0.20 * obs[:, 0] + 0.22 * (1.0 - obs[:, 3]),
                    0.08 + 0.10 * (obs[:, 0] * obs[:, 1]),
                ],
                axis=-1,
            )
            obs, _, _, _, info = env.step(act)
            vm = info["admitted"] & (info["success"] == 1) & (info["energy_j"] > 0.0)
            yt_list.append(info["energy_j"][vm])
            yf_list.append(pf[vm])
            yn_list.append(pn[vm])

    from mec_jtora.energy_control.ececm import compute_regression_metrics

    m_full = compute_regression_metrics(np.concatenate(yt_list), np.concatenate(yf_list))
    m_noec = compute_regression_metrics(np.concatenate(yt_list), np.concatenate(yn_list))
    assert m_full.r2 >= 0.93, f"Expected Full ECECM R^2 >= 0.93, got {m_full.r2:.4f}"
    assert m_full.r2 > m_noec.r2 + 0.40


def test_fix4_sustained_settling_time_rejects_overshoot_oscillation() -> None:
    """Verify Sustained Settling Time rejects early overshoot/dip until permanent settling."""
    t = np.arange(1, 2001, dtype=np.float64)
    # Curve A settles smoothly to 150 by episode ~120
    curve_smooth = 150.0 * (1.0 - np.exp(-t / 35.0))
    # Curve B reaches 150 at ep 200, then dips to 120 around ep 450, only settling to 150 at ep ~650
    dip = -32.0 * np.exp(-((t - 480.0) ** 2) / (2.0 * 70.0**2))
    curve_osc = 150.0 * (1.0 - np.exp(-t / 55.0)) + dip

    c_a = detect_convergence_episode(curve_smooth)
    c_b = detect_convergence_episode(curve_osc)
    assert c_a["convergence_episode"] < 200
    assert c_b["convergence_episode"] > 540
