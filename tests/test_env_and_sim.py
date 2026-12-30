"""End-to-end physics, Gymnasium check_env, curriculum arenas, and telemetry tests."""

from __future__ import annotations

import math
from pathlib import Path
from gymnasium.utils.env_checker import check_env
import numpy as np

from tivabat.config import TivaBatConfig
from tivabat.control.mixer import mix_throttle_steering
from tivabat.envs.tivabat_env import TivaBatEnv
from tivabat.training.evaluate import evaluate_policy

ROOT = Path(__file__).resolve().parents[1]


def test_gymnasium_check_env_ideal_and_realistic() -> None:
    for cfg_name in ("configs/baseline_ideal.yaml", "configs/default.yaml"):
        cfg = TivaBatConfig.from_yaml(ROOT / cfg_name)
        cfg.reward.max_episode_steps = 40
        env = TivaBatEnv(cfg)
        try:
            check_env(env, skip_render_check=True)
        finally:
            env.close()


def test_4wd_skid_steer_physics_directions() -> None:
    cfg = TivaBatConfig.from_yaml(ROOT / "configs/baseline_ideal.yaml")
    cfg.arena.obstacle_density = 0.0  # Open empty room
    cfg.arena.size_m = 8.0
    env = TivaBatEnv(cfg)
    try:
        env.reset(seed=7)
        # Put robot at center facing +X (yaw = 0)
        assert env.data is not None and env.model is not None
        env.data.qpos[0] = 0.0
        env.data.qpos[1] = 0.0
        env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        env.data.qvel[:] = 0.0

        # Drive forward for 0.6s -> X must increase substantially
        pwm_fwd = mix_throttle_steering(0.9, 0.0)
        for _ in range(300):
            env._physics_substep(pwm_fwd)
        x_fwd, y_fwd, _ = env._get_robot_pose()
        assert x_fwd > 0.20
        assert abs(y_fwd) < 0.08

        # Reset and spin LEFT (+steering) for 0.6s -> yaw must increase (+CCW)
        env.data.qpos[0] = 0.0
        env.data.qpos[1] = 0.0
        env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        env.data.qvel[:] = 0.0
        pwm_left = mix_throttle_steering(0.0, 0.8)
        for _ in range(300):
            env._physics_substep(pwm_left)
        _, _, yaw_left = env._get_robot_pose()
        assert yaw_left > math.radians(25.0)

        # Reset and spin RIGHT (-steering) for 0.6s -> yaw must decrease (-CW)
        env.data.qpos[0] = 0.0
        env.data.qpos[1] = 0.0
        env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        env.data.qvel[:] = 0.0
        pwm_right = mix_throttle_steering(0.0, -0.8)
        for _ in range(300):
            env._physics_substep(pwm_right)
        _, _, yaw_right = env._get_robot_pose()
        assert yaw_right < -math.radians(25.0)
    finally:
        env.close()


def test_curriculum_levels_and_live_stage3_execution(tmp_path: Path) -> None:
    cfg = TivaBatConfig.from_yaml(ROOT / "configs/default.yaml")
    cfg.reward.max_episode_steps = 80
    env = TivaBatEnv(cfg)
    try:
        for level in ("L1", "L2", "L3"):
            env.set_arena_level(level)
            obs, info = env.reset(seed=10)
            assert obs.shape == env.observation_space.shape
            assert info["arena_level"] == level
            assert not info["collided"]
            for _ in range(15):
                obs, rew, term, trunc, info = env.step(np.array([0.6, 0.0], dtype=np.float32))
                assert np.all(np.isfinite(obs))
                assert math.isfinite(rew)
                if term or trunc:
                    break
    finally:
        env.close()

    # Evaluate heuristic baseline and verify telemetry plot + JSON metrics generation
    plot_file = tmp_path / "telemetry_test.png"
    json_file = tmp_path / "metrics_test.json"
    cfg.arena.level = "L2"
    cfg.reward.max_episode_steps = 100
    metrics = evaluate_policy(
        cfg,
        policy_spec="heuristic",
        n_episodes=2,
        seed=42,
        telemetry_plot_path=plot_file,
        metrics_json_path=json_file,
    )
    assert metrics["episodes"] == 2
    assert metrics["mean_distance_m"] > 0.5
    assert plot_file.exists() and plot_file.stat().st_size > 10_000
    assert json_file.exists() and json_file.stat().st_size > 50


def test_stage1_internal_and_unmeasured_sweep_masking() -> None:
    cfg = TivaBatConfig.from_yaml(ROOT / "configs/baseline_ideal.yaml")
    env = TivaBatEnv(cfg)
    try:
        obs, info = env.reset(seed=42)
        # After reset, internal Stage 1 cruise advances until Stage 2 triggers (or sim_time ends)
        n_slots = len(cfg.stages.stage2_scan_angles_deg)
        dists = obs[0 : 2 * n_slots : 2]
        ages = obs[1 : 2 * n_slots : 2]
        # Any unmeasured/stale slot (age >= 0.999) MUST have masked distance 0.0 (not 1.0!)
        stale_mask = ages >= 0.999
        assert np.allclose(dists[stale_mask], 0.0)
        assert info["stage"] == 2 or info["sim_time_sec"] >= cfg.reward.max_episode_sim_time_sec
    finally:
        env.close()


def test_deadend_showcase_moves_and_triggers_static_wise_bat(tmp_path: Path) -> None:
    from tivabat.training.demo import record_stage3_deadend_showcase

    cfg = TivaBatConfig.from_yaml(ROOT / "configs/default.yaml")
    cfg.domain_randomization.enabled = False
    vid_out = tmp_path / "deadend.mp4"
    _, info = record_stage3_deadend_showcase(cfg, vid_out, policy_spec="heuristic", fps=10)
    assert vid_out.exists() and vid_out.stat().st_size > 20_000
    assert info["total_distance_m"] > 0.8
    assert info["stage3_entries"] >= 1
