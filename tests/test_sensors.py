"""Tests for realistic servo dynamics and MuJoCo multi-ray ultrasonic acoustics."""

from __future__ import annotations

import math
import mujoco
import numpy as np

from tivabat.config import ServoConfig, TivaBatConfig
from tivabat.sim.mjcf_builder import ArenaLayout, ArenaObstacle, build_mjcf
from tivabat.sim.servo import ServoActuator
from tivabat.sim.ultrasonic import UltrasonicSensor


def test_servo_latency_slew_settling_backlash_and_offset() -> None:
    cfg = ServoConfig(
        enable_realistic_servo=True,
        slew_rate_deg_per_sec=200.0,
        settling_time_sec=0.05,
        command_latency_sec=0.02,
        zero_offset_deg=2.5,
        backlash_deg=2.0,
    )
    servo = ServoActuator(cfg)
    servo.reset(0.0)
    assert math.isclose(servo.actual_angle_deg, 2.5, abs_tol=1e-6)

    servo.command(40.0, sim_time=0.0)
    # Still within command latency (0.01s < 0.02s) -> has not moved yet
    servo.step(0.01, sim_time=0.01)
    assert math.isclose(servo.actual_angle_deg, 2.5, abs_tol=1e-5)
    assert not servo.is_settled(0.01)

    # Advance 0.25s total (0.02s latency + 0.20s slew = 0.22s reached, not yet settled at 0.25s)
    t = 0.01
    for _ in range(24):
        t += 0.01
        servo.step(0.01, sim_time=t)
    assert not servo.is_settled(t)  # needs 0.05s settling after 0.22s -> 0.27s

    for _ in range(5):
        t += 0.01
        servo.step(0.01, sim_time=t)
    assert servo.is_settled(t)
    # Shaft trails motor by half backlash (1.0 deg) + zero_offset (+2.5 deg) => 40 - 1 + 2.5 = 41.5 deg
    assert math.isclose(servo.actual_angle_deg, 41.5, abs_tol=0.25)


def test_servo_ideal_mode_is_instant() -> None:
    cfg = ServoConfig(enable_realistic_servo=False, zero_offset_deg=5.0, backlash_deg=4.0)
    servo = ServoActuator(cfg)
    servo.reset(0.0)
    servo.command(-45.0, sim_time=0.0)
    assert servo.is_settled(0.0)
    assert math.isclose(servo.actual_angle_deg, -45.0, abs_tol=1e-6)


def test_ultrasonic_accuracy_cone_and_specular_reflection() -> None:
    cfg = TivaBatConfig()
    cfg.ultrasonic.enable_realistic_acoustics = False
    cfg.ultrasonic.cone_half_angle_deg = 12.5
    cfg.ultrasonic.cone_rings = 2
    cfg.ultrasonic.rays_per_ring = 8

    # Place a flat wall perpendicular to +X at x = 1.20m (box half-thickness 0.05 -> front face at 1.15m)
    wall = ArenaObstacle(
        name="target_wall",
        kind="box",
        pos_xyz=(1.20, 0.0, 0.25),
        size=(0.05, 1.0, 0.25),
        yaw_rad=0.0,
        specular=False,
    )
    arena = ArenaLayout(size_m=8.0, wall_height_m=0.5, obstacles=[wall], spawn_xy=(0.0, 0.0), spawn_yaw_rad=0.0)
    xml, meta = build_mjcf(cfg, arena)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ultrasonic_origin")
    sensor_x = float(data.site_xpos[site_id][0])
    expected_dist = 1.15 - sensor_x

    sensor = UltrasonicSensor(cfg.ultrasonic)
    rng = np.random.default_rng(0)
    reading = sensor.measure(model, data, site_id, set(), rng, 0.0, 0.0)
    assert abs(reading.distance_m - expected_dist) < 0.02

    # Now test specular reflection on a smooth wall tilted at 72 deg incidence (normal 72 deg from ray)
    cfg.ultrasonic.enable_realistic_acoustics = True
    cfg.ultrasonic.specular_angle_deg = 50.0
    cfg.ultrasonic.specular_dropout_prob = 1.0
    cfg.ultrasonic.cone_rings = 0  # center ray only for deterministic normal test
    cfg.ultrasonic.random_dropout_prob = 0.0
    cfg.ultrasonic.noise_std_m = 0.0
    cfg.ultrasonic.noise_proportional = 0.0

    # A box rotated by yaw = +18 deg has its broad face normal at 90+18 = 108 deg -> incidence 72 deg from +X!
    angled_wall = ArenaObstacle(
        name="smooth_angled",
        kind="box",
        pos_xyz=(1.0, 0.0, 0.25),
        size=(0.8, 0.04, 0.25),
        yaw_rad=math.radians(18.0),
        specular=True,
    )
    arena2 = ArenaLayout(size_m=8.0, wall_height_m=0.5, obstacles=[angled_wall], spawn_xy=(0.0, 0.0), spawn_yaw_rad=0.0)
    xml2, meta2 = build_mjcf(cfg, arena2)
    model2 = mujoco.MjModel.from_xml_string(xml2)
    data2 = mujoco.MjData(model2)
    mujoco.mj_forward(model2, data2)
    site_id2 = mujoco.mj_name2id(model2, mujoco.mjtObj.mjOBJ_SITE, "ultrasonic_origin")
    spec_ids = {int(mujoco.mj_name2id(model2, mujoco.mjtObj.mjOBJ_GEOM, n)) for n in meta2.specular_geom_names}

    sensor2 = UltrasonicSensor(cfg.ultrasonic)
    r_spec = sensor2.measure(model2, data2, site_id2, spec_ids, rng, 0.0, 0.0)
    assert r_spec.specular_dropouts == 1
    assert r_spec.dropped_out is True
    assert math.isclose(r_spec.distance_m, cfg.ultrasonic.max_range_m, abs_tol=1e-6)
