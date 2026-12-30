"""Tests for Pydantic YAML configs, L298N drivetrain electrical model, and skid-steer mixer."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from pydantic import ValidationError

from tivabat.config import StageConfig, TivaBatConfig
from tivabat.control.mixer import mix_throttle_steering
from tivabat.sim.drivetrain import L298NDrivetrain


ROOT = Path(__file__).resolve().parents[1]


def test_yaml_presets_load_cleanly() -> None:
    cfg_default = TivaBatConfig.from_yaml(ROOT / "configs/default.yaml")
    cfg_ideal = TivaBatConfig.from_yaml(ROOT / "configs/baseline_ideal.yaml")
    assert cfg_default.drivetrain.enable_realistic_electrical is True
    assert cfg_default.servo.enable_realistic_servo is True
    assert cfg_default.ultrasonic.enable_realistic_acoustics is True
    assert cfg_default.domain_randomization.enabled is True
    assert cfg_default.stages.stage1_scan_angles_deg == [0.0]

    assert cfg_ideal.drivetrain.enable_realistic_electrical is False
    assert cfg_ideal.servo.enable_realistic_servo is False
    assert cfg_ideal.ultrasonic.enable_realistic_acoustics is False
    assert cfg_ideal.domain_randomization.enabled is False


def test_invalid_stage_thresholds_rejected() -> None:
    with pytest.raises(ValidationError):
        StageConfig(d_critical_m=1.0, d_stage2_enter_m=0.8, d_stage2_exit_m=1.2)
    with pytest.raises(ValidationError):
        StageConfig(d_critical_m=0.3, d_stage2_enter_m=1.0, d_stage2_exit_m=0.8)


def test_drivetrain_deadband_voltage_sag_and_trim() -> None:
    cfg = TivaBatConfig.from_yaml(ROOT / "configs/default.yaml").drivetrain
    cfg.motor_time_constant_sec = 0.0
    dt_model = L298NDrivetrain(cfg)

    # Below PWM deadband -> zero torque
    zero_omegas = np.zeros(4)
    torques_dead = dt_model.compute_torques(np.array([0.1, 0.1, 0.1, 0.1]), zero_omegas, 0.002)
    assert np.allclose(torques_dead, 0.0)

    # Full forward at high SoC vs low SoC -> lower SoC produces noticeably less torque & voltage
    dt_model.reset(battery_soc=1.0)
    t_high = dt_model.compute_torques(np.ones(4), zero_omegas, 0.002)
    v_high = dt_model.last_state.battery_voltage_v
    assert v_high < dt_model.open_circuit_voltage  # Battery sags under stall load

    dt_model.reset(battery_soc=0.15)
    t_low = dt_model.compute_torques(np.ones(4), zero_omegas, 0.002)
    v_low = dt_model.last_state.battery_voltage_v
    assert v_low < v_high
    assert np.all(t_low < t_high)

    # Per-wheel trim creates independent 4-channel asymmetry
    dt_model.reset(battery_soc=0.9, per_wheel_trim=(0.8, 1.0, 1.0, 0.9))
    t_asym = dt_model.compute_torques(np.full(4, 0.7), zero_omegas, 0.002)
    assert t_asym[0] < t_asym[1]
    assert t_asym[3] < t_asym[2]


def test_skid_steer_mixer_sign_and_desaturation() -> None:
    # Straight forward
    fwd = mix_throttle_steering(0.8, 0.0)
    assert np.allclose(fwd, [0.8, 0.8, 0.8, 0.8])

    # Positive steering = LEFT (CCW): right wheels faster than left wheels
    left_turn = mix_throttle_steering(0.4, 0.5)
    assert left_turn[2] > left_turn[0]
    assert left_turn[3] > left_turn[1]

    # Negative steering = RIGHT (CW): left wheels faster than right wheels
    right_turn = mix_throttle_steering(0.4, -0.5)
    assert right_turn[0] > right_turn[2]

    # Desaturation preserves bounds
    sat = mix_throttle_steering(0.9, 0.9, max_pwm=1.0)
    assert np.max(np.abs(sat)) <= 1.0 + 1e-9
