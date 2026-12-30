"""Domain randomization sampler for per-episode sim-to-real variability."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tivabat.config import TivaBatConfig


@dataclass
class EpisodeRandomization:
    """Sampled physical, electrical, servo, and ultrasonic parameters for one episode."""

    chassis_mass_kg: float
    wheel_sliding_friction: float
    battery_soc: float
    per_wheel_trim: tuple[float, float, float, float]
    pwm_deadband: float
    servo_slew_rate_deg_per_sec: float
    servo_zero_offset_deg: float
    servo_backlash_deg: float
    ultrasonic_bias_m: float
    ultrasonic_scale: float
    ultrasonic_noise_std_m: float
    specular_angle_deg: float


def sample_episode_randomization(
    cfg: TivaBatConfig,
    rng: np.random.Generator,
) -> EpisodeRandomization:
    """Sample a concrete parameter set from `cfg.domain_randomization` (or nominal values if disabled)."""
    dr = cfg.domain_randomization
    if not dr.enabled:
        return EpisodeRandomization(
            chassis_mass_kg=cfg.chassis.mass_kg,
            wheel_sliding_friction=cfg.chassis.wheel_sliding_friction,
            battery_soc=cfg.drivetrain.battery_initial_soc,
            per_wheel_trim=cfg.drivetrain.per_wheel_trim,
            pwm_deadband=cfg.drivetrain.pwm_deadband,
            servo_slew_rate_deg_per_sec=cfg.servo.slew_rate_deg_per_sec,
            servo_zero_offset_deg=cfg.servo.zero_offset_deg,
            servo_backlash_deg=cfg.servo.backlash_deg,
            ultrasonic_bias_m=cfg.ultrasonic.distance_bias_m,
            ultrasonic_scale=cfg.ultrasonic.distance_scale,
            ultrasonic_noise_std_m=cfg.ultrasonic.noise_std_m,
            specular_angle_deg=cfg.ultrasonic.specular_angle_deg,
        )

    def u(bounds: tuple[float, float]) -> float:
        return float(rng.uniform(bounds[0], bounds[1]))

    trims = tuple(
        float(cfg.drivetrain.per_wheel_trim[i] * u(dr.per_wheel_trim_range))
        for i in range(4)
    )

    return EpisodeRandomization(
        chassis_mass_kg=cfg.chassis.mass_kg * u(dr.mass_scale_range),
        wheel_sliding_friction=u(dr.wheel_friction_range),
        battery_soc=u(dr.battery_soc_range),
        per_wheel_trim=(trims[0], trims[1], trims[2], trims[3]),
        pwm_deadband=u(dr.pwm_deadband_range),
        servo_slew_rate_deg_per_sec=cfg.servo.slew_rate_deg_per_sec * u(dr.servo_slew_scale_range),
        servo_zero_offset_deg=cfg.servo.zero_offset_deg + u(dr.servo_zero_offset_deg_range),
        servo_backlash_deg=u(dr.servo_backlash_deg_range),
        ultrasonic_bias_m=cfg.ultrasonic.distance_bias_m + u(dr.ultrasonic_bias_m_range),
        ultrasonic_scale=cfg.ultrasonic.distance_scale * u(dr.ultrasonic_scale_range),
        ultrasonic_noise_std_m=u(dr.ultrasonic_noise_std_range),
        specular_angle_deg=u(dr.specular_angle_deg_range),
    )
