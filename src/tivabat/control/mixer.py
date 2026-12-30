"""Differential skid-steer mixer converting (throttle, steering) to 4 independent L298N PWM channels."""

from __future__ import annotations

import numpy as np


def mix_throttle_steering(
    throttle: float,
    steering: float,
    max_pwm: float = 1.0,
) -> np.ndarray:
    """Convert normalized (throttle, steering) to 4-channel PWM [FL, RL, FR, RR].

    Sign convention (MuJoCo Z-up: +X forward, +Y left, +Z up):
    - throttle > 0: drive forward (+X)
    - steering > 0: turn LEFT (CCW, +yaw) -> right wheels faster, left wheels slower
    - steering < 0: turn RIGHT (CW, -yaw) -> left wheels faster, right wheels slower
    """
    left = float(throttle) - float(steering)
    right = float(throttle) + float(steering)

    peak = max(abs(left), abs(right))
    if peak > max_pwm and peak > 1e-9:
        scale = max_pwm / peak
        left *= scale
        right *= scale

    return np.array([left, left, right, right], dtype=np.float64)
