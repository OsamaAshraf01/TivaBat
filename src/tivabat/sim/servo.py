"""Realistic servo actuator model with command latency, finite slew rate, settling time, backlash, and zero offset."""

from __future__ import annotations

from collections import deque
import math

from tivabat.config import ServoConfig


class ServoActuator:
    """Models a hobby servo carrying the ultrasonic sensor (e.g., SG90 / MG996R)."""

    def __init__(self, cfg: ServoConfig) -> None:
        self.cfg = cfg
        self._slew_rate: float = cfg.slew_rate_deg_per_sec
        self._zero_offset: float = cfg.zero_offset_deg
        self._backlash: float = cfg.backlash_deg

        self._cmd_queue: deque[tuple[float, float]] = deque()
        self._commanded_target_deg: float = 0.0
        self._active_target_deg: float = 0.0
        self._motor_angle_deg: float = 0.0
        self._shaft_angle_deg: float = 0.0
        self._reached_time: float = 0.0
        self._at_target: bool = True

    def reset(
        self,
        initial_angle_deg: float = 0.0,
        *,
        slew_rate_deg_per_sec: float | None = None,
        zero_offset_deg: float | None = None,
        backlash_deg: float | None = None,
    ) -> None:
        """Reset servo state and optional per-episode randomized parameters."""
        self._slew_rate = float(self.cfg.slew_rate_deg_per_sec if slew_rate_deg_per_sec is None else slew_rate_deg_per_sec)
        self._zero_offset = float(self.cfg.zero_offset_deg if zero_offset_deg is None else zero_offset_deg)
        self._backlash = float(self.cfg.backlash_deg if backlash_deg is None else backlash_deg)

        clamped = self._clamp(initial_angle_deg)
        self._cmd_queue.clear()
        self._commanded_target_deg = clamped
        self._active_target_deg = clamped
        self._motor_angle_deg = clamped
        self._shaft_angle_deg = clamped
        self._reached_time = -1e9
        self._at_target = True

    def _clamp(self, angle_deg: float) -> float:
        return max(self.cfg.min_angle_deg, min(self.cfg.max_angle_deg, float(angle_deg)))

    def command(self, target_deg: float, sim_time: float) -> None:
        """Issue a new target angle command from the controller at `sim_time`."""
        clamped = self._clamp(target_deg)
        if abs(clamped - self._commanded_target_deg) < 1e-6 and self._cmd_queue:
            return
        self._commanded_target_deg = clamped

        if not self.cfg.enable_realistic_servo:
            self._cmd_queue.clear()
            self._active_target_deg = clamped
            self._motor_angle_deg = clamped
            self._shaft_angle_deg = clamped
            self._at_target = True
            self._reached_time = sim_time
            return

        exec_time = sim_time + self.cfg.command_latency_sec
        self._cmd_queue.append((exec_time, clamped))
        self._at_target = False

    def step(self, dt: float, sim_time: float) -> float:
        """Advance servo dynamics by `dt` seconds and return the actual physical angle in radians."""
        if not self.cfg.enable_realistic_servo:
            return self.actual_angle_rad

        # Dequeue any commands whose latency has elapsed
        while self._cmd_queue and self._cmd_queue[0][0] <= sim_time + 1e-12:
            _, new_target = self._cmd_queue.popleft()
            if abs(new_target - self._active_target_deg) > 1e-6:
                self._active_target_deg = new_target
                self._at_target = False

        # Finite slew rate motion of internal motor gear
        err = self._active_target_deg - self._motor_angle_deg
        max_step = self._slew_rate * dt
        if abs(err) <= max_step:
            self._motor_angle_deg = self._active_target_deg
            if not self._at_target and not self._cmd_queue:
                self._at_target = True
                self._reached_time = sim_time
        else:
            self._motor_angle_deg += math.copysign(max_step, err)
            self._at_target = False

        # Gearbox backlash operator: shaft trails motor by +/- backlash/2
        half_b = 0.5 * self._backlash
        if self._motor_angle_deg - self._shaft_angle_deg > half_b:
            self._shaft_angle_deg = self._motor_angle_deg - half_b
        elif self._shaft_angle_deg - self._motor_angle_deg > half_b:
            self._shaft_angle_deg = self._motor_angle_deg + half_b

        return self.actual_angle_rad

    def is_settled(self, sim_time: float) -> bool:
        """Return True once the latest command has arrived, finished slewing, and settled."""
        if not self.cfg.enable_realistic_servo:
            return True
        if self._cmd_queue or not self._at_target:
            return False
        return (sim_time - self._reached_time) >= self.cfg.settling_time_sec - 1e-12

    @property
    def commanded_angle_deg(self) -> float:
        return self._commanded_target_deg

    @property
    def actual_angle_deg(self) -> float:
        if not self.cfg.enable_realistic_servo:
            return self._shaft_angle_deg
        return self._shaft_angle_deg + self._zero_offset

    @property
    def actual_angle_rad(self) -> float:
        return math.radians(self.actual_angle_deg)
