"""Exact 3-stage control state machine (Stage 1 Cruise, Stage 2 RL Avoidance, Stage 3 Static-Wise Bat)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tivabat.config import StageConfig
from tivabat.control.interface import ControlStage, Stage3SubState


@dataclass
class SweepSlot:
    """Latest ultrasonic measurement recorded for one configured Stage 2 sweep angle."""

    angle_deg: float
    distance_m: float
    timestamp_sec: float


class PingPongScheduler:
    """Ping-pong angle index scheduler (e.g., 0, 1, 2, 3, 4, 3, 2, 1, 0, ...)."""

    def __init__(self, angles_deg: list[float]) -> None:
        self.angles_deg = list(angles_deg)
        self._idx = 0
        self._dir = 1

    def reset(self, start_nearest_deg: float = 0.0) -> float:
        if not self.angles_deg:
            return 0.0
        self._idx = int(np.argmin([abs(a - start_nearest_deg) for a in self.angles_deg]))
        self._dir = 1 if self._idx < len(self.angles_deg) - 1 else -1
        return self.angles_deg[self._idx]

    @property
    def current_index(self) -> int:
        return self._idx

    @property
    def current_angle_deg(self) -> float:
        return self.angles_deg[self._idx]

    def advance(self) -> float:
        n = len(self.angles_deg)
        if n <= 1:
            self._idx = 0
            return self.angles_deg[0]
        next_idx = self._idx + self._dir
        if next_idx >= n:
            self._dir = -1
            next_idx = n - 2
        elif next_idx < 0:
            self._dir = 1
            next_idx = 1
        self._idx = next_idx
        return self.angles_deg[self._idx]


class ThreeStageController:
    """Manages Stage 1/2/3 transitions, sweep buffer, and Stage 3 (Static-Wise Bat) recovery.

    This class uses ONLY hardware-observable values (ultrasonic distance, commanded servo angle, time)
    so the exact same logic can later be ported 1:1 to Tiva C C firmware.
    """

    def __init__(self, cfg: StageConfig, max_range_m: float) -> None:
        self.cfg = cfg
        self.max_range_m = float(max_range_m)

        self.stage: ControlStage = ControlStage.STAGE_1_CRUISE
        self.s1_scheduler = PingPongScheduler(cfg.stage1_scan_angles_deg)
        self.s2_scheduler = PingPongScheduler(cfg.stage2_scan_angles_deg)

        # Stage 2 sweep buffer (aligned with cfg.stage2_scan_angles_deg)
        self.sweep_buffer: list[SweepSlot] = []

        # Stage 3 internal state
        self.s3_substate: Stage3SubState = Stage3SubState.IDLE
        self.s3_scan_idx: int = 0
        self.s3_scan_results: list[tuple[float, float]] = []
        self.s3_retries: int = 0
        self.s3_timer_remaining: float = 0.0
        self.s3_turn_dir: float = 0.0  # +1 left (CCW), -1 right (CW)
        self.s3_next_after_settle: Stage3SubState = Stage3SubState.IDLE

        self.stage3_entry_count: int = 0
        self.last_distance_m: float = max_range_m
        self.reset(0.0)

    def reset(self, sim_time: float = 0.0) -> float:
        """Reset state machine to Stage 1 Cruise and return initial servo target angle (deg)."""
        self.stage = ControlStage.STAGE_1_CRUISE
        self.s3_substate = Stage3SubState.IDLE
        self.s3_scan_idx = 0
        self.s3_scan_results = []
        self.s3_retries = 0
        self.s3_timer_remaining = 0.0
        self.s3_turn_dir = 0.0
        self.stage3_entry_count = 0
        self.last_distance_m = self.max_range_m

        self.sweep_buffer = [
            SweepSlot(angle_deg=a, distance_m=self.max_range_m, timestamp_sec=-1e9)
            for a in self.cfg.stage2_scan_angles_deg
        ]
        self.s2_scheduler.reset(0.0)
        return self.s1_scheduler.reset(0.0)

    def _update_nearest_sweep_slot(self, angle_deg: float, distance_m: float, sim_time: float) -> None:
        """Store reading in the closest Stage 2 sweep angle slot."""
        idx = int(np.argmin([abs(slot.angle_deg - angle_deg) for slot in self.sweep_buffer]))
        self.sweep_buffer[idx].distance_m = distance_m
        self.sweep_buffer[idx].timestamp_sec = sim_time

    def enter_stage3(self) -> float:
        """Transition into Stage 3 (Static-Wise Bat) and return first servo target angle."""
        self.stage = ControlStage.STAGE_3_STATIC_BAT
        self.stage3_entry_count += 1
        self.s3_substate = Stage3SubState.STOPPING
        self.s3_scan_idx = 0
        self.s3_scan_results = []
        self.s3_retries = 0
        self.s3_timer_remaining = self.cfg.stage3_stop_settle_sec
        self.s3_turn_dir = 0.0
        return self.cfg.stage3_scan_angles_deg[0]

    def process_normal_ping(
        self,
        distance_m: float,
        commanded_angle_deg: float,
        sim_time: float,
        max_fresh_age_sec: float = 2.0,
    ) -> tuple[ControlStage, float, bool]:
        """Process a new ultrasonic ping while in Stage 1 or Stage 2.

        Returns:
            (new_stage, next_servo_target_deg, entered_stage3_now)
        """
        self.last_distance_m = distance_m
        self._update_nearest_sweep_slot(commanded_angle_deg, distance_m, sim_time)

        # Critical threshold always triggers Stage 3 immediately
        if distance_m < self.cfg.d_critical_m:
            next_angle = self.enter_stage3()
            return self.stage, next_angle, True

        if self.stage == ControlStage.STAGE_1_CRUISE:
            if distance_m < self.cfg.d_stage2_enter_m:
                self.stage = ControlStage.STAGE_2_RL_AVOID
                self.s2_scheduler.reset(commanded_angle_deg)
                next_angle = self.s2_scheduler.advance()
                return self.stage, next_angle, False
            next_angle = self.s1_scheduler.advance()
            return self.stage, next_angle, False

        # Currently in Stage 2: check hysteresis return to Stage 1
        all_fresh = all((sim_time - slot.timestamp_sec) <= max_fresh_age_sec for slot in self.sweep_buffer)
        all_clear = all(slot.distance_m > self.cfg.d_stage2_exit_m for slot in self.sweep_buffer)
        if all_fresh and all_clear:
            self.stage = ControlStage.STAGE_1_CRUISE
            next_angle = self.s1_scheduler.reset(0.0)
            return self.stage, next_angle, False

        next_angle = self.s2_scheduler.advance()
        return self.stage, next_angle, False

    def map_rl_action(self, raw_action: np.ndarray) -> tuple[float, float]:
        """Map normalized RL action in [-1, 1]^2 to Stage 2 (throttle, steering)."""
        raw_t = float(np.clip(raw_action[0], -1.0, 1.0))
        raw_s = float(np.clip(raw_action[1], -1.0, 1.0))

        # Map [-1, 1] -> [stage2_min_speed, stage2_max_speed]
        throttle = self.cfg.stage2_min_speed + 0.5 * (raw_t + 1.0) * (
            self.cfg.stage2_max_speed - self.cfg.stage2_min_speed
        )
        steering = raw_s * self.cfg.stage2_max_steering
        return throttle, steering

    def get_stage3_motor_command(self) -> tuple[float, float]:
        """Return current (throttle, steering) for active Stage 3 sub-state."""
        if self.s3_substate in (Stage3SubState.ROTATING_TO_SAFE, Stage3SubState.ROTATING_RETRY):
            return 0.0, self.s3_turn_dir * self.cfg.stage3_turn_pwm
        return 0.0, 0.0

    def advance_stage3_timer(self, dt: float) -> tuple[bool, float]:
        """Advance timed Stage 3 sub-states (stopping / rotating / post-rotate settle).

        Returns:
            (exited_stage3, servo_target_deg)
        """
        if self.s3_substate == Stage3SubState.STOPPING:
            self.s3_timer_remaining -= dt
            if self.s3_timer_remaining <= 0.0:
                self.s3_substate = Stage3SubState.SCANNING
                self.s3_scan_idx = 0
                self.s3_scan_results = []
            return False, self.cfg.stage3_scan_angles_deg[self.s3_scan_idx]

        if self.s3_substate in (Stage3SubState.ROTATING_TO_SAFE, Stage3SubState.ROTATING_RETRY):
            self.s3_timer_remaining -= dt
            if self.s3_timer_remaining <= 0.0:
                was_safe_turn = self.s3_substate == Stage3SubState.ROTATING_TO_SAFE
                self.s3_substate = Stage3SubState.POST_ROTATE_SETTLE
                self.s3_timer_remaining = 0.5 * self.cfg.stage3_stop_settle_sec
                self.s3_next_after_settle = (
                    Stage3SubState.IDLE if was_safe_turn else Stage3SubState.SCANNING
                )
            servo_tgt = 0.0 if self.s3_substate == Stage3SubState.ROTATING_TO_SAFE else self.cfg.stage3_scan_angles_deg[0]
            return False, servo_tgt

        if self.s3_substate == Stage3SubState.POST_ROTATE_SETTLE:
            self.s3_timer_remaining -= dt
            if self.s3_timer_remaining <= 0.0:
                if self.s3_next_after_settle == Stage3SubState.IDLE:
                    # Stage 3 complete! Hand control back to Stage 2 (which promotes to Stage 1 if clear)
                    self.s3_substate = Stage3SubState.IDLE
                    self.stage = ControlStage.STAGE_2_RL_AVOID
                    # Mark old sweep readings stale since chassis rotated
                    for slot in self.sweep_buffer:
                        slot.timestamp_sec = -1e9
                    next_a = self.s2_scheduler.reset(0.0)
                    return True, next_a
                # Retry scan after small in-place rotation
                self.s3_substate = Stage3SubState.SCANNING
                self.s3_scan_idx = 0
                self.s3_scan_results = []
                return False, self.cfg.stage3_scan_angles_deg[0]
            return False, 0.0 if self.s3_next_after_settle == Stage3SubState.IDLE else self.cfg.stage3_scan_angles_deg[0]

        return False, self.cfg.stage3_scan_angles_deg[min(self.s3_scan_idx, len(self.cfg.stage3_scan_angles_deg) - 1)]

    def record_stage3_scan_ping(self, distance_m: float) -> tuple[bool, float]:
        """Record one angle ping during Stage 3 SCANNING.

        Returns:
            (exited_stage3, next_servo_target_deg)
        """
        angle = self.cfg.stage3_scan_angles_deg[self.s3_scan_idx]
        self.s3_scan_results.append((angle, distance_m))
        self.s3_scan_idx += 1

        # More angles remaining in this Stage 3 scan?
        if self.s3_scan_idx < len(self.cfg.stage3_scan_angles_deg):
            return False, self.cfg.stage3_scan_angles_deg[self.s3_scan_idx]

        # All Stage 3 scan angles measured -> pick first safe direction (priority order, e.g. right over left)
        chosen_angle: float | None = None
        for ang, dist in self.s3_scan_results:
            if dist >= self.cfg.stage3_safe_distance_m:
                chosen_angle = ang
                break

        if chosen_angle is not None:
            # Rotate open-loop to the safe direction
            if abs(chosen_angle) < 1e-3:
                # Already facing safe direction
                self.s3_substate = Stage3SubState.IDLE
                self.stage = ControlStage.STAGE_2_RL_AVOID
                for slot in self.sweep_buffer:
                    slot.timestamp_sec = -1e9
                return True, self.s2_scheduler.reset(0.0)
            self.s3_substate = Stage3SubState.ROTATING_TO_SAFE
            self.s3_turn_dir = 1.0 if chosen_angle > 0.0 else -1.0
            self.s3_timer_remaining = abs(chosen_angle) / self.cfg.stage3_nominal_turn_rate_deg_per_sec
            return False, 0.0

        # No safe direction found -> rotate in-place by small angle (preferring right) & repeat
        self.s3_retries += 1
        if self.s3_retries >= self.cfg.stage3_max_retries:
            self.s3_substate = Stage3SubState.IDLE
            self.stage = ControlStage.STAGE_2_RL_AVOID
            for slot in self.sweep_buffer:
                slot.timestamp_sec = -1e9
            return True, self.s2_scheduler.reset(0.0)

        retry_deg = self.cfg.stage3_retry_rotate_deg
        self.s3_substate = Stage3SubState.ROTATING_RETRY
        self.s3_turn_dir = 1.0 if retry_deg > 0.0 else -1.0
        self.s3_timer_remaining = abs(retry_deg) / self.cfg.stage3_nominal_turn_rate_deg_per_sec
        return False, self.cfg.stage3_scan_angles_deg[0]
