"""Gymnasium environment wrapping MuJoCo 4WD robot physics, realistic sensors, and 3-stage control."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Callable

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from tivabat.config import TivaBatConfig
from tivabat.control.interface import ControlStage, Stage3SubState
from tivabat.control.mixer import mix_throttle_steering
from tivabat.control.stage_machine import ThreeStageController
from tivabat.envs.arenas import generate_arena
from tivabat.sim.domain_randomizer import EpisodeRandomization, sample_episode_randomization
from tivabat.sim.drivetrain import L298NDrivetrain
from tivabat.sim.mjcf_builder import ArenaLayout, BuiltModelMetadata, build_mjcf
from tivabat.sim.servo import ServoActuator
from tivabat.sim.ultrasonic import UltrasonicReading, UltrasonicSensor


@dataclass
class TelemetrySample:
    """One recorded telemetry point for offline plotting and diagnostics."""

    sim_time: float
    x: float
    y: float
    yaw_rad: float
    stage: int
    distance_m: float
    true_distance_m: float
    servo_angle_deg: float
    throttle: float
    steering: float
    battery_voltage_v: float
    ray_origin: np.ndarray | None = None
    ray_dirs: np.ndarray | None = None
    ray_distances: np.ndarray | None = None


@dataclass
class EpisodeTelemetry:
    """Full trajectory & arena metadata recorded during an evaluation episode."""

    arena: ArenaLayout | None = None
    samples: list[TelemetrySample] = field(default_factory=list)


class TivaBatEnv(gym.Env):
    """MuJoCo RL environment for the 4WD Tiva C ultrasonic robot with 3-stage control.

    - Stage 1 (Cruise): Drives straight at max speed while scanning `stage1_scan_angles_deg`.
    - Stage 2 (RL Avoidance): Per-ping reactive RL policy outputs `(throttle, steering)` in `[-1, 1]^2`
      while sweeping `stage2_scan_angles_deg`.
    - Stage 3 (Static-Wise Bat): Executes live open-loop stop -> scan -> rotate recovery inside the
      episode with a Stage-3-entry penalty whenever distance drops below `d_critical_m`.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(
        self,
        cfg: TivaBatConfig | None = None,
        *,
        render_mode: str | None = None,
        camera_name: str = "iso_overview",
        record_telemetry: bool = False,
        record_video_frames: bool = False,
        video_fps: int = 25,
        frame_callback: Callable[["TivaBatEnv"], None] | None = None,
        arena_override: ArenaLayout | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg.model_copy(deep=True) if cfg is not None else TivaBatConfig()
        self.render_mode = render_mode
        self.camera_name = camera_name
        self.record_telemetry = record_telemetry
        self.record_video_frames = record_video_frames
        self.video_fps = max(1, int(video_fps))
        self.frame_callback = frame_callback
        self.arena_override = arena_override

        # Action space: normalized (raw_throttle, raw_steering) in [-1, 1]^2
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Observation space: sweep buffer (2*M) + action history (2*K) + [servo_angle, last_dist, stage_flag]
        self._n_sweep_slots = len(self.cfg.stages.stage2_scan_angles_deg)
        self._action_hist_len = self.cfg.observation.action_history_len
        obs_dim = 2 * self._n_sweep_slots + 2 * self._action_hist_len + 3
        self.observation_space = spaces.Box(
            low=-1.5,
            high=1.5,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        # Subsystems
        self.drivetrain = L298NDrivetrain(self.cfg.drivetrain)
        self.servo = ServoActuator(self.cfg.servo)
        self.ultrasonic = UltrasonicSensor(self.cfg.ultrasonic)
        self.controller = ThreeStageController(self.cfg.stages, self.cfg.ultrasonic.max_range_m)

        # MuJoCo state (initialized on reset)
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.renderer: mujoco.Renderer | None = None
        self.meta: BuiltModelMetadata | None = None
        self.arena_layout: ArenaLayout | None = None
        self.episode_dr: EpisodeRandomization | None = None

        # Cached MuJoCo IDs & reusable buffers (avoids per-substep string lookups/allocs)
        self._wheel_qvel_ids: list[int] = []
        self._servo_qpos_id: int = 0
        self._servo_qvel_id: int = 0
        self._sensor_site_id: int = 0
        self._robot_geom_ids: set[int] = set()
        self._obstacle_geom_ids: set[int] = set()
        self._specular_geom_ids: set[int] = set()
        self._force_buf = np.zeros(6, dtype=np.float64)

        # Episode tracking
        self._rng = np.random.default_rng(self.cfg.training.seed)
        self._sim_time: float = 0.0
        self._last_ping_time: float = -1e9
        self._step_count: int = 0
        self._action_history: deque[tuple[float, float]] = deque(maxlen=self._action_hist_len)
        self._prev_action = np.zeros(2, dtype=np.float64)
        self._visited_cells: set[tuple[int, int]] = set()
        self._total_distance_m: float = 0.0
        self._stage1_time_sec: float = 0.0
        self._stage2_time_sec: float = 0.0
        self._stage3_time_sec: float = 0.0
        self._stage3_entries: int = 0
        self._collided: bool = False
        self._last_reading: UltrasonicReading | None = None

        # Video & telemetry buffers
        self.telemetry = EpisodeTelemetry()
        self.video_frames: list[np.ndarray] = []
        self._next_video_time: float = 0.0

    def set_arena_level(self, level: str) -> None:
        """Dynamically switch procedural arena curriculum level (L1, L2, L3) for subsequent resets."""
        if level not in ("L1", "L2", "L3"):
            raise ValueError(f"Unknown arena level: {level}")
        self.cfg.arena.level = level  # type: ignore[assignment]

    def _build_scene(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

        self.episode_dr = sample_episode_randomization(self.cfg, self._rng)
        self.arena_layout = (
            self.arena_override if self.arena_override is not None else generate_arena(self.cfg.arena, self._rng)
        )
        xml_str, self.meta = build_mjcf(
            self.cfg,
            self.arena_layout,
            chassis_mass_override=self.episode_dr.chassis_mass_kg,
            wheel_friction_override=self.episode_dr.wheel_sliding_friction,
        )
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)

        # Cache MuJoCo indices
        self._wheel_qvel_ids = [
            int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{w}_joint")])
            for w in ("wheel_fl", "wheel_rl", "wheel_fr", "wheel_rr")
        ]
        servo_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "servo_yaw")
        self._servo_qpos_id = int(self.model.jnt_qposadr[servo_jnt])
        self._servo_qvel_id = int(self.model.jnt_dofadr[servo_jnt])
        self._sensor_site_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ultrasonic_origin"))

        self._robot_geom_ids = {
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name))
            for name in self.meta.robot_geom_names
        }
        self._obstacle_geom_ids = {
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name))
            for name in self.meta.obstacle_geom_names
        }
        self._specular_geom_ids = {
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name))
            for name in self.meta.specular_geom_names
        }

        mujoco.mj_forward(self.model, self.data)

    def _get_robot_pose(self) -> tuple[float, float, float]:
        assert self.data is not None
        x = float(self.data.qpos[0])
        y = float(self.data.qpos[1])
        qw, qx, qy, qz = self.data.qpos[3:7]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        return x, y, yaw

    def _get_wheel_omegas(self) -> np.ndarray:
        assert self.data is not None
        return np.array([self.data.qvel[i] for i in self._wheel_qvel_ids], dtype=np.float64)

    def _check_collision(self) -> bool:
        assert self.model is not None and self.data is not None
        thresh = self.cfg.sim.collision_force_threshold_n
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            hit = (g1 in self._robot_geom_ids and g2 in self._obstacle_geom_ids) or (
                g2 in self._robot_geom_ids and g1 in self._obstacle_geom_ids
            )
            if not hit:
                continue
            if con.dist < -0.002:
                return True
            mujoco.mj_contactForce(self.model, self.data, i, self._force_buf)
            if float(np.linalg.norm(self._force_buf[:3])) >= thresh:
                return True
        return False

    def _maybe_capture_video_frame(self) -> None:
        if not self.record_video_frames and self.frame_callback is None:
            return
        if self._sim_time >= self._next_video_time - 1e-9:
            if self.frame_callback is not None:
                self.frame_callback(self)
            elif self.record_video_frames:
                frame = self.render()
                if frame is not None:
                    self.video_frames.append(frame)
            self._next_video_time = self._sim_time + (1.0 / self.video_fps)

    def _record_telemetry(
        self,
        throttle: float,
        steering: float,
        reading: UltrasonicReading | None = None,
    ) -> None:
        if not self.record_telemetry:
            return
        x, y, yaw = self._get_robot_pose()
        r = reading if reading is not None else self._last_reading
        self.telemetry.samples.append(
            TelemetrySample(
                sim_time=self._sim_time,
                x=x,
                y=y,
                yaw_rad=yaw,
                stage=int(self.controller.stage),
                distance_m=r.distance_m if r is not None else self.cfg.ultrasonic.max_range_m,
                true_distance_m=r.true_min_distance_m if r is not None else self.cfg.ultrasonic.max_range_m,
                servo_angle_deg=self.servo.actual_angle_deg,
                throttle=throttle,
                steering=steering,
                battery_voltage_v=self.drivetrain.last_state.battery_voltage_v,
                ray_origin=r.ray_origin.copy() if (r is not None and reading is not None) else None,
                ray_dirs=r.ray_dirs.copy() if (r is not None and reading is not None) else None,
                ray_distances=r.ray_distances.copy() if (r is not None and reading is not None) else None,
            )
        )

    def _physics_substep(self, pwm_4ch: np.ndarray) -> bool:
        """Advance MuJoCo by one physics_dt, updating drivetrain, servo, collision, and optional video."""
        assert self.model is not None and self.data is not None
        dt = self.cfg.sim.physics_dt
        self._sim_time += dt

        torques = self.drivetrain.compute_torques(pwm_4ch, self._get_wheel_omegas(), dt)
        self.data.ctrl[0:4] = torques

        servo_rad = self.servo.step(dt, self._sim_time)
        self.data.ctrl[4] = servo_rad
        # Keep physical servo head synchronized tightly with modeled servo dynamics
        self.data.qpos[self._servo_qpos_id] = servo_rad
        self.data.qvel[self._servo_qvel_id] = 0.0

        mujoco.mj_step(self.model, self.data)
        self._maybe_capture_video_frame()
        return self._check_collision()

    def _do_ultrasonic_ping(self) -> UltrasonicReading:
        assert self.model is not None and self.data is not None
        mujoco.mj_kinematics(self.model, self.data)
        reading = self.ultrasonic.measure(
            self.model,
            self.data,
            self._sensor_site_id,
            self._specular_geom_ids,
            self._rng,
            self._sim_time,
            self.servo.actual_angle_deg,
        )
        self._last_ping_time = self._sim_time
        self._last_reading = reading
        return reading

    def _ping_interval_sec(self) -> float:
        base = self.cfg.ultrasonic.ping_cycle_sec
        if self.cfg.ultrasonic.enable_realistic_acoustics:
            return base + self.cfg.ultrasonic.echo_latency_sec
        return base

    def _step_until_next_ping(self, throttle: float, steering: float) -> tuple[UltrasonicReading | None, bool]:
        """Hold (throttle, steering) while advancing physics until servo settles & next ping arrives."""
        pwm_4ch = mix_throttle_steering(throttle, steering, self.cfg.drivetrain.max_pwm)
        ping_interval = self._ping_interval_sec()
        max_wait = 1.5
        t_start = self._sim_time
        dt = self.cfg.sim.physics_dt
        min_substeps = max(1, int(round(ping_interval / dt)))

        substeps = 0
        while (self._sim_time - t_start) < max_wait:
            collided = self._physics_substep(pwm_4ch)
            substeps += 1
            if collided:
                self._record_telemetry(throttle, steering)
                return None, True

            ping_ready = (self._sim_time - self._last_ping_time) >= ping_interval - 1e-9
            servo_ready = self.servo.is_settled(self._sim_time)
            if ping_ready and servo_ready and substeps >= min_substeps:
                reading = self._do_ultrasonic_ping()
                self._record_telemetry(throttle, steering, reading=reading)
                return reading, False

        # Fallback ping if max_wait reached
        reading = self._do_ultrasonic_ping()
        self._record_telemetry(throttle, steering, reading=reading)
        return reading, False

    def _execute_stage3_recovery(self) -> bool:
        """Run Stage 3 (Static-Wise Bat) open-loop recovery live in physics until clear or collision."""
        dt = self.cfg.sim.physics_dt
        ping_interval = self._ping_interval_sec()
        max_stage3_duration = 18.0
        t_start = self._sim_time
        telem_interval = 0.05
        next_telem = self._sim_time

        while self.controller.stage == ControlStage.STAGE_3_STATIC_BAT:
            if (self._sim_time - t_start) >= max_stage3_duration:
                # Safety timeout: exit Stage 3 cleanly to Stage 2
                self.controller.s3_substate = Stage3SubState.IDLE
                self.controller.stage = ControlStage.STAGE_2_RL_AVOID
                self.servo.command(0.0, self._sim_time)
                return False

            throttle, steering = self.controller.get_stage3_motor_command()
            pwm_4ch = mix_throttle_steering(throttle, steering, self.cfg.drivetrain.max_pwm)

            collided = self._physics_substep(pwm_4ch)
            if collided:
                self._record_telemetry(throttle, steering)
                return True

            if self._sim_time >= next_telem:
                self._record_telemetry(throttle, steering)
                next_telem = self._sim_time + telem_interval

            if self.controller.s3_substate == Stage3SubState.SCANNING:
                ping_ready = (self._sim_time - self._last_ping_time) >= ping_interval - 1e-9
                if self.servo.is_settled(self._sim_time) and ping_ready:
                    reading = self._do_ultrasonic_ping()
                    self._record_telemetry(throttle, steering, reading=reading)
                    exited, next_angle = self.controller.record_stage3_scan_ping(reading.distance_m)
                    self.servo.command(next_angle, self._sim_time)
                    if exited:
                        return False
            else:
                exited, next_angle = self.controller.advance_stage3_timer(dt)
                self.servo.command(next_angle, self._sim_time)
                if exited:
                    return False

        return False

    def _execute_stage1_cruise(self) -> tuple[float, bool, bool]:
        """Run hardcoded Stage 1 (max-speed open-space cruise) internally until Stage 2/3 or episode limit.

        Returns:
            (accumulated_reward, collided, entered_stage3)
        """
        rw = self.cfg.reward
        throttle = self.cfg.stages.stage1_speed
        steering = 0.0
        acc_reward = 0.0
        entered_s3 = False

        while (
            self.controller.stage == ControlStage.STAGE_1_CRUISE
            and self._sim_time < rw.max_episode_sim_time_sec
        ):
            t0 = self._sim_time
            x0, y0, yaw0 = self._get_robot_pose()
            reading, collided = self._step_until_next_ping(throttle, steering)
            x1, y1, _ = self._get_robot_pose()
            self._stage1_time_sec += max(0.0, self._sim_time - t0)

            dx, dy = x1 - x0, y1 - y0
            forward_disp = dx * math.cos(yaw0) + dy * math.sin(yaw0)
            self._total_distance_m += math.hypot(dx, dy)

            acc_reward += (rw.forward_velocity_weight + rw.stage1_cruise_bonus_per_m) * forward_disp
            if self._mark_cell_visited(x1, y1):
                acc_reward += rw.exploration_cell_bonus

            if collided:
                return acc_reward, True, False

            if reading is not None:
                _, next_angle, entered_s3 = self.controller.process_normal_ping(
                    reading.distance_m,
                    self.servo.commanded_angle_deg,
                    self._sim_time,
                    self.cfg.observation.max_reading_age_sec,
                )
                self.servo.command(next_angle, self._sim_time)
                if entered_s3:
                    return acc_reward, False, True

        return acc_reward, False, entered_s3

    def _build_obs(self) -> np.ndarray:
        obs_max_r = self.cfg.observation.obs_max_range_m
        max_age = self.cfg.observation.max_reading_age_sec

        obs_parts: list[float] = []
        # 1. Sweep buffer: [norm_distance, norm_age] per configured Stage 2 angle slot.
        # Unmeasured or stale slots (age >= max_age) report norm_distance = 0.0 ("unknown")
        # instead of 1.0 ("wide open") so the policy does not hallucinate clear directions.
        for slot in self.controller.sweep_buffer:
            age = max(0.0, self._sim_time - slot.timestamp_sec)
            norm_a = float(np.clip(age / max_age, 0.0, 1.0))
            if norm_a >= 0.999:
                norm_d = 0.0
            else:
                norm_d = float(np.clip(slot.distance_m / obs_max_r, 0.0, 1.0))
            obs_parts.append(norm_d)
            obs_parts.append(norm_a)

        # 2. Action history: last K (throttle, steering) commands
        for t_val, s_val in self._action_history:
            obs_parts.append(float(t_val))
            obs_parts.append(float(s_val))

        # 3. Current servo angle, latest ping distance, and stage indicator
        obs_parts.append(float(np.clip(self.servo.commanded_angle_deg / 90.0, -1.5, 1.5)))
        obs_parts.append(float(np.clip(self.controller.last_distance_m / obs_max_r, 0.0, 1.0)))
        obs_parts.append(0.0 if self.controller.stage == ControlStage.STAGE_1_CRUISE else 1.0)

        return np.asarray(obs_parts, dtype=np.float32)

    def _mark_cell_visited(self, x: float, y: float) -> bool:
        cell_size = self.cfg.reward.exploration_cell_size_m
        key = (int(math.floor(x / cell_size)), int(math.floor(y / cell_size)))
        if key not in self._visited_cells:
            self._visited_cells.add(key)
            return True
        return False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._build_scene()
        assert self.episode_dr is not None

        # Reset subsystems with sampled episode randomization
        self.drivetrain.reset(
            battery_soc=self.episode_dr.battery_soc,
            per_wheel_trim=self.episode_dr.per_wheel_trim,
            pwm_deadband=self.episode_dr.pwm_deadband,
        )
        init_angle = self.controller.reset(0.0)
        self.servo.reset(
            initial_angle_deg=init_angle,
            slew_rate_deg_per_sec=self.episode_dr.servo_slew_rate_deg_per_sec,
            zero_offset_deg=self.episode_dr.servo_zero_offset_deg,
            backlash_deg=self.episode_dr.servo_backlash_deg,
        )
        self.ultrasonic.reset(
            bias_m=self.episode_dr.ultrasonic_bias_m,
            scale=self.episode_dr.ultrasonic_scale,
            noise_std_m=self.episode_dr.ultrasonic_noise_std_m,
            specular_angle_deg=self.episode_dr.specular_angle_deg,
        )

        # Reset episode counters
        self._sim_time = 0.0
        self._last_ping_time = -1e9
        self._step_count = 0
        self._action_history.clear()
        for _ in range(self._action_hist_len):
            self._action_history.append((0.0, 0.0))
        self._prev_action = np.zeros(2, dtype=np.float64)
        self._visited_cells.clear()
        self._total_distance_m = 0.0
        self._stage1_time_sec = 0.0
        self._stage2_time_sec = 0.0
        self._stage3_time_sec = 0.0
        self._stage3_entries = 0
        self._collided = False

        self.telemetry = EpisodeTelemetry(arena=self.arena_layout)
        self.video_frames = []
        self._next_video_time = 0.0

        # Let chassis settle on floor for 20 ms and take initial ultrasonic reading
        zero_pwm = np.zeros(4, dtype=np.float64)
        for _ in range(10):
            self._physics_substep(zero_pwm)

        x, y, _ = self._get_robot_pose()
        self._mark_cell_visited(x, y)

        reading = self._do_ultrasonic_ping()
        _, next_angle, entered_s3 = self.controller.process_normal_ping(
            reading.distance_m,
            self.servo.commanded_angle_deg,
            self._sim_time,
            self.cfg.observation.max_reading_age_sec,
        )
        self.servo.command(next_angle, self._sim_time)
        self._record_telemetry(0.0, 0.0, reading=reading)

        # Advance initial Stage 1 cruise internally so the RL agent's first step is a real Stage 2 decision
        if self.controller.stage == ControlStage.STAGE_1_CRUISE:
            _, s1_col, s1_s3 = self._execute_stage1_cruise()
            if s1_col:
                self._collided = True
            elif s1_s3:
                entered_s3 = True
        if entered_s3 and not self._collided:
            self._stage3_entries += 1
            t_s3 = self._sim_time
            s3_col = self._execute_stage3_recovery()
            self._stage3_time_sec += max(0.0, self._sim_time - t_s3)
            if s3_col:
                self._collided = True

        return self._build_obs(), self._build_info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._step_count += 1
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        rw = self.cfg.reward

        # Every RL step executes a real Stage-2 (throttle, steering) decision
        throttle, steering = self.controller.map_rl_action(act)
        self._action_history.append((throttle, steering))

        t0 = self._sim_time
        x0, y0, yaw0 = self._get_robot_pose()
        reading, collided = self._step_until_next_ping(throttle, steering)
        x1, y1, _ = self._get_robot_pose()
        self._stage2_time_sec += max(0.0, self._sim_time - t0)

        # Forward displacement projected along heading
        dx, dy = x1 - x0, y1 - y0
        forward_disp = dx * math.cos(yaw0) + dy * math.sin(yaw0)
        self._total_distance_m += math.hypot(dx, dy)

        reward = rw.forward_velocity_weight * forward_disp + rw.stage2_step_penalty
        if self._mark_cell_visited(x1, y1):
            reward += rw.exploration_cell_bonus

        delta_a = act - self._prev_action
        reward -= rw.smoothness_penalty_weight * float(np.dot(delta_a, delta_a))
        self._prev_action = act.copy()

        terminated = False
        entered_stage3 = False

        if collided:
            self._collided = True
            reward += rw.collision_penalty
            terminated = True
        elif reading is not None:
            # Smooth clearance shaping before Stage 3 triggers
            warn_band = self.cfg.stages.d_critical_m * 2.0
            if reading.distance_m < warn_band:
                closeness = (warn_band - reading.distance_m) / max(warn_band, 1e-6)
                reward -= rw.clearance_penalty_weight * max(0.0, closeness)

            new_stage, next_angle, entered_stage3 = self.controller.process_normal_ping(
                reading.distance_m,
                self.servo.commanded_angle_deg,
                self._sim_time,
                self.cfg.observation.max_reading_age_sec,
            )
            self.servo.command(next_angle, self._sim_time)

            # If Stage 2 cleared the obstacle and promoted to Stage 1, execute Stage 1 cruise internally
            # and credit its capped forward progress directly to the Stage 2 action that cleared into open space!
            if new_stage == ControlStage.STAGE_1_CRUISE and not entered_stage3:
                s1_rew, s1_col, s1_entered_s3 = self._execute_stage1_cruise()
                reward += min(s1_rew, rw.stage1_cruise_reward_cap)
                if s1_col:
                    self._collided = True
                    reward += rw.collision_penalty
                    terminated = True
                elif s1_entered_s3:
                    entered_stage3 = True

            if entered_stage3 and not terminated:
                self._stage3_entries += 1
                reward += rw.stage3_entry_penalty
                t_s3 = self._sim_time
                s3_collided = self._execute_stage3_recovery()
                self._stage3_time_sec += max(0.0, self._sim_time - t_s3)
                if s3_collided:
                    self._collided = True
                    reward += rw.collision_penalty
                    terminated = True
                else:
                    # Take one fresh forward ping after Stage 3 finishes so RL sees post-recovery space
                    fresh_reading, post_col = self._step_until_next_ping(0.0, 0.0)
                    if post_col:
                        self._collided = True
                        reward += rw.collision_penalty
                        terminated = True
                    elif fresh_reading is not None:
                        self.controller.last_distance_m = fresh_reading.distance_m
                        self.controller._update_nearest_sweep_slot(
                            self.servo.commanded_angle_deg, fresh_reading.distance_m, self._sim_time
                        )

        truncated = (not terminated) and (
            self._step_count >= rw.max_episode_steps or self._sim_time >= rw.max_episode_sim_time_sec
        )
        info = self._build_info(entered_stage3=entered_stage3)
        return self._build_obs(), float(reward), terminated, truncated, info

    def _build_info(self, *, entered_stage3: bool = False) -> dict[str, Any]:
        total_time = max(self._sim_time, 1e-6)
        avg_speed = self._total_distance_m / total_time
        return {
            "stage": int(self.controller.stage),
            "entered_stage3": entered_stage3,
            "stage3_entries": self._stage3_entries,
            "collided": self._collided,
            "sim_time_sec": self._sim_time,
            "total_distance_m": self._total_distance_m,
            "avg_speed_mps": avg_speed,
            "stage1_fraction": float(np.clip(self._stage1_time_sec / total_time, 0.0, 1.0)),
            "visited_cells": len(self._visited_cells),
            "arena_level": self.cfg.arena.level,
            "battery_voltage_v": self.drivetrain.last_state.battery_voltage_v,
        }

    def add_ultrasonic_rays_to_scene(self, scene: mujoco.MjvScene, max_vis_dist: float = 2.2) -> None:
        """Overlay live 3D ultrasonic cone beam rays directly into a MuJoCo MjvScene."""
        reading = self._last_reading
        if reading is None:
            return
        origin = reading.ray_origin
        d_crit = self.cfg.stages.d_critical_m
        d_s2 = self.cfg.stages.d_stage2_enter_m
        identity_mat = np.eye(3, dtype=np.float64).ravel()
        zero_vec = np.zeros(3, dtype=np.float64)
        for idx, (rdir, rdist) in enumerate(zip(reading.ray_dirs, reading.ray_distances)):
            if scene.ngeom >= scene.maxgeom:
                break
            d_vis = min(float(rdist), max_vis_dist)
            if d_vis < 0.01:
                continue
            end = origin + rdir * d_vis
            if rdist < d_crit:
                rgba = np.array([0.98, 0.20, 0.20, 0.78 if idx == 0 else 0.42], dtype=np.float32)
            elif rdist < d_s2:
                rgba = np.array([0.98, 0.72, 0.10, 0.78 if idx == 0 else 0.38], dtype=np.float32)
            else:
                rgba = np.array([0.12, 0.92, 0.45, 0.72 if idx == 0 else 0.30], dtype=np.float32)
            radius = 0.0045 if idx == 0 else 0.0025
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, zero_vec, zero_vec, identity_mat, rgba)
            geom.label = ""
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, origin, end)
            scene.ngeom += 1

    def render(self) -> np.ndarray | None:
        if self.model is None or self.data is None:
            return None
        if self.renderer is None:
            self.renderer = mujoco.Renderer(
                self.model,
                height=self.cfg.sim.render_height,
                width=self.cfg.sim.render_width,
            )
        self.renderer.update_scene(self.data, camera=self.camera_name)
        self.add_ultrasonic_rays_to_scene(self.renderer.scene)
        return self.renderer.render()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
