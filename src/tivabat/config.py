"""Typed Pydantic configuration schemas for the TivaBat simulation engine.

Coordinate & angle conventions used throughout TivaBat (standard MuJoCo Z-up):
- Robot frame: +X is forward, +Y is left, +Z is up.
- Yaw / servo angles in degrees: 0 deg = straight ahead (+X),
  positive (+) = LEFT (CCW), negative (-) = RIGHT (CW).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Tuple

import yaml
from pydantic import BaseModel, Field, model_validator


class ChassisConfig(BaseModel):
    """Physical geometry and contact properties of the 4WD chassis."""

    length_m: float = Field(0.22, gt=0.05, description="Chassis length along X (m)")
    width_m: float = Field(0.14, gt=0.05, description="Chassis body width along Y (m)")
    height_m: float = Field(0.06, gt=0.02, description="Chassis body height along Z (m)")
    mass_kg: float = Field(1.15, gt=0.1, description="Chassis body mass excluding wheels (kg)")
    chassis_clearance_m: float = Field(0.025, gt=0.005, description="Bottom clearance above ground (m)")

    wheel_radius_m: float = Field(0.033, gt=0.01, description="Wheel radius (m), typical 65mm smart-car wheel")
    wheel_width_m: float = Field(0.026, gt=0.005, description="Wheel tire width (m)")
    wheel_mass_kg: float = Field(0.05, gt=0.005, description="Mass per wheel (kg)")
    wheelbase_m: float = Field(0.14, gt=0.04, description="Front-to-rear axle distance (m)")
    track_width_m: float = Field(0.175, gt=0.05, description="Left-to-right wheel center distance (m)")

    com_offset_xyz: Tuple[float, float, float] = Field(
        (0.0, 0.0, 0.0), description="Center-of-mass offset in chassis frame (m)"
    )
    wheel_sliding_friction: float = Field(0.85, gt=0.05, description="Tire-floor sliding friction mu")
    wheel_torsional_friction: float = Field(0.01, ge=0.0, description="Tire-floor torsional friction")
    wheel_rolling_friction: float = Field(0.002, ge=0.0, description="Tire-floor rolling friction")
    wheel_joint_damping: float = Field(0.0015, ge=0.0, description="Passive drivetrain/bearing damping")


class DrivetrainConfig(BaseModel):
    """2x L298N H-bridge + battery + 4 independent DC gearmotor electrical/mechanical model."""

    enable_realistic_electrical: bool = Field(
        True, description="When False, uses idealized linear torque without battery sag or L298N voltage drop"
    )
    battery_voltage_nominal: float = Field(8.4, gt=3.0, description="Nominal battery pack voltage (V), e.g., 2S LiPo")
    battery_voltage_min: float = Field(6.4, gt=2.0, description="Discharged cutoff voltage (V)")
    battery_internal_resistance_ohm: float = Field(0.18, ge=0.0, description="Battery pack ESR (Ohm)")
    battery_initial_soc: float = Field(0.85, ge=0.0, le=1.0, description="Initial battery state of charge [0, 1]")

    # L298N BJT Darlington bridge voltage drop: V_drop = vdrop_min + vdrop_per_amp * I_channel
    l298n_vdrop_min_v: float = Field(1.8, ge=0.0, description="Base L298N saturation drop at low current (V)")
    l298n_vdrop_per_amp_v: float = Field(0.7, ge=0.0, description="Additional L298N drop per amp (V/A)")

    # Per-wheel DC gearmotor parameters (typical TT / N20 / JGA25 geared motor)
    motor_resistance_ohm: float = Field(4.5, gt=0.1, description="Armature winding resistance per motor (Ohm)")
    motor_no_load_rpm_at_6v: float = Field(220.0, gt=10.0, description="No-load output shaft RPM at 6V")
    motor_stall_torque_nm_at_6v: float = Field(0.18, gt=0.005, description="Stall torque at 6V per wheel (N*m)")
    pwm_deadband: float = Field(0.18, ge=0.0, lt=0.8, description="Normalized PWM duty below which motor stalls")
    motor_time_constant_sec: float = Field(0.025, ge=0.0, description="First-order motor/PWM response lag (s)")

    # 4 independent channels: [FL, RL, FR, RR]
    per_wheel_trim: Tuple[float, float, float, float] = Field(
        (1.0, 1.0, 1.0, 1.0), description="Per-wheel gain calibration multipliers [FL, RL, FR, RR]"
    )
    max_pwm: float = Field(1.0, gt=0.1, le=1.0, description="Maximum allowed PWM magnitude")


class ServoConfig(BaseModel):
    """Servo motor mounting and dynamics carrying the ultrasonic sensor."""

    enable_realistic_servo: bool = Field(
        True, description="When False, servo teleports instantly with zero latency/backlash/offset"
    )
    mount_pos_xyz: Tuple[float, float, float] = Field(
        (0.092, 0.0, 0.068), description="Ultrasonic/servo origin in chassis frame (m)"
    )
    min_angle_deg: float = Field(-100.0, ge=-180.0, le=0.0)
    max_angle_deg: float = Field(100.0, ge=0.0, le=180.0)
    slew_rate_deg_per_sec: float = Field(250.0, gt=10.0, description="Max servo angular speed (deg/s), ~0.24s/60deg loaded")
    settling_time_sec: float = Field(0.060, ge=0.0, description="Mechanical settling delay after reaching target (s)")
    command_latency_sec: float = Field(0.025, ge=0.0, description="PWM update / MCU-to-servo latency (s)")
    zero_offset_deg: float = Field(0.0, ge=-20.0, le=20.0, description="Mechanical mounting zero-angle error (deg)")
    backlash_deg: float = Field(1.5, ge=0.0, le=15.0, description="Gearbox deadband/backlash width (deg)")


class UltrasonicConfig(BaseModel):
    """HC-SR04-class acoustic sensor model (multi-ray cone + specular reflection + noise)."""

    enable_realistic_acoustics: bool = Field(
        True, description="When False, uses clean center+cone raycast without specular dropouts or bias"
    )
    min_range_m: float = Field(0.03, ge=0.0, description="Near blind zone distance (m)")
    max_range_m: float = Field(4.0, gt=0.2, description="Maximum measurable range / timeout distance (m)")
    ping_cycle_sec: float = Field(0.060, gt=0.005, description="Minimum time between consecutive pings (s)")
    echo_latency_sec: float = Field(0.015, ge=0.0, description="Additional acoustic/MCU processing latency (s)")

    # Multi-ray acoustic cone approximation
    cone_half_angle_deg: float = Field(12.5, ge=0.0, le=45.0, description="Half-angle of ultrasonic beam cone (deg)")
    cone_rings: int = Field(2, ge=0, le=4, description="Concentric ray rings around center ray (0 = single ray)")
    rays_per_ring: int = Field(6, ge=3, le=16, description="Rays per concentric ring")

    # Specular reflection (smooth angled walls deflect sound away -> timeout/max_range)
    specular_angle_deg: float = Field(
        58.0, ge=10.0, le=89.0, description="Incidence angle from surface normal above which specular dropout occurs"
    )
    specular_dropout_prob: float = Field(0.85, ge=0.0, le=1.0, description="Dropout probability on smooth steep surfaces")

    # Calibration & noise
    distance_bias_m: float = Field(0.0, ge=-0.2, le=0.2, description="Additive calibration bias (m)")
    distance_scale: float = Field(1.0, gt=0.5, lt=1.5, description="Multiplicative scale error")
    noise_std_m: float = Field(0.008, ge=0.0, description="Base Gaussian range noise std (m)")
    noise_proportional: float = Field(0.005, ge=0.0, description="Range-proportional noise std fraction")
    random_dropout_prob: float = Field(0.015, ge=0.0, le=0.5, description="Random echo-loss probability -> max_range")
    blind_zone_behavior: Literal["max_range", "min_range"] = Field(
        "max_range", description="HC-SR04 output inside blind zone (<min_range_m)"
    )


class StageConfig(BaseModel):
    """Configuration for the 3-stage control architecture (Stage 1 Cruise, Stage 2 RL, Stage 3 Static-Wise Bat)."""

    # Hysteresis thresholds
    d_stage2_enter_m: float = Field(0.95, gt=0.1, description="Enter Stage 2 when distance < this (m)")
    d_stage2_exit_m: float = Field(1.10, gt=0.1, description="Return to Stage 1 when all recent distances > this (m)")
    d_critical_m: float = Field(0.36, gt=0.05, description="Enter Stage 3 (Static-Wise Bat) when distance < this (m)")

    # Stage 1: Bat in Flight (open-space fast cruising)
    stage1_speed: float = Field(1.0, gt=0.0, le=1.0, description="Stage 1 normalized forward throttle")
    stage1_scan_angles_deg: list[float] = Field(
        default_factory=lambda: [0.0],
        description="Servo scan angles in Stage 1 (deg); [0.0] keeps sensor facing straight ahead",
    )

    # Stage 2: Cautious Bat (RL obstacle avoidance while rolling forward)
    stage2_scan_angles_deg: list[float] = Field(
        default_factory=lambda: [-45.0, -22.5, 0.0, 22.5, 45.0],
        description="Multi-angle sweep list in Stage 2 (deg, negative=right, positive=left)",
    )
    stage2_min_speed: float = Field(
        0.30, ge=-1.0, le=1.0, description="Minimum forward throttle in Stage 2 (prevents static stop-and-spin)"
    )
    stage2_max_speed: float = Field(0.85, gt=0.0, le=1.0, description="Maximum throttle allowed for RL in Stage 2")
    stage2_max_steering: float = Field(
        0.85, gt=0.0, le=1.0, description="Maximum steering magnitude in Stage 2 (keeps moving arcs)"
    )

    # Stage 3: Static-Wise Bat (hardcoded open-loop recovery)
    stage3_scan_angles_deg: list[float] = Field(
        default_factory=lambda: [-90.0, 90.0],
        description="Angles scanned in Stage 3 in priority order (default: -90 right first, then +90 left)",
    )
    stage3_safe_distance_m: float = Field(0.55, gt=0.1, description="Clearance threshold to adopt a direction in Stage 3")
    stage3_retry_rotate_deg: float = Field(
        -35.0, description="Small in-place rotation angle if no direction is safe (negative=right)"
    )
    stage3_turn_pwm: float = Field(0.70, gt=0.1, le=1.0, description="PWM magnitude used for open-loop Stage 3 rotation")
    stage3_nominal_turn_rate_deg_per_sec: float = Field(
        65.0, gt=10.0, description="Calibrated open-loop yaw rate at stage3_turn_pwm (deg/s)"
    )
    stage3_stop_settle_sec: float = Field(0.18, ge=0.0, description="Pause duration to bring chassis to full stop (s)")
    stage3_max_retries: int = Field(24, ge=1, description="Safety cap on retries within a single Stage 3 invocation")

    @model_validator(mode="after")
    def validate_thresholds(self) -> "StageConfig":
        if self.d_critical_m >= self.d_stage2_enter_m:
            raise ValueError("d_critical_m must be strictly less than d_stage2_enter_m")
        if self.d_stage2_exit_m < self.d_stage2_enter_m:
            raise ValueError("d_stage2_exit_m must be >= d_stage2_enter_m")
        if not self.stage1_scan_angles_deg:
            raise ValueError("stage1_scan_angles_deg cannot be empty")
        if not self.stage2_scan_angles_deg:
            raise ValueError("stage2_scan_angles_deg cannot be empty")
        if not self.stage3_scan_angles_deg:
            raise ValueError("stage3_scan_angles_deg cannot be empty")
        return self


class DomainRandomizationConfig(BaseModel):
    """Per-episode domain randomization ranges for sim-to-real transfer."""

    enabled: bool = Field(True, description="Enable per-episode randomization of physical & sensor parameters")
    mass_scale_range: Tuple[float, float] = (0.88, 1.15)
    wheel_friction_range: Tuple[float, float] = (0.45, 1.15)
    battery_soc_range: Tuple[float, float] = (0.20, 1.00)
    per_wheel_trim_range: Tuple[float, float] = (0.90, 1.10)
    pwm_deadband_range: Tuple[float, float] = (0.12, 0.26)
    servo_slew_scale_range: Tuple[float, float] = (0.80, 1.20)
    servo_zero_offset_deg_range: Tuple[float, float] = (-4.0, 4.0)
    servo_backlash_deg_range: Tuple[float, float] = (0.5, 3.0)
    ultrasonic_bias_m_range: Tuple[float, float] = (-0.025, 0.025)
    ultrasonic_scale_range: Tuple[float, float] = (0.96, 1.04)
    ultrasonic_noise_std_range: Tuple[float, float] = (0.004, 0.020)
    specular_angle_deg_range: Tuple[float, float] = (50.0, 68.0)


class ArenaConfig(BaseModel):
    """Procedural 3D arena generation parameters."""

    level: Literal["L1", "L2", "L3"] = Field("L1", description="Curriculum difficulty level")
    size_m: float = Field(6.0, gt=2.0, description="Outer square arena width/length (m)")
    wall_height_m: float = Field(0.50, gt=0.15, description="Height of walls and obstacles (m)")
    obstacle_density: float = Field(1.0, ge=0.0, le=3.0, description="Multiplier on generated obstacle count")
    specular_wall_fraction: float = Field(
        0.35, ge=0.0, le=1.0, description="Fraction of obstacles/walls marked acoustically smooth"
    )
    min_spawn_clearance_m: float = Field(0.65, gt=0.2, description="Minimum distance from obstacles at robot spawn")


class RewardConfig(BaseModel):
    """Reward shaping weights for Stage 2 RL cruising & obstacle avoidance."""

    forward_velocity_weight: float = Field(2.5, description="Reward per meter of forward displacement along heading")
    exploration_cell_bonus: float = Field(0.45, description="One-time bonus for entering a new spatial grid cell")
    exploration_cell_size_m: float = Field(0.45, gt=0.1, description="Grid cell size for exploration bonus (m)")
    stage3_entry_penalty: float = Field(-8.0, description="Heavy penalty whenever Stage 3 is triggered")
    collision_penalty: float = Field(-20.0, description="Terminal penalty on physical chassis collision")
    clearance_penalty_weight: float = Field(0.4, ge=0.0, description="Smooth penalty when approaching d_critical")
    smoothness_penalty_weight: float = Field(0.05, ge=0.0, description="Penalty on rapid action changes")
    stage1_cruise_bonus_per_m: float = Field(
        0.75, ge=0.0, description="Bonus per meter cruised safely in Stage 1 (credited to clearing Stage-2 action)"
    )
    stage1_cruise_reward_cap: float = Field(
        6.0, gt=0.5, description="Cap on single-transition Stage-1 cruise reward to keep PPO value variance low"
    )
    stage2_step_penalty: float = Field(
        -0.08, le=0.0, description="Small per-step Stage-2 time cost so turning toward the closer open side wins"
    )
    max_episode_steps: int = Field(250, gt=10, description="Maximum Stage-2 RL decision steps per episode")
    max_episode_sim_time_sec: float = Field(30.0, gt=2.0, description="Maximum simulated wall time per episode (s)")


class ObservationConfig(BaseModel):
    """POMDP sweep-buffer and action-history observation settings."""

    action_history_len: int = Field(4, ge=1, le=16, description="Number of past (throttle, steering) actions included")
    max_reading_age_sec: float = Field(2.5, gt=0.2, description="Age normalization cap for sweep buffer slots (s)")
    obs_max_range_m: float = Field(
        2.0, gt=0.5, description="Distance normalization cap in obs so near/mid obstacles span full [0, 1] range"
    )


class SimConfig(BaseModel):
    """Core MuJoCo stepping parameters."""

    physics_dt: float = Field(0.002, gt=0.0001, le=0.01, description="MuJoCo physics integration timestep (s)")
    collision_force_threshold_n: float = Field(0.5, ge=0.0, description="Contact check threshold for obstacle hits")
    render_width: int = Field(640, gt=64)
    render_height: int = Field(480, gt=64)


class TrainingConfig(BaseModel):
    """Stable-Baselines3 training & curriculum settings."""

    algorithm: Literal["ppo", "sac"] = "ppo"
    total_timesteps: int = 300_000
    n_envs: int = Field(0, ge=0, description="0 = auto-detect CPU count (capped at 12)")
    policy_hidden_sizes: list[int] = Field(default_factory=lambda: [64, 64])
    learning_rate: float = 3e-4
    batch_size: int = 256
    n_steps: int = 512
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.02
    seed: int = 42
    eval_freq: int = 25_000
    n_eval_episodes: int = 10
    checkpoint_freq: int = 50_000
    curriculum_enabled: bool = True
    curriculum_l2_timestep: int = 80_000
    curriculum_l3_timestep: int = 180_000
    output_dir: str = "runs/default"


class TivaBatConfig(BaseModel):
    """Top-level configuration object for TivaBat simulation and training."""

    sim: SimConfig = Field(default_factory=SimConfig)
    chassis: ChassisConfig = Field(default_factory=ChassisConfig)
    drivetrain: DrivetrainConfig = Field(default_factory=DrivetrainConfig)
    servo: ServoConfig = Field(default_factory=ServoConfig)
    ultrasonic: UltrasonicConfig = Field(default_factory=UltrasonicConfig)
    stages: StageConfig = Field(default_factory=StageConfig)
    domain_randomization: DomainRandomizationConfig = Field(default_factory=DomainRandomizationConfig)
    arena: ArenaConfig = Field(default_factory=ArenaConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    observation: ObservationConfig = Field(default_factory=ObservationConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TivaBatConfig":
        """Load and validate a TivaBatConfig from a YAML file."""
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.model_validate(raw)

    def to_yaml(self, path: str | Path) -> None:
        """Persist configuration to YAML."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.model_dump(mode="json"), fh, sort_keys=False)
