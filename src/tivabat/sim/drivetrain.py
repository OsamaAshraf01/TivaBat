"""Electrical & mechanical drivetrain model for a 4WD robot with 2x L298N H-bridges and battery sag."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tivabat.config import DrivetrainConfig

# Wheel channel order everywhere in TivaBat: [FL, RL, FR, RR]
WHEEL_NAMES = ("wheel_fl", "wheel_rl", "wheel_fr", "wheel_rr")


@dataclass
class DrivetrainState:
    """Telemetry snapshot of the electrical and mechanical drivetrain."""

    battery_voltage_v: float
    total_current_a: float
    channel_currents_a: np.ndarray  # shape (4,)
    channel_voltages_v: np.ndarray  # shape (4,)
    channel_torques_nm: np.ndarray  # shape (4,)


class L298NDrivetrain:
    """Simulates battery pack sag, 2x L298N Darlington drop, motor deadband, and 4-channel DC gearmotors."""

    V_REF = 6.0

    def __init__(self, cfg: DrivetrainConfig) -> None:
        self.cfg = cfg
        self._soc: float = cfg.battery_initial_soc
        self._per_wheel_trim = np.asarray(cfg.per_wheel_trim, dtype=np.float64)
        self._pwm_deadband: float = cfg.pwm_deadband
        self._filtered_torques = np.zeros(4, dtype=np.float64)
        self._last_state = DrivetrainState(
            battery_voltage_v=cfg.battery_voltage_nominal,
            total_current_a=0.0,
            channel_currents_a=np.zeros(4, dtype=np.float64),
            channel_voltages_v=np.zeros(4, dtype=np.float64),
            channel_torques_nm=np.zeros(4, dtype=np.float64),
        )
        self._recompute_motor_constants()

    def _recompute_motor_constants(self) -> None:
        omega_nl = self.cfg.motor_no_load_rpm_at_6v * (2.0 * np.pi / 60.0)
        self._ke = self.V_REF / omega_nl  # V / (rad/s)
        i_stall = self.V_REF / self.cfg.motor_resistance_ohm
        self._kt = self.cfg.motor_stall_torque_nm_at_6v / i_stall  # N*m / A

    def reset(
        self,
        *,
        battery_soc: float | None = None,
        per_wheel_trim: np.ndarray | tuple[float, float, float, float] | None = None,
        pwm_deadband: float | None = None,
    ) -> None:
        """Reset electrical state (optionally overriding randomized episode parameters)."""
        self._soc = float(self.cfg.battery_initial_soc if battery_soc is None else battery_soc)
        if per_wheel_trim is not None:
            self._per_wheel_trim = np.asarray(per_wheel_trim, dtype=np.float64)
        else:
            self._per_wheel_trim = np.asarray(self.cfg.per_wheel_trim, dtype=np.float64)
        self._pwm_deadband = float(self.cfg.pwm_deadband if pwm_deadband is None else pwm_deadband)
        self._filtered_torques.fill(0.0)

    @property
    def open_circuit_voltage(self) -> float:
        """Open-circuit battery voltage from current state-of-charge."""
        v_min = self.cfg.battery_voltage_min
        v_nom = self.cfg.battery_voltage_nominal
        return v_min + (v_nom - v_min) * float(np.clip(self._soc, 0.0, 1.0))

    @property
    def last_state(self) -> DrivetrainState:
        return self._last_state

    def compute_torques(
        self,
        pwm_cmds: np.ndarray,
        wheel_omegas_rad_s: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Compute 4-channel wheel torques (N*m) given normalized PWM commands in [-1, 1] and wheel speeds.

        Args:
            pwm_cmds: shape (4,) array of PWM duty cycles for [FL, RL, FR, RR] in [-1, 1].
            wheel_omegas_rad_s: shape (4,) angular velocities (rad/s) for [FL, RL, FR, RR].
            dt: simulation timestep (s).
        """
        pwm = np.clip(np.asarray(pwm_cmds, dtype=np.float64), -self.cfg.max_pwm, self.cfg.max_pwm)
        omegas = np.asarray(wheel_omegas_rad_s, dtype=np.float64)

        if not self.cfg.enable_realistic_electrical:
            # Clean idealized DC motor model at fixed reference voltage (no sag, no L298N drop, no deadband)
            v_applied = pwm * self.V_REF
            currents = (v_applied - self._ke * omegas) / self.cfg.motor_resistance_ohm
            max_tau = 1.5 * self.cfg.motor_stall_torque_nm_at_6v
            torques = np.clip(self._kt * currents, -max_tau, max_tau)
            self._last_state = DrivetrainState(
                battery_voltage_v=self.V_REF,
                total_current_a=float(np.sum(np.abs(currents))),
                channel_currents_a=currents,
                channel_voltages_v=v_applied,
                channel_torques_nm=torques,
            )
            return torques

        # Apply per-wheel calibration/asymmetry
        pwm_eff = np.clip(pwm * self._per_wheel_trim, -self.cfg.max_pwm, self.cfg.max_pwm)

        # Apply PWM deadband (motor does not overcome stiction below deadband duty)
        active = np.abs(pwm_eff) >= self._pwm_deadband
        u = np.where(active, pwm_eff, 0.0)

        v_oc = self.open_circuit_voltage
        r_m = self.cfg.motor_resistance_ohm
        r_bat = self.cfg.battery_internal_resistance_ohm
        v_drop_min = self.cfg.l298n_vdrop_min_v
        v_drop_k = self.cfg.l298n_vdrop_per_amp_v

        # Solve coupled battery-sag + L298N current-dependent drop via 3 fast fixed-point iterations
        v_bat = v_oc
        currents = np.zeros(4, dtype=np.float64)
        v_applied = np.zeros(4, dtype=np.float64)

        for _ in range(3):
            for i in range(4):
                if u[i] == 0.0:
                    # Active L298N short-brake (IN1=IN2=HIGH): back-EMF brakes wheel smoothly to rest
                    v_applied[i] = 0.0
                    currents[i] = (-self._ke * omegas[i]) / r_m
                    continue
                v_drop = v_drop_min + v_drop_k * abs(currents[i])
                v_avail = max(0.0, v_bat - v_drop)
                v_m = u[i] * v_avail
                v_applied[i] = v_m
                currents[i] = (v_m - self._ke * omegas[i]) / r_m

            # Total battery draw approximates average PWM-weighted supply current
            i_bat = float(np.sum(np.abs(u * currents)))
            v_bat = max(self.cfg.battery_voltage_min * 0.65, v_oc - i_bat * r_bat)

        max_tau = 2.0 * self.cfg.motor_stall_torque_nm_at_6v
        raw_torques = np.clip(self._kt * currents, -max_tau, max_tau)

        # First-order motor/PWM lag
        tau_c = self.cfg.motor_time_constant_sec
        if tau_c > 1e-6 and dt > 0.0:
            alpha = min(1.0, dt / tau_c)
            self._filtered_torques += alpha * (raw_torques - self._filtered_torques)
            torques = self._filtered_torques.copy()
        else:
            torques = raw_torques
            self._filtered_torques = torques.copy()

        self._last_state = DrivetrainState(
            battery_voltage_v=float(v_bat),
            total_current_a=float(np.sum(np.abs(u * currents))),
            channel_currents_a=currents,
            channel_voltages_v=v_applied,
            channel_torques_nm=torques,
        )
        return torques
