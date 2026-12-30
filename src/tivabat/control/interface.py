"""Hardware-like I/O data structures decoupling the 3-stage controller from MuJoCo physics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class ControlStage(IntEnum):
    """Active control stage in the TivaBat 3-stage architecture."""

    STAGE_1_CRUISE = 1
    STAGE_2_RL_AVOID = 2
    STAGE_3_STATIC_BAT = 3


class Stage3SubState(IntEnum):
    """Internal sub-states of the hardcoded Stage 3 (Static-Wise Bat) recovery machine."""

    IDLE = 0
    STOPPING = 1
    SCANNING = 2
    ROTATING_TO_SAFE = 3
    ROTATING_RETRY = 4
    POST_ROTATE_SETTLE = 5


@dataclass
class SensorInput:
    """Pure hardware-available sensor input (no privileged simulator state)."""

    distance_m: float
    servo_angle_deg: float
    sim_time: float


@dataclass
class ControllerCommand:
    """Actuator command returned by the controller to the robot/simulator."""

    pwm_4ch: np.ndarray  # [FL, RL, FR, RR] in [-1, 1]
    servo_target_deg: float
    stage: ControlStage
    throttle: float
    steering: float
