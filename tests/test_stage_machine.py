"""Tests for the 3-stage state machine (hysteresis & Stage 3 Static-Wise Bat priority/retry logic)."""

from __future__ import annotations

from tivabat.config import StageConfig
from tivabat.control.interface import ControlStage, Stage3SubState
from tivabat.control.stage_machine import ThreeStageController


def test_stage1_stage2_hysteresis() -> None:
    cfg = StageConfig(
        d_stage2_enter_m=0.90,
        d_stage2_exit_m=1.10,
        d_critical_m=0.30,
        stage1_scan_angles_deg=[0.0],
        stage2_scan_angles_deg=[-30.0, 0.0, 30.0],
    )
    ctrl = ThreeStageController(cfg, max_range_m=4.0)
    assert ctrl.stage == ControlStage.STAGE_1_CRUISE

    # Still clear (> 0.90) -> remain Stage 1
    st, _, s3 = ctrl.process_normal_ping(1.5, 0.0, sim_time=0.1)
    assert st == ControlStage.STAGE_1_CRUISE and not s3

    # Obstacle < 0.90 -> enter Stage 2
    st, _, s3 = ctrl.process_normal_ping(0.80, 0.0, sim_time=0.2)
    assert st == ControlStage.STAGE_2_RL_AVOID and not s3

    # In hysteresis band (1.00 is between 0.90 and 1.10) -> stay in Stage 2!
    for idx, ang in enumerate([-30.0, 0.0, 30.0]):
        st, _, _ = ctrl.process_normal_ping(1.00, ang, sim_time=0.3 + 0.1 * idx)
    assert st == ControlStage.STAGE_2_RL_AVOID

    # All sweep slots clear (> 1.10) -> return cleanly to Stage 1
    for idx, ang in enumerate([-30.0, 0.0, 30.0]):
        st, _, _ = ctrl.process_normal_ping(1.50, ang, sim_time=0.7 + 0.1 * idx)
    assert st == ControlStage.STAGE_1_CRUISE


def test_stage3_static_wise_bat_right_priority_and_retry() -> None:
    cfg = StageConfig(
        d_critical_m=0.30,
        d_stage2_enter_m=0.90,
        d_stage2_exit_m=1.10,
        stage3_scan_angles_deg=[-90.0, 90.0],  # RIGHT (-90) priority over LEFT (+90)
        stage3_safe_distance_m=0.60,
        stage3_retry_rotate_deg=-35.0,
        stage3_stop_settle_sec=0.10,
    )
    ctrl = ThreeStageController(cfg, max_range_m=4.0)

    # Case 1: Both RIGHT and LEFT are safe -> must choose RIGHT (turn_dir == -1.0)
    st, first_ang, entered = ctrl.process_normal_ping(0.20, 0.0, sim_time=1.0)
    assert entered and st == ControlStage.STAGE_3_STATIC_BAT
    assert first_ang == -90.0
    ctrl.advance_stage3_timer(0.12)
    assert ctrl.s3_substate == Stage3SubState.SCANNING

    exited, next_ang = ctrl.record_stage3_scan_ping(1.20)  # Right = 1.20 (safe)
    assert not exited and next_ang == 90.0
    exited, _ = ctrl.record_stage3_scan_ping(1.80)  # Left = 1.80 (also safe)
    assert not exited
    assert ctrl.s3_substate == Stage3SubState.ROTATING_TO_SAFE
    assert ctrl.s3_turn_dir == -1.0  # Prioritized RIGHT over LEFT!

    # Case 2: RIGHT blocked, LEFT safe -> must choose LEFT (turn_dir == +1.0)
    ctrl.reset(0.0)
    ctrl.enter_stage3()
    ctrl.advance_stage3_timer(0.12)
    ctrl.record_stage3_scan_ping(0.25)  # Right blocked
    ctrl.record_stage3_scan_ping(1.10)  # Left safe
    assert ctrl.s3_substate == Stage3SubState.ROTATING_TO_SAFE
    assert ctrl.s3_turn_dir == 1.0

    # Case 3: Both blocked -> must execute small RIGHT retry rotation and return to SCANNING
    ctrl.reset(0.0)
    ctrl.enter_stage3()
    ctrl.advance_stage3_timer(0.12)
    ctrl.record_stage3_scan_ping(0.25)  # Right blocked
    ctrl.record_stage3_scan_ping(0.25)  # Left blocked
    assert ctrl.s3_substate == Stage3SubState.ROTATING_RETRY
    assert ctrl.s3_turn_dir == -1.0
    assert ctrl.s3_retries == 1

    # Finish retry rotation + post-rotate settle -> back to SCANNING
    ctrl.advance_stage3_timer(ctrl.s3_timer_remaining + 0.01)
    assert ctrl.s3_substate == Stage3SubState.POST_ROTATE_SETTLE
    ctrl.advance_stage3_timer(ctrl.s3_timer_remaining + 0.01)
    assert ctrl.s3_substate == Stage3SubState.SCANNING
