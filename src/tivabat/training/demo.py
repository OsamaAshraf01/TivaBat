"""Rich visual demo suite for TivaBat: multi-cam HUD videos, side-by-side showdowns,
Stage-3 Static-Wise Bat dead-end escape showcase, L1/L2/L3 benchmark gauntlet, and
policy decision-field heatmaps + Tiva C footprint report.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tivabat.config import TivaBatConfig
from tivabat.control.interface import ControlStage
from tivabat.envs.tivabat_env import TivaBatEnv
from tivabat.sim.mjcf_builder import ArenaLayout, ArenaObstacle, build_mjcf
from tivabat.training.evaluate import evaluate_policy, load_policy_fn

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STAGE_COLORS_RGB = {
    1: (37, 99, 235),   # Blue - Stage 1 Cruise
    2: (245, 158, 11),  # Amber - Stage 2 RL Avoid
    3: (220, 38, 38),   # Red - Stage 3 Static-Wise Bat
}

STAGE_LABELS = {
    1: "STAGE 1: CRUISE",
    2: "STAGE 2: RL AVOID",
    3: "STAGE 3: STATIC-WISE BAT",
}


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _draw_radar_minimap(
    env: TivaBatEnv,
    trail: list[tuple[float, float, int]],
    width: int = 320,
    height: int = 240,
) -> np.ndarray:
    """Fast PIL 2D radar/minimap with arena obstacles, colored stage trail & live ultrasonic cone."""
    img = Image.new("RGB", (width, height), (15, 23, 42))
    draw = ImageDraw.Draw(img)
    font_sm = _get_font(11)

    arena = env.arena_layout
    if arena is None:
        return np.asarray(img)

    pad = 14
    map_px = min(width - 2 * pad, height - 28)
    ox_c = width // 2
    oy_c = (height + 16) // 2
    scale = map_px / max(arena.size_m, 1e-3)

    def w2p(wx: float, wy: float) -> tuple[int, int]:
        return int(ox_c + wx * scale), int(oy_c - wy * scale)

    # Outer arena frame
    half = arena.size_m * 0.5
    p_tl = w2p(-half, half)
    p_br = w2p(half, -half)
    draw.rectangle([p_tl, p_br], fill=(22, 33, 55), outline=(100, 116, 139), width=2)

    # Subtle grid lines
    step_m = 1.0
    g = -math.floor(half)
    while g <= math.floor(half):
        if abs(g) < half:
            draw.line([w2p(g, -half), w2p(g, half)], fill=(30, 41, 66), width=1)
            draw.line([w2p(-half, g), w2p(half, g)], fill=(30, 41, 66), width=1)
        g += step_m

    # Obstacles
    for obs in arena.obstacles:
        fill = (148, 163, 184) if obs.specular else (180, 115, 58)
        outline = (226, 232, 240) if obs.specular else (251, 191, 36)
        if obs.kind == "cylinder":
            cx, cy = w2p(obs.pos_xyz[0], obs.pos_xyz[1])
            rr = max(2, int(obs.size[0] * scale))
            draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=fill, outline=outline)
        else:
            hx, hy = obs.size[0], obs.size[1]
            c, s = math.cos(obs.yaw_rad), math.sin(obs.yaw_rad)
            corners = []
            for lx, ly in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
                wx = obs.pos_xyz[0] + c * lx - s * ly
                wy = obs.pos_xyz[1] + s * lx + c * ly
                corners.append(w2p(wx, wy))
            draw.polygon(corners, fill=fill, outline=outline)

    # Robot trail colored by stage
    for i in range(1, len(trail)):
        x0, y0, st0 = trail[i - 1]
        x1, y1, _ = trail[i]
        draw.line([w2p(x0, y0), w2p(x1, y1)], fill=STAGE_COLORS_RGB.get(st0, (59, 130, 246)), width=2)

    # Live ultrasonic cone rays
    reading = env._last_reading
    if reading is not None:
        rx0, ry0 = reading.ray_origin[0], reading.ray_origin[1]
        p0 = w2p(rx0, ry0)
        for rdir, rdist in zip(reading.ray_dirs, reading.ray_distances):
            d_vis = min(float(rdist), 2.2)
            p1 = w2p(rx0 + rdir[0] * d_vis, ry0 + rdir[1] * d_vis)
            if rdist < env.cfg.stages.d_critical_m:
                rcol = (248, 113, 113)
            elif rdist < env.cfg.stages.d_stage2_enter_m:
                rcol = (251, 191, 36)
            else:
                rcol = (52, 211, 153)
            draw.line([p0, p1], fill=rcol, width=1)

    # Oriented robot body triangle
    rx, ry, ryaw = env._get_robot_pose()
    c, s = math.cos(ryaw), math.sin(ryaw)
    tri = []
    for lx, ly in ((0.14, 0.0), (-0.10, 0.09), (-0.10, -0.09)):
        tri.append(w2p(rx + c * lx - s * ly, ry + s * lx + c * ly))
    st_col = STAGE_COLORS_RGB.get(int(env.controller.stage), (59, 130, 246))
    draw.polygon(tri, fill=st_col, outline=(255, 255, 255))

    # Mini-map title bar
    draw.text((8, 4), f"LIVE RADAR ({env.cfg.arena.level}) | Cyan=Specular", fill=(203, 213, 225), font=font_sm)
    return np.asarray(img)


def _compose_hud_frame(
    iso_rgb: np.ndarray,
    chase_rgb: np.ndarray,
    radar_rgb: np.ndarray,
    env: TivaBatEnv,
    title: str,
) -> np.ndarray:
    """Compose a 960x528 multi-camera HUD frame (top bar + 640x480 iso + 320x240 chase + 320x240 radar)."""
    hud_h = 48
    total_w = 960
    total_h = 480 + hud_h  # 528 (divisible by 16 for H.264)

    canvas = Image.new("RGB", (total_w, total_h), (15, 23, 42))
    canvas.paste(Image.fromarray(iso_rgb), (0, hud_h))
    canvas.paste(Image.fromarray(chase_rgb), (640, hud_h))
    canvas.paste(Image.fromarray(radar_rgb), (640, hud_h + 240))

    draw = ImageDraw.Draw(canvas)
    font_title = _get_font(15)
    font_hud = _get_font(13)
    font_tag = _get_font(12)

    # Top HUD bar
    draw.rectangle([(0, 0), (total_w, hud_h)], fill=(15, 23, 42))
    draw.line([(0, hud_h - 1), (total_w, hud_h - 1)], fill=(51, 65, 85), width=2)
    draw.line([(640, hud_h), (640, total_h)], fill=(51, 65, 85), width=2)
    draw.line([(640, hud_h + 240), (total_w, hud_h + 240)], fill=(51, 65, 85), width=2)

    # Policy title
    draw.text((12, 15), title[:20], fill=(248, 250, 252), font=font_title)

    # Stage badge
    stage_id = int(env.controller.stage)
    badge_col = STAGE_COLORS_RGB.get(stage_id, (37, 99, 235))
    badge_txt = STAGE_LABELS.get(stage_id, f"STAGE {stage_id}")
    draw.rounded_rectangle([(190, 9), (388, 39)], radius=6, fill=badge_col)
    draw.text((199, 16), badge_txt, fill=(255, 255, 255), font=font_tag)

    # Live telemetry metrics (compact so all fields fit comfortably within 960px)
    dist_m = env.controller.last_distance_m
    servo_deg = env.servo.actual_angle_deg
    spd = env._total_distance_m / max(env._sim_time, 1e-6)
    bat_v = env.drivetrain.last_state.battery_voltage_v
    hud_txt = (
        f"Sonar: {dist_m:4.2f}m | Srv: {servo_deg:+5.1f}deg | "
        f"{env._total_distance_m:4.1f}m ({spd:.2f}m/s) | "
        f"{bat_v:.2f}V | S3:{env._stage3_entries} | t={env._sim_time:4.1f}s"
    )
    draw.text((398, 16), hud_txt, fill=(226, 232, 240), font=font_tag)

    # Camera corner labels
    draw.rectangle([(644, hud_h + 4), (748, hud_h + 22)], fill=(15, 23, 42))
    draw.text((648, hud_h + 6), "CHASE CAM POV", fill=(226, 232, 240), font=font_tag)

    return np.asarray(canvas)


def record_hud_demo_video(
    cfg: TivaBatConfig,
    policy_spec: str,
    out_video_path: str | Path,
    *,
    title: str | None = None,
    seed: int = 999,
    max_steps: int | None = None,
    fps: int = 20,
    custom_arena: ArenaLayout | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Record a multi-cam (3D iso + chase-cam + live ultrasonic radar + HUD) MP4 video."""
    run_cfg = cfg.model_copy(deep=True)
    if max_steps is not None:
        run_cfg.reward.max_episode_steps = max_steps

    policy_fn = load_policy_fn(policy_spec, run_cfg)
    label = title or (Path(policy_spec).stem if policy_spec not in ("heuristic", "random") else policy_spec.upper())

    frames: list[np.ndarray] = []
    trail: list[tuple[float, float, int]] = []
    renderers: dict[str, mujoco.Renderer] = {}

    def on_frame(env_ref: TivaBatEnv) -> None:
        if env_ref.model is None or env_ref.data is None:
            return
        if "iso" not in renderers:
            renderers["iso"] = mujoco.Renderer(env_ref.model, height=480, width=640)
            renderers["chase"] = mujoco.Renderer(env_ref.model, height=240, width=320)

        x, y, _ = env_ref._get_robot_pose()
        trail.append((x, y, int(env_ref.controller.stage)))

        renderers["iso"].update_scene(env_ref.data, camera="iso_overview")
        iso_rgb = renderers["iso"].render()
        renderers["chase"].update_scene(env_ref.data, camera="chase_cam")
        chase_rgb = renderers["chase"].render()
        radar_rgb = _draw_radar_minimap(env_ref, trail, width=320, height=240)
        frames.append(_compose_hud_frame(iso_rgb, chase_rgb, radar_rgb, env_ref, label))

    env = TivaBatEnv(run_cfg, video_fps=fps, frame_callback=on_frame)
    try:
        if custom_arena is not None:
            # Inject custom showcase arena cleanly by patching generate_arena on this env instance
            orig_build = env._build_scene

            def _custom_build() -> None:
                from tivabat.sim.domain_randomizer import sample_episode_randomization

                env.episode_dr = sample_episode_randomization(env.cfg, env._rng)
                env.arena_layout = custom_arena
                xml_str, env.meta = build_mjcf(
                    env.cfg,
                    custom_arena,
                    chassis_mass_override=env.episode_dr.chassis_mass_kg,
                    wheel_friction_override=env.episode_dr.wheel_sliding_friction,
                )
                env.model = mujoco.MjModel.from_xml_string(xml_str)
                env.data = mujoco.MjData(env.model)
                env._wheel_qvel_ids = [
                    int(env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, f"{w}_joint")])
                    for w in ("wheel_fl", "wheel_rl", "wheel_fr", "wheel_rr")
                ]
                servo_jnt = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "servo_yaw")
                env._servo_qpos_id = int(env.model.jnt_qposadr[servo_jnt])
                env._sensor_site_id = int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "ultrasonic_origin"))
                env._robot_geom_ids = {
                    int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, n)) for n in env.meta.robot_geom_names
                }
                env._obstacle_geom_ids = {
                    int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, n)) for n in env.meta.obstacle_geom_names
                }
                env._specular_geom_ids = {
                    int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, n)) for n in env.meta.specular_geom_names
                }
                mujoco.mj_forward(env.model, env.data)

            env._build_scene = _custom_build  # type: ignore[method-assign]
            _ = orig_build

        obs, info = env.reset(seed=seed)
        done = False
        ep_rew = 0.0
        while not done:
            action = policy_fn(obs)
            obs, rew, term, trunc, info = env.step(action)
            ep_rew += float(rew)
            done = term or trunc
        info["episode_reward"] = ep_rew
    finally:
        for r in renderers.values():
            r.close()
        env.close()

    out = Path(out_video_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out), frames, fps=fps)
    return out, info


def record_side_by_side_showdown(
    cfg: TivaBatConfig,
    left_policy: str,
    right_policy: str,
    out_video_path: str | Path,
    *,
    left_title: str = "BASELINE (HEURISTIC)",
    right_title: str = "TRAINED RL (PPO)",
    seed: int = 999,
    max_steps: int = 220,
    fps: int = 20,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Record two policies side-by-side in the EXACT SAME arena seed for direct visual comparison."""

    def _capture(policy_spec: str, label: str) -> tuple[list[np.ndarray], dict[str, Any]]:
        run_cfg = cfg.model_copy(deep=True)
        run_cfg.reward.max_episode_steps = max_steps
        policy_fn = load_policy_fn(policy_spec, run_cfg)
        f_list: list[np.ndarray] = []
        trail: list[tuple[float, float, int]] = []
        r_iso: list[mujoco.Renderer] = []

        def on_frame(env_ref: TivaBatEnv) -> None:
            if env_ref.model is None or env_ref.data is None:
                return
            if not r_iso:
                r_iso.append(mujoco.Renderer(env_ref.model, height=360, width=480))
            x, y, _ = env_ref._get_robot_pose()
            trail.append((x, y, int(env_ref.controller.stage)))

            r_iso[0].update_scene(env_ref.data, camera="iso_overview")
            iso_rgb = r_iso[0].render()
            radar = _draw_radar_minimap(env_ref, trail, width=480, height=200)

            panel = Image.new("RGB", (480, 608), (15, 23, 42))
            panel.paste(Image.fromarray(iso_rgb), (0, 48))
            panel.paste(Image.fromarray(radar), (0, 408))
            draw = ImageDraw.Draw(panel)
            st_id = int(env_ref.controller.stage)
            draw.rectangle([(0, 0), (480, 48)], fill=(15, 23, 42))
            draw.rounded_rectangle([(8, 8), (225, 38)], radius=6, fill=STAGE_COLORS_RGB.get(st_id, (37, 99, 235)))
            draw.text((16, 15), label, fill=(255, 255, 255), font=_get_font(13))
            spd = env_ref._total_distance_m / max(env_ref._sim_time, 1e-6)
            status = f"Dist:{env_ref._total_distance_m:4.1f}m  {spd:.2f}m/s  S3:{env_ref._stage3_entries}"
            if env_ref._collided:
                status += " [CRASH]"
            draw.text((234, 16), status, fill=(226, 232, 240), font=_get_font(12))
            f_list.append(np.asarray(panel))

        env = TivaBatEnv(run_cfg, video_fps=fps, frame_callback=on_frame)
        try:
            obs, info = env.reset(seed=seed)
            done = False
            ep_rew = 0.0
            while not done:
                act = policy_fn(obs)
                obs, rew, term, trunc, info = env.step(act)
                ep_rew += float(rew)
                done = term or trunc
            info["episode_reward"] = ep_rew
        finally:
            for r in r_iso:
                r.close()
            env.close()
        return f_list, info

    left_frames, left_info = _capture(left_policy, left_title)
    right_frames, right_info = _capture(right_policy, right_title)

    n_frames = max(len(left_frames), len(right_frames))
    divider = np.full((608, 8, 3), 51, dtype=np.uint8)
    combined: list[np.ndarray] = []
    for i in range(n_frames):
        lf = left_frames[min(i, len(left_frames) - 1)]
        rf = right_frames[min(i, len(right_frames) - 1)]
        combined.append(np.concatenate([lf, divider, rf], axis=1))  # 968 x 608 -> pad to 976x608

    # Ensure width divisible by 16 (976 = 61 * 16, 608 = 38 * 16)
    padded = [np.pad(f, ((0, 0), (4, 4), (0, 0)), constant_values=15) for f in combined]

    out = Path(out_video_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out), padded, fps=fps)
    return out, left_info, right_info


def record_stage3_deadend_showcase(
    cfg: TivaBatConfig,
    out_video_path: str | Path,
    *,
    policy_spec: str = "heuristic",
    fps: int = 20,
) -> tuple[Path, dict[str, Any]]:
    """Dedicated U-shaped dead-end pocket showcase proving Stage 3 (Static-Wise Bat) escape live."""
    hz = 0.25
    wt = 0.06
    # Robot starts at (-0.15, 0.0) facing +X straight into a tight U-shaped dead-end pocket at x=+0.85
    obstacles = [
        ArenaObstacle("u_back", "box", (0.85, 0.0, hz), (wt, 0.56, hz), 0.0, False, (0.72, 0.30, 0.26, 1.0)),
        ArenaObstacle("u_left", "box", (0.25, 0.52, hz), (0.62, wt, hz), 0.0, False, (0.65, 0.42, 0.30, 1.0)),
        ArenaObstacle("u_right", "box", (0.25, -0.52, hz), (0.62, wt, hz), 0.0, False, (0.65, 0.42, 0.30, 1.0)),
        ArenaObstacle("outer_pillar_1", "cylinder", (-1.1, 0.85, hz), (0.22, hz, 0.0), 0.0, True, (0.68, 0.78, 0.88, 1.0)),
        ArenaObstacle("outer_pillar_2", "cylinder", (-1.1, -0.85, hz), (0.22, hz, 0.0), 0.0, False, (0.72, 0.52, 0.34, 1.0)),
    ]
    deadend_arena = ArenaLayout(
        size_m=4.6,
        wall_height_m=0.50,
        obstacles=obstacles,
        spawn_xy=(-0.10, 0.0),
        spawn_yaw_rad=0.0,
    )
    showcase_cfg = cfg.model_copy(deep=True)
    showcase_cfg.arena.size_m = 4.6
    # Drive straight ahead inside Stage 2 on first pass so it enters the pocket cleanly if using heuristic,
    # or run the user's policy directly
    return record_hud_demo_video(
        showcase_cfg,
        policy_spec=policy_spec,
        out_video_path=out_video_path,
        title="STAGE 3 DEAD-END ESCAPE",
        seed=7,
        max_steps=95,
        fps=fps,
        custom_arena=deadend_arena,
    )


def run_benchmark_gauntlet(
    cfg: TivaBatConfig,
    policies: dict[str, str],
    out_plot_path: str | Path,
    *,
    levels: tuple[str, ...] = ("L1", "L2", "L3"),
    n_episodes: int = 5,
    seed: int = 300,
) -> tuple[Path, dict[str, dict[str, dict[str, Any]]]]:
    """Benchmark multiple policies across L1/L2/L3 arenas and plot a comparative dashboard."""
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for pname, pspec in policies.items():
        results[pname] = {}
        for lvl in levels:
            c = cfg.model_copy(deep=True)
            c.arena.level = lvl  # type: ignore[assignment]
            results[pname][lvl] = evaluate_policy(c, policy_spec=pspec, n_episodes=n_episodes, seed=seed)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=135)
    metric_specs = [
        ("mean_reward", "Mean Episode Reward (higher = better)", axes[0, 0]),
        ("mean_distance_m", "Mean Travel Distance (m)", axes[0, 1]),
        ("collision_rate", "Collision Rate (0.0 = safest)", axes[1, 0]),
        ("mean_stage3_entries", "Stage-3 Entries / Episode (lower = better)", axes[1, 1]),
    ]
    colors = ["#64748b", "#f59e0b", "#2563eb", "#10b981"]
    x = np.arange(len(levels))
    n_p = len(policies)
    bar_w = 0.72 / max(1, n_p)

    for key, title, ax in metric_specs:
        for idx, pname in enumerate(policies):
            vals = [results[pname][lvl][key] for lvl in levels]
            offset = (idx - (n_p - 1) / 2.0) * bar_w
            bars = ax.bar(x + offset, vals, width=bar_w * 0.92, label=pname, color=colors[idx % len(colors)], alpha=0.9)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() * 0.5,
                    b.get_height(),
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(levels)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("TivaBat Benchmark Gauntlet — Policy Comparison Across Curriculum Levels", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = Path(out_plot_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out, results


def plot_policy_brain_and_tivac_budget(
    cfg: TivaBatConfig,
    policy_spec: str,
    out_plot_path: str | Path,
) -> tuple[Path, dict[str, Any]]:
    """Visualize Stage-2 policy (throttle, steering) decision maps + Tiva C memory/compute budget."""
    policy_fn = load_policy_fn(policy_spec, cfg)
    angles = np.asarray(cfg.stages.stage2_scan_angles_deg, dtype=np.float64)
    n_slots = len(angles)
    k_hist = cfg.observation.action_history_len
    max_r = cfg.observation.obs_max_range_m

    grid_vals = np.linspace(0.20, 2.20, 25)
    steer_map = np.zeros((len(grid_vals), len(grid_vals)), dtype=np.float64)
    throt_map = np.zeros((len(grid_vals), len(grid_vals)), dtype=np.float64)

    for i, d_left in enumerate(grid_vals):
        for j, d_right in enumerate(grid_vals):
            obs: list[float] = []
            for ang in angles:
                if ang < -5.0:
                    d = d_right
                elif ang > 5.0:
                    d = d_left
                else:
                    d = 0.65  # Obstacle ahead inside Stage 2!
                obs.extend([min(d / max_r, 1.0), 0.05])
            # Action history (cruising forward)
            for _ in range(k_hist):
                obs.extend([0.5, 0.0])
            obs.extend([0.0, 0.65 / max_r, 1.0])  # servo=0, last_dist=0.65, Stage 2 active
            raw_act = policy_fn(np.asarray(obs, dtype=np.float32))
            throt, steer = cfg.stages.stage2_min_speed + 0.5 * (float(raw_act[0]) + 1.0) * (
                cfg.stages.stage2_max_speed - cfg.stages.stage2_min_speed
            ), float(raw_act[1]) * cfg.stages.stage2_max_steering
            throt_map[i, j] = throt
            steer_map[i, j] = steer

    # Compute exact Tiva C deployment budget for the configured MLP architecture
    obs_dim = 2 * n_slots + 2 * k_hist + 3
    act_dim = 2
    dims = [obs_dim, *cfg.training.policy_hidden_sizes, act_dim]
    total_params = sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))
    macs = sum(dims[i] * dims[i + 1] for i in range(len(dims) - 1))
    flash_fp32_kb = (total_params * 4) / 1024.0
    flash_int8_kb = total_params / 1024.0
    sram_buf_bytes = 2 * max(dims) * 4  # Double-buffered float32 activations
    # Cortex-M4F @ 80 MHz (~1.5 cycles/MAC + tanh overhead ~25 cycles/neuron)
    est_infer_ms = ((macs * 2.0) + (sum(cfg.training.policy_hidden_sizes) * 30.0)) / 80_000.0

    budget = {
        "architecture": " -> ".join(map(str, dims)),
        "total_params": total_params,
        "flash_fp32_kb": round(flash_fp32_kb, 2),
        "flash_int8_kb": round(flash_int8_kb, 2),
        "sram_activations_bytes": sram_buf_bytes,
        "est_tm4c123g_inference_ms": round(est_infer_ms, 3),
        "tm4c123g_flash_pct_fp32": round(100.0 * flash_fp32_kb / 256.0, 2),
        "tm4c123g_sram_pct": round(100.0 * sram_buf_bytes / 32768.0, 2),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=135)
    extent = [grid_vals[0], grid_vals[-1], grid_vals[0], grid_vals[-1]]

    im0 = axes[0].imshow(steer_map, origin="lower", extent=extent, cmap="RdBu", vmin=-1.0, vmax=1.0, aspect="auto")
    axes[0].plot([0.2, 2.2], [0.2, 2.2], "k--", alpha=0.5, lw=1.2)
    axes[0].set_title("Stage-2 Steering Decision (+Left Blue / -Right Red)")
    axes[0].set_xlabel("Right-Side Ultrasonic Clearance (m)")
    axes[0].set_ylabel("Left-Side Ultrasonic Clearance (m)")
    fig.colorbar(im0, ax=axes[0], label="Steering Command")

    im1 = axes[1].imshow(throt_map, origin="lower", extent=extent, cmap="viridis", vmin=0.0, vmax=cfg.stages.stage2_max_speed, aspect="auto")
    axes[1].set_title("Stage-2 Throttle Decision (Front Obstacle at 0.65m)")
    axes[1].set_xlabel("Right-Side Ultrasonic Clearance (m)")
    axes[1].set_ylabel("Left-Side Ultrasonic Clearance (m)")
    fig.colorbar(im1, ax=axes[1], label="Throttle Command")

    fig.suptitle(
        f"Policy Brain ({Path(policy_spec).name}) | Tiva C TM4C123G MLP {budget['architecture']}: "
        f"{total_params:,} params ({flash_fp32_kb:.1f} KB Flash, {sram_buf_bytes} B SRAM, ~{est_infer_ms:.2f} ms)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    out = Path(out_plot_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out, budget


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate full TivaBat visual demo suite (HUD videos, showdown, gauntlet, brain map).")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--policy", type=str, default="heuristic", help="'heuristic', 'random', or SB3 .zip path")
    parser.add_argument("--out-dir", type=str, default="runs/demo")
    parser.add_argument("--level", type=str, choices=["L1", "L2", "L3"], default="L2")
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--episodes", type=int, default=3, help="Episodes per level for gauntlet benchmark")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = TivaBatConfig.from_yaml(args.config)
    cfg.arena.level = args.level  # type: ignore[assignment]

    print("[1/4] Recording multi-cam HUD demo video...")
    v_hud, hud_info = record_hud_demo_video(cfg, args.policy, out_dir / "demo_hud.mp4", seed=args.seed, max_steps=180)
    print(f"  -> {v_hud} (dist={hud_info['total_distance_m']:.2f}m, S3={hud_info['stage3_entries']}, crash={hud_info['collided']})")

    print("[2/4] Recording side-by-side showdown video...")
    baseline = "random" if args.policy == "heuristic" else "heuristic"
    v_sbs, l_info, r_info = record_side_by_side_showdown(
        cfg,
        left_policy=baseline,
        right_policy=args.policy,
        out_video_path=out_dir / "demo_showdown.mp4",
        left_title=baseline.upper(),
        right_title="HEURISTIC" if args.policy == "heuristic" else "TRAINED RL",
        seed=args.seed,
        max_steps=160,
    )
    print(f"  -> {v_sbs} (left dist={l_info['total_distance_m']:.2f}m vs right dist={r_info['total_distance_m']:.2f}m)")

    print("[3/4] Recording Stage-3 Static-Wise Bat dead-end escape showcase...")
    v_s3, s3_info = record_stage3_deadend_showcase(cfg, out_dir / "demo_stage3_deadend.mp4", policy_spec=args.policy)
    print(f"  -> {v_s3} (S3 triggers={s3_info['stage3_entries']}, crash={s3_info['collided']})")

    print("[4/4] Running L1/L2/L3 gauntlet & policy brain inspection...")
    p_gauntlet, _ = run_benchmark_gauntlet(
        cfg,
        policies={"Random": "random", "Heuristic": "heuristic"} if args.policy == "heuristic" else {"Random": "random", "Heuristic": "heuristic", "Trained RL": args.policy},
        out_plot_path=out_dir / "demo_gauntlet.png",
        n_episodes=args.episodes,
    )
    p_brain, budget = plot_policy_brain_and_tivac_budget(cfg, args.policy, out_dir / "demo_policy_brain.png")
    print(f"  -> {p_gauntlet}")
    print(f"  -> {p_brain} | Tiva C budget: {budget}")


if __name__ == "__main__":
    main()
