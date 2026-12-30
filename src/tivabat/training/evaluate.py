"""Evaluation runner, heuristic baseline, MP4 video recorder, and telemetry plotter."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable

import imageio.v2 as imageio
import matplotlib
import numpy as np

from tivabat.config import TivaBatConfig
from tivabat.envs.tivabat_env import EpisodeTelemetry, TivaBatEnv

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import Affine2D


def heuristic_stage2_policy(obs: np.ndarray, cfg: TivaBatConfig) -> np.ndarray:
    """Lightweight heuristic Stage-2 baseline (steers toward side with larger valid sweep clearance)."""
    angles = np.asarray(cfg.stages.stage2_scan_angles_deg, dtype=np.float64)
    n = len(angles)
    raw_dists = np.asarray(obs[0 : 2 * n : 2], dtype=np.float64)
    ages = np.asarray(obs[1 : 2 * n : 2], dtype=np.float64)
    # Treat unmeasured/stale slots as neutral (0.5) until actually scanned
    dists = np.where(ages >= 0.99, 0.5, raw_dists)

    right_mask = angles < -1e-3
    left_mask = angles > 1e-3
    center_mask = np.abs(angles) <= 1e-3

    right_clear = float(np.mean(dists[right_mask])) if np.any(right_mask) else 1.0
    left_clear = float(np.mean(dists[left_mask])) if np.any(left_mask) else 1.0
    center_clear = float(np.min(dists[center_mask])) if np.any(center_mask) else float(np.min(dists))

    # Positive steering = LEFT (+yaw), negative steering = RIGHT (-yaw)
    steering = float(np.clip(2.2 * (left_clear - right_clear), -1.0, 1.0))
    if abs(steering) < 0.15 and center_clear < 0.45:
        steering = -0.85  # Prefer right bias on tie
    throttle = float(np.clip(1.6 * center_clear - 0.3, -0.3, 0.85))
    return np.array([throttle, steering], dtype=np.float32)


def load_policy_fn(
    policy_spec: str,
    cfg: TivaBatConfig,
) -> Callable[[np.ndarray], np.ndarray]:
    """Load either 'heuristic', 'random', or a Stable-Baselines3 .zip model."""
    if policy_spec == "heuristic":
        return lambda obs: heuristic_stage2_policy(obs, cfg)
    if policy_spec == "random":
        rng = np.random.default_rng(cfg.training.seed)
        return lambda _obs: rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)

    from stable_baselines3 import PPO, SAC

    if cfg.training.algorithm == "ppo":
        # Small MLP PPO inference runs cleanly on CPU without GPU transfer overhead/warnings
        model = PPO.load(policy_spec, device="cpu")
    else:
        model = SAC.load(policy_spec, device="auto")
    return lambda obs: np.asarray(model.predict(obs, deterministic=True)[0], dtype=np.float32)


def save_telemetry_plot(
    telemetry: EpisodeTelemetry,
    cfg: TivaBatConfig,
    out_path: str | Path,
    *,
    algo_name: str | None = None,
) -> Path:
    """Render a 4-panel diagnostic telemetry figure (2D path + cone rays, distance, controls, battery)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    samples = telemetry.samples
    if not samples:
        raise ValueError("Cannot plot empty telemetry")
    stage2_name = f"Cautious Bat ({algo_name or cfg.training.algorithm.upper()})"

    t = np.array([s.sim_time for s in samples])
    xs = np.array([s.x for s in samples])
    ys = np.array([s.y for s in samples])
    stages = np.array([s.stage for s in samples])
    dists = np.array([s.distance_m for s in samples])
    true_dists = np.array([s.true_distance_m for s in samples])
    servo_deg = np.array([s.servo_angle_deg for s in samples])
    throttles = np.array([s.throttle for s in samples])
    steerings = np.array([s.steering for s in samples])
    bat_v = np.array([s.battery_voltage_v for s in samples])

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=130)
    stage_colors = {1: "#2563eb", 2: "#f59e0b", 3: "#dc2626"}

    # Panel 1: 2D top-down arena map + robot trajectory + sample ultrasonic cone rays
    ax = axes[0, 0]
    if telemetry.arena is not None:
        half = telemetry.arena.size_m * 0.5
        ax.set_xlim(-half - 0.15, half + 0.15)
        ax.set_ylim(-half - 0.15, half + 0.15)
        ax.add_patch(Rectangle((-half, -half), telemetry.arena.size_m, telemetry.arena.size_m, fill=False, ec="#334155", lw=2))
        for obs in telemetry.arena.obstacles:
            fc = "#94a3b8" if obs.specular else "#a16207"
            if obs.kind == "cylinder":
                ax.add_patch(Circle((obs.pos_xyz[0], obs.pos_xyz[1]), obs.size[0], fc=fc, ec="#1e293b", alpha=0.85))
            else:
                rect = Rectangle(
                    (-obs.size[0], -obs.size[1]),
                    2 * obs.size[0],
                    2 * obs.size[1],
                    fc=fc,
                    ec="#1e293b",
                    alpha=0.85,
                )
                tr = Affine2D().rotate(obs.yaw_rad).translate(obs.pos_xyz[0], obs.pos_xyz[1]) + ax.transData
                rect.set_transform(tr)
                ax.add_patch(rect)

    # Plot sparse ultrasonic cone rays from recorded pings
    ray_samples = [s for s in samples if s.ray_origin is not None and s.ray_dirs is not None and s.ray_distances is not None]
    stride = max(1, len(ray_samples) // 18)
    for rs in ray_samples[::stride]:
        assert rs.ray_origin is not None and rs.ray_dirs is not None and rs.ray_distances is not None
        ox, oy = rs.ray_origin[0], rs.ray_origin[1]
        for rdir, rdist in zip(rs.ray_dirs, rs.ray_distances):
            d_vis = min(float(rdist), 1.5)
            ax.plot([ox, ox + rdir[0] * d_vis], [oy, oy + rdir[1] * d_vis], color="#22c55e", alpha=0.14, lw=0.7)

    # Plot trajectory colored by active stage
    for i in range(len(xs) - 1):
        ax.plot(xs[i : i + 2], ys[i : i + 2], color=stage_colors.get(int(stages[i]), "#2563eb"), lw=2.2)
    ax.scatter([xs[0]], [ys[0]], color="#16a34a", s=65, zorder=5, label="Start")
    ax.scatter([xs[-1]], [ys[-1]], color="#111827", marker="X", s=70, zorder=5, label="End")
    ax.set_aspect("equal")
    ax.set_title(f"Trajectory: Blue=Bat in Flight | Amber={stage2_name} | Red=Static-Wise Bat", fontsize=9.5)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.25)

    # Panel 2: Measured vs true ultrasonic distance + stage thresholds
    ax = axes[0, 1]
    ax.plot(t, true_dists, color="#64748b", lw=1.1, alpha=0.7, label="True min dist")
    ax.plot(t, dists, color="#0f766e", lw=1.5, label="Measured HC-SR04")
    ax.axhline(cfg.stages.d_stage2_enter_m, color="#f59e0b", ls="--", lw=1.2, label=f"{stage2_name} enter")
    ax.axhline(cfg.stages.d_critical_m, color="#dc2626", ls="--", lw=1.2, label="Static-Wise Bat critical")
    ax.set_ylim(0.0, min(cfg.ultrasonic.max_range_m + 0.1, 3.0))
    ax.set_title("Ultrasonic Distance vs. Time")
    ax.set_xlabel("Sim Time (s)")
    ax.set_ylabel("Distance (m)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.25)

    # Panel 3: Control commands & servo angle
    ax = axes[1, 0]
    ax.plot(t, throttles, color="#2563eb", lw=1.4, label="Throttle")
    ax.plot(t, steerings, color="#9333ea", lw=1.4, label="Steering (+L/-R)")
    ax2 = ax.twinx()
    ax2.plot(t, servo_deg, color="#ea580c", lw=1.0, alpha=0.7, label="Servo (deg)")
    ax.set_ylim(-1.15, 1.15)
    ax2.set_ylim(-110, 110)
    ax.set_title("Commands & Servo Sweep Angle")
    ax.set_xlabel("Sim Time (s)")
    ax.set_ylabel("Normalized PWM Cmd")
    ax2.set_ylabel("Servo Angle (deg)", color="#ea580c")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.25)

    # Panel 4: Active stage & battery terminal voltage
    ax = axes[1, 1]
    ax.step(t, stages, where="post", color="#dc2626", lw=1.8, label="Active Bat Stage")
    ax.set_yticks([1, 2, 3])
    ax.set_yticklabels(["Bat in Flight", f"Cautious\n({algo_name or cfg.training.algorithm.upper()})", "Static-Wise\nBat"], fontsize=8)
    ax.set_ylim(0.6, 3.4)
    ax2 = ax.twinx()
    ax2.plot(t, bat_v, color="#0284c7", lw=1.3, alpha=0.85, label="Battery Voltage (V)")
    ax.set_title("Active Stage & Battery Sag")
    ax.set_xlabel("Sim Time (s)")
    ax.set_ylabel("Stage", color="#dc2626")
    ax2.set_ylabel("Battery Terminal (V)", color="#0284c7")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def evaluate_policy(
    cfg: TivaBatConfig,
    policy_spec: str = "heuristic",
    *,
    n_episodes: int = 5,
    seed: int = 123,
    video_path: str | Path | None = None,
    telemetry_plot_path: str | Path | None = None,
    metrics_json_path: str | Path | None = None,
    camera_name: str = "iso_overview",
) -> dict[str, Any]:
    """Run deterministic evaluation episodes, optionally saving MP4 video, telemetry chart & JSON metrics."""
    policy_fn = load_policy_fn(policy_spec, cfg)
    rewards, collisions, s3_entries, dists, speeds, s1_fracs = [], [], [], [], [], []

    for ep in range(n_episodes):
        record_this_video = (video_path is not None) and (ep == 0)
        record_this_telem = (telemetry_plot_path is not None) and (ep == 0)
        env = TivaBatEnv(
            cfg.model_copy(deep=True),
            render_mode="rgb_array" if record_this_video else None,
            camera_name=camera_name,
            record_telemetry=record_this_telem,
            record_video_frames=record_this_video,
        )
        try:
            obs, _ = env.reset(seed=seed + ep)
            done = False
            ep_rew = 0.0
            info: dict[str, Any] = {}
            while not done:
                action = policy_fn(obs)
                obs, rew, term, trunc, info = env.step(action)
                ep_rew += float(rew)
                done = term or trunc

            rewards.append(ep_rew)
            collisions.append(1.0 if info.get("collided", False) else 0.0)
            s3_entries.append(info.get("stage3_entries", 0))
            dists.append(info.get("total_distance_m", 0.0))
            speeds.append(info.get("avg_speed_mps", 0.0))
            s1_fracs.append(info.get("stage1_fraction", 0.0))

            if record_this_video and env.video_frames:
                vout = Path(video_path)  # type: ignore[arg-type]
                vout.parent.mkdir(parents=True, exist_ok=True)
                imageio.mimsave(str(vout), env.video_frames, fps=env.video_fps)

            if record_this_telem and env.telemetry.samples:
                algo_lbl = "Heuristic" if policy_spec == "heuristic" else ("Random" if policy_spec == "random" else cfg.training.algorithm.upper())
                save_telemetry_plot(env.telemetry, cfg, telemetry_plot_path, algo_name=algo_lbl)  # type: ignore[arg-type]
        finally:
            env.close()

    metrics: dict[str, Any] = {
        "policy": str(policy_spec),
        "arena_level": cfg.arena.level,
        "episodes": n_episodes,
        "mean_reward": float(np.mean(rewards)),
        "collision_rate": float(np.mean(collisions)),
        "mean_stage3_entries": float(np.mean(s3_entries)),
        "mean_distance_m": float(np.mean(dists)),
        "mean_speed_mps": float(np.mean(speeds)),
        "mean_stage1_fraction": float(np.mean(s1_fracs)),
    }
    if metrics_json_path is not None:
        mout = Path(metrics_json_path)
        mout.parent.mkdir(parents=True, exist_ok=True)
        mout.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a TivaBat policy and record video/telemetry.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--policy", type=str, default="heuristic", help="'heuristic', 'random', or SB3 .zip path")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--level", type=str, choices=["L1", "L2", "L3"], default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--video", type=str, default=None, help="Output MP4 path for episode 0")
    parser.add_argument("--plot", type=str, default=None, help="Output PNG path for episode 0 telemetry")
    parser.add_argument("--camera", type=str, default="iso_overview", choices=["iso_overview", "top_down", "chase_cam"])
    args = parser.parse_args()

    cfg = TivaBatConfig.from_yaml(args.config)
    if args.level is not None:
        cfg.arena.level = args.level  # type: ignore[assignment]

    metrics = evaluate_policy(
        cfg,
        policy_spec=args.policy,
        n_episodes=args.episodes,
        seed=args.seed,
        video_path=args.video,
        telemetry_plot_path=args.plot,
        camera_name=args.camera,
    )
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")


if __name__ == "__main__":
    main()
