"""Interactive local MuJoCo 3D viewer for watching the 4WD TivaBat robot and ultrasonic cone live."""

from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from tivabat.config import TivaBatConfig
from tivabat.envs.tivabat_env import TivaBatEnv
from tivabat.training.evaluate import load_policy_fn


def _draw_ultrasonic_rays(viewer: mujoco.viewer.Handle, env: TivaBatEnv) -> None:
    """Overlay the latest ultrasonic cone rays into the MuJoCo passive viewer."""
    reading = env._last_reading
    if reading is None:
        return
    scn = viewer.user_scn
    scn.ngeom = 0
    origin = reading.ray_origin
    for rdir, rdist in zip(reading.ray_dirs, reading.ray_distances):
        if scn.ngeom >= scn.maxgeom:
            break
        d_vis = min(float(rdist), 2.5)
        end = origin + rdir * d_vis
        rgba = np.array([0.95, 0.2, 0.2, 0.65], dtype=np.float32) if rdist < env.cfg.stages.d_stage2_enter_m else np.array([0.15, 0.9, 0.3, 0.45], dtype=np.float32)
        mujoco.mjv_connector(
            scn.geoms[scn.ngeom],
            mujoco.mjtGeom.mjGEOM_LINE,
            2.0,
            origin,
            end,
        )
        scn.geoms[scn.ngeom].rgba[:] = rgba
        scn.ngeom += 1


def run_interactive_viewer(
    cfg: TivaBatConfig,
    *,
    policy_spec: str = "heuristic",
    seed: int = 42,
    realtime_scale: float = 1.0,
) -> None:
    """Launch MuJoCo passive 3D viewer showing the robot navigating with live ultrasonic rays."""
    policy_fn = load_policy_fn(policy_spec, cfg)
    env = TivaBatEnv(cfg.model_copy(deep=True))
    obs, info = env.reset(seed=seed)
    assert env.model is not None and env.data is not None

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            t0 = time.perf_counter()
            sim_t0 = env._sim_time
            action = policy_fn(obs)
            obs, _rew, term, trunc, info = env.step(action)
            _draw_ultrasonic_rays(viewer, env)
            viewer.sync()

            # Pace approximately to wall-clock realtime
            sim_dt = max(0.0, env._sim_time - sim_t0)
            target_wall = sim_dt / max(realtime_scale, 0.1)
            elapsed = time.perf_counter() - t0
            if target_wall > elapsed:
                time.sleep(min(0.25, target_wall - elapsed))

            if term or trunc:
                print(
                    f"[Episode end] collided={info['collided']} stage3={info['stage3_entries']} "
                    f"dist={info['total_distance_m']:.2f}m speed={info['avg_speed_mps']:.2f}m/s"
                )
                break

    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 3D MuJoCo viewer for TivaBat.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--policy", type=str, default="heuristic", help="'heuristic', 'random', or SB3 .zip path")
    parser.add_argument("--level", type=str, choices=["L1", "L2", "L3"], default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (1.0 = realtime)")
    args = parser.parse_args()

    cfg = TivaBatConfig.from_yaml(args.config)
    if args.level is not None:
        cfg.arena.level = args.level  # type: ignore[assignment]

    run_interactive_viewer(cfg, policy_spec=args.policy, seed=args.seed, realtime_scale=args.speed)


if __name__ == "__main__":
    main()
