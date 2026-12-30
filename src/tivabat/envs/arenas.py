"""Procedural 3D arena generator with L1/L2/L3 curriculum difficulty levels."""

from __future__ import annotations

import math
import numpy as np

from tivabat.config import ArenaConfig
from tivabat.sim.mjcf_builder import ArenaLayout, ArenaObstacle


def _obstacle_footprint_radius(obs: ArenaObstacle) -> float:
    if obs.kind == "cylinder":
        return obs.size[0]
    return math.hypot(obs.size[0], obs.size[1])


def _point_to_box_dist_2d(px: float, py: float, obs: ArenaObstacle) -> float:
    """Exact 2D Euclidean distance from point (px, py) to an oriented 2D rectangle."""
    dx = px - obs.pos_xyz[0]
    dy = py - obs.pos_xyz[1]
    c = math.cos(-obs.yaw_rad)
    s = math.sin(-obs.yaw_rad)
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    qx = max(abs(lx) - obs.size[0], 0.0)
    qy = max(abs(ly) - obs.size[1], 0.0)
    return math.hypot(qx, qy)


def _point_clearance(px: float, py: float, size_m: float, obstacles: list[ArenaObstacle]) -> float:
    """Minimum 2D distance from point (px, py) to outer walls and all obstacles."""
    half = size_m * 0.5
    wall_clear = min(half - abs(px), half - abs(py))
    best = wall_clear
    for obs in obstacles:
        if obs.kind == "cylinder":
            d = math.hypot(px - obs.pos_xyz[0], py - obs.pos_xyz[1]) - obs.size[0]
        else:
            d = _point_to_box_dist_2d(px, py, obs)
        if d < best:
            best = d
    return best


def _sample_spawn(
    size_m: float,
    obstacles: list[ArenaObstacle],
    min_clearance: float,
    rng: np.random.Generator,
) -> tuple[tuple[float, float], float]:
    half = size_m * 0.5 - min_clearance
    best_xy = (0.0, 0.0)
    best_clear = -1e9
    for _ in range(120):
        px = float(rng.uniform(-half, half))
        py = float(rng.uniform(-half, half))
        clr = _point_clearance(px, py, size_m, obstacles)
        if clr >= min_clearance:
            return (px, py), float(rng.uniform(-math.pi, math.pi))
        if clr > best_clear:
            best_clear = clr
            best_xy = (px, py)
    return best_xy, float(rng.uniform(-math.pi, math.pi))


def _obs_color(specular: bool, kind: str) -> tuple[float, float, float, float]:
    if specular:
        # Cool glossy slate-blue tint marks acoustically smooth specular surfaces
        return (0.68, 0.78, 0.88, 1.0)
    if kind == "cylinder":
        return (0.72, 0.52, 0.34, 1.0)
    return (0.58, 0.44, 0.36, 1.0)


def _generate_l1(cfg: ArenaConfig, rng: np.random.Generator) -> list[ArenaObstacle]:
    """Level 1: Open room with spaced boxes and cylindrical pillars."""
    obstacles: list[ArenaObstacle] = []
    half = cfg.size_m * 0.5
    hz = cfg.wall_height_m * 0.5
    target_count = max(3, int(round(7 * cfg.obstacle_density)))

    for i in range(target_count):
        for _ in range(40):
            is_cyl = bool(rng.random() < 0.45)
            specular = bool(rng.random() < cfg.specular_wall_fraction)
            if is_cyl:
                r = float(rng.uniform(0.14, 0.32))
                size = (r, hz, 0.0)
                yaw = 0.0
                kind = "cylinder"
            else:
                hx = float(rng.uniform(0.16, 0.42))
                hy = float(rng.uniform(0.16, 0.42))
                size = (hx, hy, hz)
                yaw = float(rng.uniform(-math.pi, math.pi))
                kind = "box"

            margin = 0.75
            px = float(rng.uniform(-(half - margin), half - margin))
            py = float(rng.uniform(-(half - margin), half - margin))
            cand = ArenaObstacle(
                name=f"obs_l1_{i}",
                kind=kind,  # type: ignore[arg-type]
                pos_xyz=(px, py, hz),
                size=size,
                yaw_rad=yaw,
                specular=specular,
                rgba=_obs_color(specular, kind),
            )
            rad = _obstacle_footprint_radius(cand)
            if all(
                math.hypot(px - o.pos_xyz[0], py - o.pos_xyz[1]) > (rad + _obstacle_footprint_radius(o) + 0.65)
                for o in obstacles
            ):
                obstacles.append(cand)
                break
    return obstacles


def _generate_l2(cfg: ArenaConfig, rng: np.random.Generator) -> list[ArenaObstacle]:
    """Level 2: Interior partition walls forming corridors, L/T-junctions, and doorways."""
    obstacles: list[ArenaObstacle] = []
    half = cfg.size_m * 0.5
    hz = cfg.wall_height_m * 0.5
    wall_t = 0.07

    # Create 2 orthogonal partition lines with wide doorways (0.95m - 1.25m)
    split_x = float(rng.uniform(-0.8, 0.8))
    split_y = float(rng.uniform(-0.8, 0.8))
    door_w = float(rng.uniform(0.95, 1.25))

    # Vertical partition along split_x with a doorway gap
    gap_y = float(rng.uniform(-half + 1.1, half - 1.1))
    seg1_len = (gap_y - door_w * 0.5) - (-half)
    if seg1_len > 0.35:
        spec = bool(rng.random() < cfg.specular_wall_fraction)
        obstacles.append(
            ArenaObstacle(
                name="part_v_south",
                kind="box",
                pos_xyz=(split_x, -half + seg1_len * 0.5, hz),
                size=(wall_t, seg1_len * 0.5, hz),
                specular=spec,
                rgba=_obs_color(spec, "box"),
            )
        )
    seg2_len = half - (gap_y + door_w * 0.5)
    if seg2_len > 0.35:
        spec = bool(rng.random() < cfg.specular_wall_fraction)
        obstacles.append(
            ArenaObstacle(
                name="part_v_north",
                kind="box",
                pos_xyz=(split_x, half - seg2_len * 0.5, hz),
                size=(wall_t, seg2_len * 0.5, hz),
                specular=spec,
                rgba=_obs_color(spec, "box"),
            )
        )

    # Horizontal partition extending to one side (creates T-junction / L-corridor)
    side = 1.0 if rng.random() < 0.5 else -1.0
    x_start = split_x
    x_end = side * half
    span = abs(x_end - x_start)
    gap_x = float(rng.uniform(min(x_start, x_end) + 0.6, max(x_start, x_end) - 0.6))
    for seg_idx, (a, b) in enumerate([(min(x_start, x_end), gap_x - door_w * 0.5), (gap_x + door_w * 0.5, max(x_start, x_end))]):
        if b - a > 0.35 and span > 1.2:
            spec = bool(rng.random() < cfg.specular_wall_fraction)
            obstacles.append(
                ArenaObstacle(
                    name=f"part_h_{seg_idx}",
                    kind="box",
                    pos_xyz=((a + b) * 0.5, split_y, hz),
                    size=((b - a) * 0.5, wall_t, hz),
                    specular=spec,
                    rgba=_obs_color(spec, "box"),
                )
            )

    # Add a few corridor obstacles / pillars
    extra_count = max(2, int(round(4 * cfg.obstacle_density)))
    for i in range(extra_count):
        for _ in range(40):
            px = float(rng.uniform(-(half - 0.65), half - 0.65))
            py = float(rng.uniform(-(half - 0.65), half - 0.65))
            r = float(rng.uniform(0.14, 0.24))
            if _point_clearance(px, py, cfg.size_m, obstacles) > r + 0.60:
                spec = bool(rng.random() < cfg.specular_wall_fraction)
                obstacles.append(
                    ArenaObstacle(
                        name=f"obs_l2_{i}",
                        kind="cylinder",
                        pos_xyz=(px, py, hz),
                        size=(r, hz, 0.0),
                        specular=spec,
                        rgba=_obs_color(spec, "cylinder"),
                    )
                )
                break
    return obstacles


def _generate_l3(cfg: ArenaConfig, rng: np.random.Generator) -> list[ArenaObstacle]:
    """Level 3: Cluttered room with angled smooth walls, thin furniture legs, and a U-shaped dead-end."""
    obstacles: list[ArenaObstacle] = []
    half = cfg.size_m * 0.5
    hz = cfg.wall_height_m * 0.5
    wall_t = 0.06

    # 1. Angled smooth/specular walls (challenge ultrasonic specular reflection)
    n_angled = max(2, int(round(3 * cfg.obstacle_density)))
    for i in range(n_angled):
        for _ in range(40):
            px = float(rng.uniform(-(half - 1.1), half - 1.1))
            py = float(rng.uniform(-(half - 1.1), half - 1.1))
            length_h = float(rng.uniform(0.45, 0.85))
            yaw = float(rng.uniform(-math.pi, math.pi))
            if _point_clearance(px, py, cfg.size_m, obstacles) > length_h + 0.45:
                spec = bool(rng.random() < max(cfg.specular_wall_fraction, 0.65))
                obstacles.append(
                    ArenaObstacle(
                        name=f"angled_wall_{i}",
                        kind="box",
                        pos_xyz=(px, py, hz),
                        size=(length_h, wall_t, hz),
                        yaw_rad=yaw,
                        specular=spec,
                        rgba=_obs_color(spec, "box"),
                    )
                )
                break

    # 2. U-shaped dead-end pocket (tests Stage 2 avoidance & Stage 3 Static-Wise Bat recovery)
    for _ in range(35):
        ux = float(rng.uniform(-(half - 1.3), half - 1.3))
        uy = float(rng.uniform(-(half - 1.3), half - 1.3))
        if _point_clearance(ux, uy, cfg.size_m, obstacles) > 1.05:
            u_yaw = float(rng.uniform(-math.pi, math.pi))
            u_w = 0.48  # half-width of pocket (~0.96m wide)
            u_d = 0.42  # half-depth of pocket (~0.84m deep)
            c, s = math.cos(u_yaw), math.sin(u_yaw)

            def rot(lx: float, ly: float) -> tuple[float, float]:
                return ux + c * lx - s * ly, uy + s * lx + c * ly

            # Back wall + two side walls
            bx, by = rot(-u_d, 0.0)
            lx, ly = rot(0.0, u_w)
            rx, ry = rot(0.0, -u_w)
            spec = bool(rng.random() < cfg.specular_wall_fraction)
            col = _obs_color(spec, "box")
            obstacles.append(
                ArenaObstacle("deadend_back", "box", (bx, by, hz), (wall_t, u_w + wall_t, hz), u_yaw, spec, col)
            )
            obstacles.append(
                ArenaObstacle("deadend_left", "box", (lx, ly, hz), (u_d, wall_t, hz), u_yaw, spec, col)
            )
            obstacles.append(
                ArenaObstacle("deadend_right", "box", (rx, ry, hz), (u_d, wall_t, hz), u_yaw, spec, col)
            )
            break

    # 3. Furniture clusters (4 thin cylindrical legs like a chair/table)
    n_tables = max(2, int(round(3 * cfg.obstacle_density)))
    for t in range(n_tables):
        for _ in range(40):
            tx = float(rng.uniform(-(half - 0.9), half - 0.9))
            ty = float(rng.uniform(-(half - 0.9), half - 0.9))
            if _point_clearance(tx, ty, cfg.size_m, obstacles) > 0.72:
                leg_dx = float(rng.uniform(0.24, 0.36))
                leg_dy = float(rng.uniform(0.24, 0.36))
                leg_r = float(rng.uniform(0.032, 0.050))
                t_yaw = float(rng.uniform(-math.pi, math.pi))
                c, s = math.cos(t_yaw), math.sin(t_yaw)
                for k, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
                    lx = tx + c * (sx * leg_dx) - s * (sy * leg_dy)
                    ly = ty + s * (sx * leg_dx) + c * (sy * leg_dy)
                    obstacles.append(
                        ArenaObstacle(
                            name=f"table_{t}_leg_{k}",
                            kind="cylinder",
                            pos_xyz=(lx, ly, hz),
                            size=(leg_r, hz, 0.0),
                            specular=False,
                            rgba=(0.45, 0.30, 0.18, 1.0),
                        )
                    )
                break

    # 4. Additional scattered clutter boxes
    n_boxes = max(2, int(round(4 * cfg.obstacle_density)))
    for i in range(n_boxes):
        for _ in range(30):
            px = float(rng.uniform(-(half - 0.6), half - 0.6))
            py = float(rng.uniform(-(half - 0.6), half - 0.6))
            hx = float(rng.uniform(0.12, 0.24))
            hy = float(rng.uniform(0.12, 0.24))
            if _point_clearance(px, py, cfg.size_m, obstacles) > math.hypot(hx, hy) + 0.45:
                spec = bool(rng.random() < cfg.specular_wall_fraction)
                obstacles.append(
                    ArenaObstacle(
                        name=f"clutter_box_{i}",
                        kind="box",
                        pos_xyz=(px, py, hz),
                        size=(hx, hy, hz),
                        yaw_rad=float(rng.uniform(-math.pi, math.pi)),
                        specular=spec,
                        rgba=_obs_color(spec, "box"),
                    )
                )
                break

    return obstacles


def generate_arena(cfg: ArenaConfig, rng: np.random.Generator) -> ArenaLayout:
    """Generate a procedural 3D ArenaLayout for the requested curriculum level (L1, L2, L3)."""
    if cfg.level == "L1":
        obstacles = _generate_l1(cfg, rng)
    elif cfg.level == "L2":
        obstacles = _generate_l2(cfg, rng)
    else:
        obstacles = _generate_l3(cfg, rng)

    wall_specular = {
        w: bool(rng.random() < cfg.specular_wall_fraction)
        for w in ("wall_north", "wall_south", "wall_east", "wall_west")
    }
    spawn_xy, spawn_yaw = _sample_spawn(cfg.size_m, obstacles, cfg.min_spawn_clearance_m, rng)

    return ArenaLayout(
        size_m=cfg.size_m,
        wall_height_m=cfg.wall_height_m,
        obstacles=obstacles,
        spawn_xy=spawn_xy,
        spawn_yaw_rad=spawn_yaw,
        wall_specular_flags=wall_specular,
    )
