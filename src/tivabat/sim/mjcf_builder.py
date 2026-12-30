"""Procedural MuJoCo MJCF builder for the 4WD TivaBat robot and 3D arenas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal
import xml.etree.ElementTree as ET

from tivabat.config import TivaBatConfig


@dataclass
class ArenaObstacle:
    """Single static geometry primitive inside the 3D arena."""

    name: str
    kind: Literal["box", "cylinder"]
    pos_xyz: tuple[float, float, float]
    # For box: half-sizes (hx, hy, hz). For cylinder: (radius, half_height, 0.0).
    size: tuple[float, float, float]
    yaw_rad: float = 0.0
    specular: bool = False
    rgba: tuple[float, float, float, float] = (0.55, 0.58, 0.62, 1.0)


@dataclass
class ArenaLayout:
    """Complete procedural arena description passed to the MJCF builder."""

    size_m: float
    wall_height_m: float
    obstacles: list[ArenaObstacle] = field(default_factory=list)
    spawn_xy: tuple[float, float] = (0.0, 0.0)
    spawn_yaw_rad: float = 0.0
    wall_specular_flags: dict[str, bool] = field(default_factory=dict)


@dataclass
class BuiltModelMetadata:
    """Metadata mapping MuJoCo geom names to acoustic/collision properties."""

    obstacle_geom_names: set[str]
    specular_geom_names: set[str]
    robot_geom_names: set[str]
    wheel_geom_names: set[str]


def _fmt(vals: tuple[float, ...]) -> str:
    return " ".join(f"{v:.5f}" for v in vals)


def _quat_from_yaw(yaw_rad: float) -> tuple[float, float, float, float]:
    import math

    half = 0.5 * yaw_rad
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def build_mjcf(
    cfg: TivaBatConfig,
    arena: ArenaLayout,
    *,
    chassis_mass_override: float | None = None,
    wheel_friction_override: float | None = None,
) -> tuple[str, BuiltModelMetadata]:
    """Generate a MuJoCo MJCF XML string and geom metadata for the 4WD robot + arena."""
    c = cfg.chassis
    s = cfg.servo

    mass = c.mass_kg if chassis_mass_override is None else chassis_mass_override
    mu_slide = c.wheel_sliding_friction if wheel_friction_override is None else wheel_friction_override

    root = ET.Element("mujoco", model="tivabat")

    # Compiler & simulation options
    ET.SubElement(root, "compiler", angle="radian", coordinate="local", inertiafromgeom="true")
    ET.SubElement(
        root,
        "option",
        timestep=f"{cfg.sim.physics_dt:.5f}",
        gravity="0 0 -9.81",
        integrator="implicitfast",
        cone="elliptic",
        impratio="5",
    )

    # Visual quality
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.7 0.7 0.7", ambient="0.35 0.35 0.35", specular="0.15 0.15 0.15")
    ET.SubElement(visual, "rgba", haze="0.15 0.25 0.35 1")
    ET.SubElement(visual, "global", offwidth=str(cfg.sim.render_width), offheight=str(cfg.sim.render_height))

    # Assets (floor checker texture + materials)
    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="grid_tex",
        type="2d",
        builtin="checker",
        rgb1="0.88 0.90 0.92",
        rgb2="0.78 0.81 0.85",
        width="512",
        height="512",
        mark="edge",
        markrgb="0.6 0.65 0.7",
    )
    ET.SubElement(
        asset,
        "material",
        name="floor_mat",
        texture="grid_tex",
        texrepeat="12 12",
        texuniform="true",
        reflectance="0.08",
    )
    ET.SubElement(asset, "material", name="chassis_mat", rgba="0.14 0.36 0.68 1.0", specular="0.3", shininess="0.4")
    ET.SubElement(asset, "material", name="wheel_mat", rgba="0.16 0.17 0.20 1.0", specular="0.15")
    ET.SubElement(asset, "material", name="rim_mat", rgba="0.98 0.78 0.10 1.0", specular="0.3")
    ET.SubElement(asset, "material", name="tread_mark_mat", rgba="0.95 0.95 0.98 1.0")
    ET.SubElement(asset, "material", name="servo_mat", rgba="0.06 0.42 0.88 1.0", specular="0.35")
    ET.SubElement(asset, "material", name="sensor_mat", rgba="0.92 0.95 0.98 1.0", specular="0.85", shininess="0.8")
    ET.SubElement(asset, "material", name="pointer_mat", rgba="1.0 0.45 0.05 1.0", specular="0.4")
    ET.SubElement(asset, "material", name="board_mat", rgba="0.78 0.12 0.14 1.0")  # Tiva C red PCB!

    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 5.0", dir="0 0 -1", directional="true", castshadow="false")

    # Overview & tracking cameras
    ET.SubElement(
        world,
        "camera",
        name="top_down",
        pos=f"0 0 {arena.size_m * 1.15:.2f}",
        xyaxes="1 0 0 0 1 0",
        fovy="55",
    )
    ET.SubElement(
        world,
        "camera",
        name="iso_overview",
        pos=f"{-arena.size_m * 0.75:.2f} {-arena.size_m * 0.75:.2f} {arena.size_m * 0.75:.2f}",
        xyaxes="0.707 -0.707 0 0.408 0.408 0.816",
        fovy="52",
    )

    # Floor plane (group 2: collides physically, excluded from ultrasonic obstacle raycasts)
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        group="2",
        pos="0 0 0",
        size=f"{arena.size_m * 0.75:.2f} {arena.size_m * 0.75:.2f} 0.05",
        material="floor_mat",
        friction=f"{mu_slide:.4f} {c.wheel_torsional_friction:.5f} {c.wheel_rolling_friction:.5f}",
        condim="4",
    )

    obstacle_geoms: set[str] = set()
    specular_geoms: set[str] = set()

    # Outer arena walls
    half = arena.size_m * 0.5
    wall_t = 0.08
    wall_hz = arena.wall_height_m * 0.5
    wall_defs = [
        ("wall_north", (0.0, half + wall_t, wall_hz), (half + 2 * wall_t, wall_t, wall_hz)),
        ("wall_south", (0.0, -(half + wall_t), wall_hz), (half + 2 * wall_t, wall_t, wall_hz)),
        ("wall_east", (half + wall_t, 0.0, wall_hz), (wall_t, half, wall_hz)),
        ("wall_west", (-(half + wall_t), 0.0, wall_hz), (wall_t, half, wall_hz)),
    ]
    for wname, wpos, wsize in wall_defs:
        is_spec = arena.wall_specular_flags.get(wname, False)
        rgba = (0.76, 0.82, 0.90, 1.0) if is_spec else (0.42, 0.45, 0.50, 1.0)
        ET.SubElement(
            world,
            "geom",
            name=wname,
            type="box",
            pos=_fmt(wpos),
            size=_fmt(wsize),
            rgba=_fmt(rgba),
            friction="0.5 0.005 0.0001",
        )
        obstacle_geoms.add(wname)
        if is_spec:
            specular_geoms.add(wname)

    # Procedural interior obstacles
    for obs in arena.obstacles:
        attrib = {
            "name": obs.name,
            "type": obs.kind,
            "pos": _fmt(obs.pos_xyz),
            "quat": _fmt(_quat_from_yaw(obs.yaw_rad)),
            "rgba": _fmt(obs.rgba),
            "friction": "0.5 0.005 0.0001",
        }
        if obs.kind == "box":
            attrib["size"] = _fmt(obs.size)
        else:
            attrib["size"] = f"{obs.size[0]:.5f} {obs.size[1]:.5f}"
        ET.SubElement(world, "geom", **attrib)
        obstacle_geoms.add(obs.name)
        if obs.specular:
            specular_geoms.add(obs.name)

    # ---------------- 4WD Robot ----------------
    # Chassis center Z sits at clearance + height/2
    chassis_z = c.chassis_clearance_m + c.height_m * 0.5
    spawn_q = _quat_from_yaw(arena.spawn_yaw_rad)
    robot_body = ET.SubElement(
        world,
        "body",
        name="robot_base",
        pos=f"{arena.spawn_xy[0]:.5f} {arena.spawn_xy[1]:.5f} {chassis_z:.5f}",
        quat=_fmt(spawn_q),
    )
    ET.SubElement(robot_body, "freejoint", name="robot_root")

    # Chase camera attached to robot (closer rear-top framing showing spinning wheels & sweeping HC-SR04 turret)
    ET.SubElement(
        robot_body,
        "camera",
        name="chase_cam",
        pos="-0.46 0.0 0.36",
        xyaxes="0 -1 0 0.441 0 0.897",
        fovy="54",
    )

    robot_geoms: set[str] = set()
    wheel_geoms: set[str] = set()

    # Main chassis collision box (group 1: robot body, excluded from ultrasonic raycasts)
    ET.SubElement(
        robot_body,
        "geom",
        name="chassis_geom",
        type="box",
        group="1",
        pos=_fmt(c.com_offset_xyz),
        size=_fmt((c.length_m * 0.5, c.width_m * 0.5, c.height_m * 0.5)),
        mass=f"{mass:.5f}",
        material="chassis_mat",
        friction="0.3 0.005 0.0001",
    )
    robot_geoms.add("chassis_geom")

    # Visual Tiva C LaunchPad board on top (no collision, zero mass impact via tiny density)
    ET.SubElement(
        robot_body,
        "geom",
        name="tivac_pcb_vis",
        type="box",
        group="1",
        pos=f"-0.02 0.0 {c.height_m * 0.5 + 0.006:.5f}",
        size="0.045 0.028 0.005",
        material="board_mat",
        contype="0",
        conaffinity="0",
        mass="0.001",
    )

    # 4 Wheels: [FL, RL, FR, RR]
    # Wheel Z in robot_base local frame = wheel_radius - chassis_z
    wheel_z_local = c.wheel_radius_m - chassis_z
    half_wb = c.wheelbase_m * 0.5
    half_tw = c.track_width_m * 0.5
    wheel_specs = [
        ("wheel_fl", half_wb, half_tw),
        ("wheel_rl", -half_wb, half_tw),
        ("wheel_fr", half_wb, -half_tw),
        ("wheel_rr", -half_wb, -half_tw),
    ]
    for wname, wx, wy in wheel_specs:
        wb = ET.SubElement(robot_body, "body", name=f"{wname}_body", pos=f"{wx:.5f} {wy:.5f} {wheel_z_local:.5f}")
        ET.SubElement(
            wb,
            "joint",
            name=f"{wname}_joint",
            type="hinge",
            axis="0 1 0",
            armature="0.0012",
            damping=f"{c.wheel_joint_damping:.6f}",
        )
        # Cylinder axis in MuJoCo is local Z; rotate +90 deg around X so cylinder axis aligns with Y
        ET.SubElement(
            wb,
            "geom",
            name=f"{wname}_geom",
            type="cylinder",
            group="1",
            size=f"{c.wheel_radius_m:.5f} {c.wheel_width_m * 0.5:.5f}",
            quat="0.7071068 0.7071068 0 0",
            mass=f"{c.wheel_mass_kg:.5f}",
            material="wheel_mat",
            friction=f"{mu_slide:.4f} {c.wheel_torsional_friction:.5f} {c.wheel_rolling_friction:.5f}",
            condim="4",
        )
        # High-contrast cross spokes & tread markers so wheel rotation and slip are unmistakable in videos
        ET.SubElement(
            wb,
            "geom",
            name=f"{wname}_rim_vis_a",
            type="box",
            group="1",
            pos="0 0 0",
            size=f"{c.wheel_radius_m * 1.01:.5f} {c.wheel_width_m * 0.55:.5f} {c.wheel_radius_m * 0.16:.5f}",
            material="rim_mat",
            contype="0",
            conaffinity="0",
            mass="0.0004",
        )
        ET.SubElement(
            wb,
            "geom",
            name=f"{wname}_rim_vis_b",
            type="box",
            group="1",
            pos="0 0 0",
            size=f"{c.wheel_radius_m * 0.16:.5f} {c.wheel_width_m * 0.55:.5f} {c.wheel_radius_m * 1.01:.5f}",
            material="tread_mark_mat",
            contype="0",
            conaffinity="0",
            mass="0.0004",
        )
        robot_geoms.add(f"{wname}_geom")
        wheel_geoms.add(f"{wname}_geom")

    # Servo + Ultrasonic turret (mounted on chassis)
    servo_body = ET.SubElement(
        robot_body,
        "body",
        name="servo_head",
        pos=_fmt(s.mount_pos_xyz),
    )
    ET.SubElement(
        servo_body,
        "joint",
        name="servo_yaw",
        type="hinge",
        axis="0 0 1",
        limited="true",
        range=f"{s.min_angle_deg * 3.14159265 / 180.0:.5f} {s.max_angle_deg * 3.14159265 / 180.0:.5f}",
        damping="0.002",
    )
    # Servo pedestal, recognizable blue HC-SR04 PCB, twin chrome transducers & top heading arrow (group 1)
    ET.SubElement(
        servo_body,
        "geom",
        name="servo_pedestal_vis",
        type="cylinder",
        group="1",
        pos="0.0 0.0 -0.018",
        size="0.014 0.018",
        material="wheel_mat",
        contype="0",
        conaffinity="0",
        mass="0.008",
    )
    ET.SubElement(
        servo_body,
        "geom",
        name="servo_bracket_vis",
        type="box",
        group="1",
        pos="0.004 0.0 0.006",
        size="0.008 0.032 0.016",
        material="servo_mat",
        contype="0",
        conaffinity="0",
        mass="0.012",
    )
    ET.SubElement(
        servo_body,
        "geom",
        name="ultrasonic_left_eye",
        type="cylinder",
        group="1",
        pos="0.018 0.016 0.006",
        quat="0.7071068 0 0.7071068 0",
        size="0.011 0.009",
        material="sensor_mat",
        contype="0",
        conaffinity="0",
        mass="0.003",
    )
    ET.SubElement(
        servo_body,
        "geom",
        name="ultrasonic_right_eye",
        type="cylinder",
        group="1",
        pos="0.018 -0.016 0.006",
        quat="0.7071068 0 0.7071068 0",
        size="0.011 0.009",
        material="sensor_mat",
        contype="0",
        conaffinity="0",
        mass="0.003",
    )
    # High-visibility orange heading bar on top of turret so sweep direction is obvious from rear/top views
    ET.SubElement(
        servo_body,
        "geom",
        name="servo_heading_pointer",
        type="box",
        group="1",
        pos="0.022 0.0 0.026",
        size="0.026 0.005 0.004",
        material="pointer_mat",
        contype="0",
        conaffinity="0",
        mass="0.001",
    )
    # Site marking the exact acoustic emission origin (+X along servo heading)
    ET.SubElement(
        servo_body,
        "site",
        name="ultrasonic_origin",
        pos="0.028 0.0 0.006",
        size="0.005",
        rgba="0.1 0.95 0.25 0.95",
    )

    # Actuators: 4 independent torque motors + 1 servo visual tracker
    actuator = ET.SubElement(root, "actuator")
    for wname in ("wheel_fl", "wheel_rl", "wheel_fr", "wheel_rr"):
        ET.SubElement(
            actuator,
            "motor",
            name=f"act_{wname}",
            joint=f"{wname}_joint",
            gear="1.0",
            ctrllimited="true",
            ctrlrange="-2.0 2.0",
        )
    ET.SubElement(
        actuator,
        "position",
        name="act_servo_yaw",
        joint="servo_yaw",
        kp="1.5",
        kv="0.08",
        ctrllimited="true",
        ctrlrange=f"{s.min_angle_deg * 3.14159265 / 180.0:.5f} {s.max_angle_deg * 3.14159265 / 180.0:.5f}",
    )

    xml_str = ET.tostring(root, encoding="unicode")
    meta = BuiltModelMetadata(
        obstacle_geom_names=obstacle_geoms,
        specular_geom_names=specular_geoms,
        robot_geom_names=robot_geoms,
        wheel_geom_names=wheel_geoms,
    )
    return xml_str, meta
