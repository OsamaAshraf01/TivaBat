"""High-fidelity HC-SR04 ultrasonic sensor model with multi-ray cone, specular reflection, blind zone & noise."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from tivabat.config import UltrasonicConfig


@dataclass
class UltrasonicReading:
    """Output of a single ultrasonic ping, plus optional ray diagnostics for visualization."""

    distance_m: float
    true_min_distance_m: float
    sim_time: float
    servo_angle_deg: float
    dropped_out: bool
    specular_dropouts: int
    ray_origin: np.ndarray  # shape (3,)
    ray_dirs: np.ndarray  # shape (N, 3)
    ray_distances: np.ndarray  # shape (N,)


class UltrasonicSensor:
    """Simulates an HC-SR04 acoustic rangefinder using MuJoCo multi-ray cone casting."""

    # Raycast only against geom group 0 (walls & interior obstacles); ignores robot (group 1) & floor (group 2)
    _RAY_GEOMGROUP = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)

    def __init__(self, cfg: UltrasonicConfig) -> None:
        self.cfg = cfg
        self._bias_m: float = cfg.distance_bias_m
        self._scale: float = cfg.distance_scale
        self._noise_std_m: float = cfg.noise_std_m
        self._specular_angle_deg: float = cfg.specular_angle_deg
        self._local_rays = self._build_cone_rays()

    def _build_cone_rays(self) -> np.ndarray:
        """Precompute unit ray directions in the sensor local frame (+X forward)."""
        dirs = [[1.0, 0.0, 0.0]]
        rings = self.cfg.cone_rings
        half_rad = math.radians(self.cfg.cone_half_angle_deg)
        if rings > 0 and half_rad > 1e-6:
            for r in range(1, rings + 1):
                theta = half_rad * (r / rings)
                cos_t = math.cos(theta)
                sin_t = math.sin(theta)
                n_az = self.cfg.rays_per_ring
                for k in range(n_az):
                    phi = (2.0 * math.pi * k) / n_az + (0.5 * r * math.pi / n_az)
                    dirs.append([cos_t, sin_t * math.cos(phi), sin_t * math.sin(phi)])
        arr = np.asarray(dirs, dtype=np.float64)
        arr /= np.linalg.norm(arr, axis=1, keepdims=True)
        return arr

    def reset(
        self,
        *,
        bias_m: float | None = None,
        scale: float | None = None,
        noise_std_m: float | None = None,
        specular_angle_deg: float | None = None,
    ) -> None:
        """Reset optional domain-randomized sensor calibration parameters."""
        self._bias_m = float(self.cfg.distance_bias_m if bias_m is None else bias_m)
        self._scale = float(self.cfg.distance_scale if scale is None else scale)
        self._noise_std_m = float(self.cfg.noise_std_m if noise_std_m is None else noise_std_m)
        self._specular_angle_deg = float(
            self.cfg.specular_angle_deg if specular_angle_deg is None else specular_angle_deg
        )

    @staticmethod
    def _surface_normal(
        model: mujoco.MjModel,
        data: mujoco.MjData,
        geom_id: int,
        hit_point: np.ndarray,
    ) -> np.ndarray:
        """Compute exact outward unit normal at `hit_point` for box or cylinder geoms."""
        gtype = model.geom_type[geom_id]
        gpos = data.geom_xpos[geom_id]
        gmat = data.geom_xmat[geom_id].reshape(3, 3)
        gsize = model.geom_size[geom_id]

        p_local = gmat.T @ (hit_point - gpos)

        if gtype == mujoco.mjtGeom.mjGEOM_BOX:
            ratios = np.abs(p_local) / np.maximum(gsize, 1e-6)
            axis = int(np.argmax(ratios))
            n_local = np.zeros(3, dtype=np.float64)
            n_local[axis] = 1.0 if p_local[axis] >= 0.0 else -1.0
            return gmat @ n_local

        if gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
            radius = max(float(gsize[0]), 1e-6)
            half_h = max(float(gsize[1]), 1e-6)
            radial = math.hypot(p_local[0], p_local[1])
            if abs(p_local[2]) / half_h > radial / radius:
                n_local = np.array([0.0, 0.0, 1.0 if p_local[2] >= 0.0 else -1.0], dtype=np.float64)
            elif radial > 1e-9:
                n_local = np.array([p_local[0] / radial, p_local[1] / radial, 0.0], dtype=np.float64)
            else:
                n_local = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            return gmat @ n_local

        # Fallback: plane or sphere
        if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
            norm = np.linalg.norm(p_local)
            n_local = p_local / max(norm, 1e-9)
            return gmat @ n_local

        return gmat @ np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def measure(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        site_id: int,
        specular_geom_ids: set[int],
        rng: np.random.Generator,
        sim_time: float,
        servo_angle_deg: float,
    ) -> UltrasonicReading:
        """Execute one ultrasonic ping from `site_id` and return the measured distance & ray diagnostics."""
        origin = data.site_xpos[site_id].copy()
        rot = data.site_xmat[site_id].reshape(3, 3)
        world_dirs = self._local_rays @ rot.T

        max_r = self.cfg.max_range_m
        min_r = self.cfg.min_range_m

        ray_dists = np.full(len(world_dirs), max_r, dtype=np.float64)
        true_min = max_r
        valid_echoes: list[float] = []
        specular_drops = 0

        geom_out = np.zeros(1, dtype=np.int32)

        for idx, rdir in enumerate(world_dirs):
            dist = mujoco.mj_ray(
                model,
                data,
                origin,
                rdir,
                self._RAY_GEOMGROUP,
                1,  # flg_static=1 (include static arena geoms)
                -1,  # bodyexclude=-1 (group mask already excludes robot)
                geom_out,
            )
            if dist < 0.0 or dist > max_r:
                continue

            ray_dists[idx] = dist
            if dist < true_min:
                true_min = float(dist)

            gid = int(geom_out[0])
            if self.cfg.enable_realistic_acoustics and gid in specular_geom_ids:
                hit_pt = origin + dist * rdir
                normal = self._surface_normal(model, data, gid, hit_pt)
                cos_inc = float(np.clip(-np.dot(rdir, normal), 0.0, 1.0))
                inc_deg = math.degrees(math.acos(cos_inc))
                if inc_deg > self._specular_angle_deg and rng.random() < self.cfg.specular_dropout_prob:
                    specular_drops += 1
                    continue

            valid_echoes.append(float(dist))

        dropped_out = False
        if not valid_echoes:
            measured = max_r
            dropped_out = true_min < max_r
        else:
            earliest = min(valid_echoes)
            if not self.cfg.enable_realistic_acoustics:
                measured = float(np.clip(earliest, min_r, max_r))
            else:
                if earliest < min_r:
                    measured = max_r if self.cfg.blind_zone_behavior == "max_range" else min_r
                    dropped_out = self.cfg.blind_zone_behavior == "max_range"
                elif rng.random() < self.cfg.random_dropout_prob:
                    measured = max_r
                    dropped_out = True
                else:
                    cal = earliest * self._scale + self._bias_m
                    sigma = self._noise_std_m + self.cfg.noise_proportional * earliest
                    noisy = cal + (rng.normal(0.0, sigma) if sigma > 0.0 else 0.0)
                    measured = float(np.clip(noisy, min_r, max_r))

        return UltrasonicReading(
            distance_m=measured,
            true_min_distance_m=true_min,
            sim_time=sim_time,
            servo_angle_deg=servo_angle_deg,
            dropped_out=dropped_out,
            specular_dropouts=specular_drops,
            ray_origin=origin,
            ray_dirs=world_dirs,
            ray_distances=ray_dists,
        )
