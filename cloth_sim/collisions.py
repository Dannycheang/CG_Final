"""Collision detection and projection response for ground plane, sphere, and rounded table."""

from __future__ import annotations

import numpy as np

from .config import SimulationConfig
from .mesh import ClothMesh


def _apply_contact_velocity(vel: np.ndarray, indices: np.ndarray, normals: np.ndarray, friction: float) -> None:
    """Zero inward normal velocity and apply Coulomb-like tangential friction damping."""
    v = vel[indices]
    vn = np.sum(v * normals, axis=1, keepdims=True)
    inward = (vn[:, 0] < 0.0)
    if np.any(inward):
        v_in = v[inward]
        n_in = normals[inward]
        vn_in = vn[inward]
        v_tan = v_in - vn_in * n_in
        v[inward] = (1.0 - float(friction)) * v_tan
        vel[indices] = v


def project_point_outside_obstacles(point: np.ndarray, config: SimulationConfig) -> np.ndarray:
    """Project a single 3D point (e.g. mouse-dragged particle anchor) outside all enabled obstacles."""
    pos = np.asarray(point, dtype=np.float64).copy()
    eps = float(config.cloth_thickness)

    if config.sphere.enabled:
        center = np.asarray(config.sphere.center, dtype=np.float64)
        r_eff = float(config.sphere.radius) + eps
        diff = pos - center
        dist = float(np.linalg.norm(diff))
        if dist < r_eff:
            normal = diff / dist if dist > 1e-9 else np.array([0.0, 1.0, 0.0])
            pos = center + r_eff * normal

    if config.table.enabled:
        center = np.asarray(config.table.center, dtype=np.float64)
        half_ext = np.asarray(config.table.half_extents, dtype=np.float64)
        r_shell = float(config.table.bevel_radius) + eps
        p = pos - center
        q = np.abs(p) - half_ext
        out_dist = float(np.linalg.norm(np.maximum(q, 0.0)))
        sdf = out_dist + float(min(np.max(q), 0.0)) - r_shell
        if sdf < 0.0:
            if out_dist > 1e-9:
                sgn = np.where(p >= 0.0, 1.0, -1.0)
                core_pt = sgn * np.minimum(np.abs(p), half_ext)
                n_s = (p - core_pt) / out_dist
                pos = center + core_pt + r_shell * n_s
            else:
                ax = int(np.argmax(q))
                sgn = 1.0 if p[ax] >= 0.0 else -1.0
                p[ax] = sgn * (half_ext[ax] + r_shell)
                pos = center + p

    if config.ground_enabled:
        y_min = float(config.ground_y) + eps
        if pos[1] < y_min:
            pos[1] = y_min

    return pos


def resolve_collisions(mesh: ClothMesh, config: SimulationConfig) -> None:
    """Project penetrating cloth particles outside enabled collision primitives."""
    free_mask = ~mesh.pinned
    eps = float(config.cloth_thickness)

    # 1. Sphere collision
    if config.sphere.enabled:
        center = np.asarray(config.sphere.center, dtype=np.float64)
        r_eff = float(config.sphere.radius) + eps
        diff = mesh.pos - center[None, :]
        dist = np.linalg.norm(diff, axis=1)
        hit = free_mask & (dist < r_eff)
        if np.any(hit):
            idx = np.flatnonzero(hit)
            d_hit = dist[idx]
            # Fallback upward normal if particle hits exact sphere center
            normals = np.where(
                d_hit[:, None] > 1e-9,
                diff[idx] / np.maximum(d_hit[:, None], 1e-9),
                np.array([[0.0, 1.0, 0.0]]),
            )
            mesh.pos[idx] = center[None, :] + r_eff * normals
            _apply_contact_velocity(mesh.vel, idx, normals, config.sphere.friction)

    # 2. Rounded-edge rectangular table collision (smooth SDF for table top, sides, and bevel edges)
    if config.table.enabled:
        center = np.asarray(config.table.center, dtype=np.float64)
        half_ext = np.asarray(config.table.half_extents, dtype=np.float64)
        r_shell = float(config.table.bevel_radius) + eps

        p = mesh.pos - center[None, :]
        abs_p = np.abs(p)
        q = abs_p - half_ext[None, :]

        # Signed distance to rounded box: ||max(q, 0)|| + min(max(q_x, q_y, q_z), 0) - r_shell
        q_pos = np.maximum(q, 0.0)
        outside_core_dist = np.linalg.norm(q_pos, axis=1)
        inside_core_max = np.minimum(np.max(q, axis=1), 0.0)
        sdf = outside_core_dist + inside_core_max - r_shell

        hit = free_mask & (sdf < 0.0)
        if np.any(hit):
            idx = np.flatnonzero(hit)
            p_hit = p[idx]
            q_hit = q[idx]
            out_dist = outside_core_dist[idx]

            normals = np.zeros_like(p_hit)
            proj_local = np.zeros_like(p_hit)

            # Case A: in rounded bevel / outer shell (outside inner core box)
            shell_mask = out_dist > 1e-9
            if np.any(shell_mask):
                p_s = p_hit[shell_mask]
                sign_s = np.where(p_s >= 0.0, 1.0, -1.0)
                core_pt = sign_s * np.minimum(np.abs(p_s), half_ext[None, :])
                n_s = (p_s - core_pt) / out_dist[shell_mask, None]
                normals[shell_mask] = n_s
                proj_local[shell_mask] = core_pt + r_shell * n_s

            # Case B: deep inside inner core box -> push out along least-penetration face
            deep_mask = ~shell_mask
            if np.any(deep_mask):
                p_d = p_hit[deep_mask]
                q_d = q_hit[deep_mask]  # all <= 0
                best_axis = np.argmax(q_d, axis=1)
                n_d = np.zeros_like(p_d)
                proj_d = p_d.copy()
                for k in range(len(best_axis)):
                    ax = int(best_axis[k])
                    sgn = 1.0 if p_d[k, ax] >= 0.0 else -1.0
                    n_d[k, ax] = sgn
                    proj_d[k, ax] = sgn * (half_ext[ax] + r_shell)
                normals[deep_mask] = n_d
                proj_local[deep_mask] = proj_d

            mesh.pos[idx] = center[None, :] + proj_local
            _apply_contact_velocity(mesh.vel, idx, normals, config.table.friction)

    # 3. Ground plane collision (y >= ground_y + eps)
    if config.ground_enabled:
        y_min = float(config.ground_y) + eps
        hit = free_mask & (mesh.pos[:, 1] < y_min)
        if np.any(hit):
            idx = np.flatnonzero(hit)
            mesh.pos[idx, 1] = y_min
            normals = np.tile(np.array([[0.0, 1.0, 0.0]]), (idx.size, 1))
            _apply_contact_velocity(mesh.vel, idx, normals, config.ground_friction)

    mesh.enforce_pins()
