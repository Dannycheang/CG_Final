"""Vectorized force accumulation and mechanical energy evaluation."""

from __future__ import annotations

from typing import Dict

import numpy as np

from .config import SimulationConfig
from .mesh import ClothMesh


def _scatter_spring_forces(
    num_particles: int,
    spring_i: np.ndarray,
    spring_j: np.ndarray,
    f_ij: np.ndarray,
    out: np.ndarray,
) -> None:
    """Scatter-add +f_ij onto spring_i and -f_ij onto spring_j using fast C bincount."""
    for axis in range(3):
        vals = f_ij[:, axis]
        out[:, axis] += np.bincount(spring_i, weights=vals, minlength=num_particles)
        out[:, axis] -= np.bincount(spring_j, weights=vals, minlength=num_particles)


def compute_forces(
    mesh: ClothMesh,
    config: SimulationConfig,
    sim_time: float = 0.0,
    pos: np.ndarray | None = None,
    vel: np.ndarray | None = None,
) -> np.ndarray:
    """Compute total nodal forces (N, 3): spring Hooke + dashpot, gravity, viscous drag, and wind."""
    x = mesh.pos if pos is None else pos
    v = mesh.vel if vel is None else vel
    n = mesh.num_particles

    forces = np.zeros((n, 3), dtype=np.float64)

    # 1. Gravity: f_g = m * g
    g = np.asarray(config.gravity, dtype=np.float64)
    forces += mesh.mass[:, None] * g[None, :]

    # 2. Nodal viscous air damping: f_visc = -gamma * m * v
    if config.viscous_damping > 0.0:
        forces -= float(config.viscous_damping) * mesh.mass[:, None] * v

    # 3. Damped Hookean springs: structural, shear, and bend
    si = mesh.spring_i
    sj = mesh.spring_j
    diff = x[sj] - x[si]  # (S, 3)
    dist = np.sqrt(diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1] + diff[:, 2] * diff[:, 2])
    safe_dist = np.maximum(dist, 1e-12)
    direction = diff / safe_dist[:, None]  # unit vector from i -> j

    # Hooke elastic force magnitude
    f_mag = mesh.spring_k * (dist - mesh.rest_len)

    # Internal spring dashpot damping along spring axis
    if config.spring_damping_ratio > 0.0:
        rel_vel = v[sj] - v[si]
        v_proj = np.sum(rel_vel * direction, axis=1)
        f_mag = f_mag + mesh.spring_c * v_proj

    f_ij = f_mag[:, None] * direction
    _scatter_spring_forces(n, si, sj, f_ij, forces)

    # 4. Aerodynamic wind force acting on triangle surface normals
    if config.wind_enabled and config.wind_drag_coeff > 0.0:
        tris = mesh.triangles
        p0, p1, p2 = x[tris[:, 0]], x[tris[:, 1]], x[tris[:, 2]]
        cross = np.cross(p1 - p0, p2 - p0)  # magnitude = 2 * area
        dbl_area = np.linalg.norm(cross, axis=1)
        area = 0.5 * dbl_area
        n_hat = cross / np.maximum(dbl_area[:, None], 1e-12)

        tri_center = (p0 + p1 + p2) / 3.0
        tri_vel = (v[tris[:, 0]] + v[tris[:, 1]] + v[tris[:, 2]]) / 3.0

        base_wind = np.asarray(config.wind_velocity, dtype=np.float64)
        turb = float(config.wind_turbulence)
        # Smooth traveling gust field producing realistic cloth billowing & fluttering
        phase = 3.2 * sim_time + 4.5 * tri_center[:, 0] - 3.0 * tri_center[:, 1]
        gust = turb * np.stack(
            [
                0.6 * np.sin(phase),
                0.35 * np.cos(0.8 * phase + 1.1),
                0.85 * np.sin(1.15 * phase + 0.4),
            ],
            axis=1,
        )
        v_rel = (base_wind[None, :] + gust) - tri_vel
        vn = np.sum(v_rel * n_hat, axis=1)
        # Normal aerodynamic pressure force distributed equally to the 3 triangle vertices
        f_tri_third = (float(config.wind_drag_coeff) * vn * np.abs(vn) * area / 3.0)[:, None] * n_hat

        for corner in range(3):
            c_idx = tris[:, corner]
            for axis in range(3):
                forces[:, axis] += np.bincount(c_idx, weights=f_tri_third[:, axis], minlength=n)

    # Zero force on pinned particles
    if np.any(mesh.pinned):
        forces[mesh.pinned] = 0.0

    return forces


def compute_mechanical_energy(mesh: ClothMesh, config: SimulationConfig) -> Dict[str, float]:
    """Compute kinetic, gravitational potential, elastic spring potential, and total mechanical energy (J)."""
    free = ~mesh.pinned
    # Kinetic energy of free particles: 0.5 * m * ||v||^2
    v_sq = np.sum(mesh.vel[free] ** 2, axis=1)
    ke = float(0.5 * np.sum(mesh.mass[free] * v_sq))

    # Gravitational potential energy of free particles: -m * (g . x)
    g = np.asarray(config.gravity, dtype=np.float64)
    pe_grav = float(-np.sum(mesh.mass[free] * (mesh.pos[free] @ g)))

    # Elastic potential energy of all springs: 0.5 * k * (l - L0)^2
    diff = mesh.pos[mesh.spring_j] - mesh.pos[mesh.spring_i]
    dist = np.linalg.norm(diff, axis=1)
    pe_spring = float(0.5 * np.sum(mesh.spring_k * (dist - mesh.rest_len) ** 2))

    return {
        "kinetic": ke,
        "gravity": pe_grav,
        "spring": pe_spring,
        "total": ke + pe_grav + pe_spring,
    }
