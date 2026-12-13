"""Unit tests for cloth mesh topology, spring coloring, forces, and analytical Jacobians."""

from __future__ import annotations

import numpy as np

from cloth_sim.config import PinMode, SimulationConfig, SpringType
from cloth_sim.forces import _scatter_spring_forces, compute_forces
from cloth_sim.integrators import compute_spring_jacobian_blocks
from cloth_sim.mesh import ClothMesh


def test_mesh_topology_counts_and_disjoint_colors() -> None:
    rows, cols = 12, 15
    cfg = SimulationConfig(rows=rows, cols=cols, pin_mode=PinMode.TOP_CORNERS)
    mesh = ClothMesh(cfg)

    assert mesh.num_particles == rows * cols
    n_struct = int(np.sum(mesh.spring_type == int(SpringType.STRUCTURAL)))
    n_shear = int(np.sum(mesh.spring_type == int(SpringType.SHEAR)))
    n_bend = int(np.sum(mesh.spring_type == int(SpringType.BEND)))

    expected_struct = rows * (cols - 1) + (rows - 1) * cols
    expected_shear = 2 * (rows - 1) * (cols - 1)
    expected_bend = rows * (cols - 2) + (rows - 2) * cols

    assert n_struct == expected_struct
    assert n_shear == expected_shear
    assert n_bend == expected_bend
    assert mesh.num_springs == expected_struct + expected_shear + expected_bend
    assert mesh.triangles.shape == (2 * (rows - 1) * (cols - 1), 3)

    # Verify all 8 Provot color batches are strictly vertex-disjoint and cover all structural + shear springs
    total_colored = 0
    for ci, cj, rl in mesh.color_batches:
        assert ci.size == cj.size == rl.size
        endpoints = np.concatenate([ci, cj])
        assert np.unique(endpoints).size == 2 * ci.size, "Color batch has conflicting shared vertices!"
        total_colored += ci.size
    assert total_colored == expected_struct + expected_shear


def test_internal_spring_forces_conserve_momentum() -> None:
    rng = np.random.default_rng(42)
    cfg = SimulationConfig(
        rows=8,
        cols=8,
        pin_mode=PinMode.NONE,
        gravity=(0.0, 0.0, 0.0),
        viscous_damping=0.0,
        wind_enabled=False,
        stiffness=500.0,
        spring_damping_ratio=0.01,
    )
    mesh = ClothMesh(cfg)
    mesh.pos += rng.normal(0.0, 0.015, size=mesh.pos.shape)
    mesh.vel = rng.normal(0.0, 0.25, size=mesh.vel.shape)

    forces = compute_forces(mesh, cfg)
    net_force = np.sum(forces, axis=0)
    assert np.linalg.norm(net_force) < 1e-10


def test_analytical_jacobian_matches_finite_differences() -> None:
    """Verify exact tangent stiffness J_x and damping J_v blocks against central finite differences."""
    rng = np.random.default_rng(7)
    cfg = SimulationConfig(
        rows=6,
        cols=6,
        pin_mode=PinMode.NONE,
        gravity=(0.0, -9.81, 0.0),
        viscous_damping=1.4,
        wind_enabled=False,
        stiffness=420.0,
        spring_damping_ratio=0.008,
        implicit_spd_clamp=False,  # Use unclamped exact analytical derivative for FD check
    )
    mesh = ClothMesh(cfg)
    mesh.pos += rng.normal(0.0, 0.012, size=mesh.pos.shape)
    mesh.vel = rng.normal(0.0, 0.2, size=mesh.vel.shape)

    k_blocks, d_blocks = compute_spring_jacobian_blocks(mesh, cfg, spd_clamp=False)
    si, sj = mesh.spring_i, mesh.spring_j
    n = mesh.num_particles

    # Test directional derivative J_x @ dx against (f(x + eps*dx, v_zero) - f(x - eps*dx, v_zero)) / (2*eps)
    # Note: isolate velocity-independent elastic force by evaluating at v = 0
    v_zero = np.zeros_like(mesh.vel)
    dx = rng.normal(0.0, 1.0, size=mesh.pos.shape)
    eps = 1e-6
    f_plus = compute_forces(mesh, cfg, pos=mesh.pos + eps * dx, vel=v_zero)
    f_minus = compute_forces(mesh, cfg, pos=mesh.pos - eps * dx, vel=v_zero)
    fd_jx_dx = (f_plus - f_minus) / (2.0 * eps)

    ddx = dx[sj] - dx[si]
    k_ddx = np.einsum("sij,sj->si", k_blocks, ddx)
    analytic_jx_dx = np.zeros((n, 3), dtype=np.float64)
    _scatter_spring_forces(n, si, sj, k_ddx, analytic_jx_dx)

    rel_err_x = np.linalg.norm(analytic_jx_dx - fd_jx_dx) / np.linalg.norm(fd_jx_dx)
    assert rel_err_x < 1e-7, f"Position Jacobian relative error too large: {rel_err_x}"

    # Test directional derivative J_v @ dv against finite differences in velocity
    dv = rng.normal(0.0, 1.0, size=mesh.vel.shape)
    fv_plus = compute_forces(mesh, cfg, pos=mesh.pos, vel=mesh.vel + eps * dv)
    fv_minus = compute_forces(mesh, cfg, pos=mesh.pos, vel=mesh.vel - eps * dv)
    fd_jv_dv = (fv_plus - fv_minus) / (2.0 * eps)

    ddv = dv[sj] - dv[si]
    d_ddv = np.einsum("sij,sj->si", d_blocks, ddv)
    analytic_jv_dv = -cfg.viscous_damping * mesh.mass[:, None] * dv
    _scatter_spring_forces(n, si, sj, d_ddv, analytic_jv_dv)

    rel_err_v = np.linalg.norm(analytic_jv_dv - fd_jv_dv) / np.linalg.norm(fd_jv_dv)
    assert rel_err_v < 1e-8, f"Velocity Jacobian relative error too large: {rel_err_v}"
