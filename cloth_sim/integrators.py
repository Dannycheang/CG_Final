"""Time-integration schemes for the mass-spring cloth simulator.

Implements the four schemes specified in the Project Brief:
  1. Explicit (Forward) Euler
  2. Semi-Implicit (Symplectic) Euler
  3. Verlet Integration
  4. Implicit (Backward) Euler with Baraff & Witkin (1998) Preconditioned Conjugate Gradient
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy import sparse

from .collisions import resolve_collisions
from .config import IntegratorType, SimulationConfig
from .constraints import enforce_provot_constraints
from .forces import _scatter_spring_forces, compute_forces
from .mesh import ClothMesh


@dataclass
class StepDiagnostics:
    """Telemetry returned by a single integration time step."""

    cg_iterations: int = 0
    cg_residual: float = 0.0


def compute_spring_jacobian_blocks(
    mesh: ClothMesh,
    config: SimulationConfig,
    pos: np.ndarray | None = None,
    spd_clamp: bool | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-spring 3x3 position stiffness blocks K_e and velocity damping blocks D_e.

    For spring e = (i, j) with d = x_j - x_i, l = ||d||, d_hat = d / l, P = d_hat d_hat^T:
      K_e = d(f_i)/d(x_j) = k_e * [ P + alpha * (I - P) ]
      D_e = d(f_i)/d(v_j) = c_e * P
    where alpha = (l - L0)/l (or max(0, (l - L0)/l) when SPD compression clamping is enabled).
    """
    x = mesh.pos if pos is None else pos
    clamp = config.implicit_spd_clamp if spd_clamp is None else spd_clamp

    diff = x[mesh.spring_j] - x[mesh.spring_i]  # (S, 3)
    dist = np.sqrt(diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1] + diff[:, 2] * diff[:, 2])
    safe_dist = np.maximum(dist, 1e-12)
    d_hat = diff / safe_dist[:, None]

    proj = d_hat[:, :, None] * d_hat[:, None, :]  # (S, 3, 3)
    ratio = (dist - mesh.rest_len) / safe_dist
    alpha = np.maximum(0.0, ratio) if clamp else ratio

    eye3 = np.eye(3, dtype=np.float64)[None, :, :]
    k_blocks = mesh.spring_k[:, None, None] * (proj + alpha[:, None, None] * (eye3 - proj))
    d_blocks = mesh.spring_c[:, None, None] * proj
    return k_blocks, d_blocks


def assemble_implicit_sparse_system(
    mesh: ClothMesh,
    config: SimulationConfig,
    dt: float,
    sim_time: float = 0.0,
    spd_clamp: bool | None = None,
) -> Tuple[sparse.csr_matrix, np.ndarray]:
    """Explicitly assemble the 3N x 3N sparse matrix A and RHS vector b for testing & verification.

    Constrained pinned DOFs are projected via S A S + (I - S), with b_pinned = 0,
    matching Baraff & Witkin's modified CG subspace solve.
    """
    n = mesh.num_particles
    f0 = compute_forces(mesh, config, sim_time=sim_time)
    k_blocks, d_blocks = compute_spring_jacobian_blocks(mesh, config, spd_clamp=spd_clamp)

    # b = dt * (f0 + dt * J_x v^n)
    dv = mesh.vel[mesh.spring_j] - mesh.vel[mesh.spring_i]
    k_dv = np.einsum("sij,sj->si", k_blocks, dv)
    jx_v = np.zeros((n, 3), dtype=np.float64)
    _scatter_spring_forces(n, mesh.spring_i, mesh.spring_j, k_dv, jx_v)
    b = dt * (f0 + dt * jx_v)
    b[mesh.pinned] = 0.0

    b_blocks = dt * d_blocks + (dt * dt) * k_blocks  # (S, 3, 3)
    gamma = max(0.0, float(config.viscous_damping)) if config.viscous_damping > 0.0 else 0.0
    m_eff = mesh.mass * (1.0 + dt * gamma)

    # Assemble COO triplets
    s_count = mesh.num_springs
    si = mesh.spring_i
    sj = mesh.spring_j

    # Each spring contributes 4 blocks of 3x3: (i,i): +B, (j,j): +B, (i,j): -B, (j,i): -B
    local_r, local_c = np.meshgrid(np.arange(3), np.arange(3), indexing="ij")
    lr = local_r.ravel()[None, :]  # (1, 9)
    lc = local_c.ravel()[None, :]  # (1, 9)
    b_flat = b_blocks.reshape(s_count, 9)

    rows_ii = (3 * si[:, None] + lr).ravel()
    cols_ii = (3 * si[:, None] + lc).ravel()
    rows_jj = (3 * sj[:, None] + lr).ravel()
    cols_jj = (3 * sj[:, None] + lc).ravel()
    rows_ij = (3 * si[:, None] + lr).ravel()
    cols_ij = (3 * sj[:, None] + lc).ravel()
    rows_ji = (3 * sj[:, None] + lr).ravel()
    cols_ji = (3 * si[:, None] + lc).ravel()

    diag_idx = np.arange(3 * n)
    diag_vals = np.repeat(m_eff, 3)

    all_rows = np.concatenate([diag_idx, rows_ii, rows_jj, rows_ij, rows_ji])
    all_cols = np.concatenate([diag_idx, cols_ii, cols_jj, cols_ij, cols_ji])
    all_vals = np.concatenate([diag_vals, b_flat.ravel(), b_flat.ravel(), -b_flat.ravel(), -b_flat.ravel()])

    a_mat = sparse.coo_matrix((all_vals, (all_rows, all_cols)), shape=(3 * n, 3 * n)).tocsr()

    # Enforce pinned particle Dirichlet projection S A S + (I - S)
    if np.any(mesh.pinned):
        free_dof = np.repeat(~mesh.pinned, 3).astype(np.float64)
        s_mat = sparse.diags(free_dof)
        i_minus_s = sparse.diags(1.0 - free_dof)
        a_mat = (s_mat @ a_mat @ s_mat + i_minus_s).tocsr()

    return a_mat, b.ravel()


def step_explicit_euler(mesh: ClothMesh, config: SimulationConfig, dt: float, sim_time: float) -> StepDiagnostics:
    """Explicit (Forward) Euler: x^{n+1} = x^n + dt * v^n, v^{n+1} = v^n + dt * M^{-1} f(x^n, v^n)."""
    forces = compute_forces(mesh, config, sim_time=sim_time)
    acc = forces * mesh.inv_mass[:, None]

    # Forward Euler uses OLD velocity v^n to advance position x^{n+1}
    old_vel = mesh.vel.copy()
    mesh.pos += dt * old_vel
    mesh.vel += dt * acc
    mesh.enforce_pins()

    enforce_provot_constraints(mesh, config, dt=dt, update_velocity=True)
    resolve_collisions(mesh, config)
    return StepDiagnostics()


def step_semi_implicit_euler(mesh: ClothMesh, config: SimulationConfig, dt: float, sim_time: float) -> StepDiagnostics:
    """Semi-Implicit (Symplectic) Euler: v^{n+1} = v^n + dt * M^{-1} f(x^n, v^n), x^{n+1} = x^n + dt * v^{n+1}."""
    forces = compute_forces(mesh, config, sim_time=sim_time)
    acc = forces * mesh.inv_mass[:, None]

    mesh.vel += dt * acc
    mesh.pos += dt * mesh.vel
    mesh.enforce_pins()

    enforce_provot_constraints(mesh, config, dt=dt, update_velocity=True)
    resolve_collisions(mesh, config)
    return StepDiagnostics()


def step_verlet(mesh: ClothMesh, config: SimulationConfig, dt: float, sim_time: float) -> StepDiagnostics:
    """Position Verlet integration with 2nd-order Taylor startup and constraint-consistent velocity."""
    forces = compute_forces(mesh, config, sim_time=sim_time)
    acc = forces * mesh.inv_mass[:, None]

    x_curr = mesh.pos.copy()
    if mesh.prev_pos is None:
        # Second-order Taylor expansion for the first step
        x_next = x_curr + dt * mesh.vel + 0.5 * (dt * dt) * acc
    else:
        x_next = 2.0 * x_curr - mesh.prev_pos + (dt * dt) * acc

    mesh.pos[:] = x_next
    mesh.enforce_pins()

    # In Position Verlet, constraints and collisions project x^{n+1} directly;
    # effective velocity is derived consistently from (x^{n+1} - x^n) / dt.
    enforce_provot_constraints(mesh, config, dt=dt, update_velocity=False)
    mesh.vel[:] = (mesh.pos - x_curr) / max(dt, 1e-12)
    resolve_collisions(mesh, config)
    mesh.prev_pos = x_curr
    mesh.enforce_pins()
    return StepDiagnostics()


def step_implicit_euler(mesh: ClothMesh, config: SimulationConfig, dt: float, sim_time: float) -> StepDiagnostics:
    """Implicit (Backward) Euler solved with matrix-free Jacobi-Preconditioned Conjugate Gradient.

    Follows Baraff & Witkin (1998), 'Large Steps in Cloth Simulation':
      (M - dt * J_v - dt^2 * J_x) delta_v = dt * (f_0 + dt * J_x v^n)
      v^{n+1} = v^n + delta_v
      x^{n+1} = x^n + dt * v^{n+1}
    """
    n = mesh.num_particles
    si = mesh.spring_i
    sj = mesh.spring_j
    pinned = mesh.pinned

    f0 = compute_forces(mesh, config, sim_time=sim_time)
    k_blocks, d_blocks = compute_spring_jacobian_blocks(mesh, config)

    # Assemble RHS: b = dt * (f0 + dt * J_x v^n)
    dv0 = mesh.vel[sj] - mesh.vel[si]
    k_dv0 = np.einsum("sij,sj->si", k_blocks, dv0)
    jx_v = np.zeros((n, 3), dtype=np.float64)
    _scatter_spring_forces(n, si, sj, k_dv0, jx_v)

    b = dt * (f0 + dt * jx_v)
    if np.any(pinned):
        b[pinned] = 0.0

    # Combined symmetric positive semi-definite spring matrix B_e = dt * D_e + dt^2 * K_e
    b_blocks = dt * d_blocks + (dt * dt) * k_blocks
    gamma = max(0.0, float(config.viscous_damping)) if config.viscous_damping > 0.0 else 0.0
    m_eff = mesh.mass * (1.0 + dt * gamma)

    # Diagonal (Jacobi) preconditioner P^{-1} = diag(A)^{-1}
    diag_b = np.diagonal(b_blocks, axis1=1, axis2=2)  # (S, 3)
    diag_a = np.repeat(m_eff[:, None], 3, axis=1)
    for axis in range(3):
        diag_a[:, axis] += np.bincount(si, weights=diag_b[:, axis], minlength=n)
        diag_a[:, axis] += np.bincount(sj, weights=diag_b[:, axis], minlength=n)
    inv_precond = 1.0 / np.maximum(diag_a, 1e-12)
    if np.any(pinned):
        inv_precond[pinned] = 0.0

    def matvec_a(vec: np.ndarray) -> np.ndarray:
        """Compute S * A * vec in O(N_springs) vectorized operations."""
        out = m_eff[:, None] * vec
        dp = vec[sj] - vec[si]
        b_dp = np.einsum("sij,sj->si", b_blocks, dp)
        _scatter_spring_forces(n, si, sj, -b_dp, out)
        if np.any(pinned):
            out[pinned] = 0.0
        return out

    # Preconditioned Conjugate Gradient (initial guess delta_v = 0)
    delta_v = np.zeros((n, 3), dtype=np.float64)
    r = b.copy()
    b_norm = float(np.linalg.norm(b))
    if b_norm < 1e-14:
        iters_used = 0
        rel_res = 0.0
    else:
        z = inv_precond * r
        p = z.copy()
        rz_old = float(np.sum(r * z))
        tol_abs = float(config.cg_tol) * b_norm
        iters_used = 0
        rel_res = 1.0

        for it in range(1, int(config.cg_max_iters) + 1):
            ap = matvec_a(p)
            p_ap = float(np.sum(p * ap))
            if p_ap <= 1e-20:
                break
            alpha = rz_old / p_ap
            delta_v += alpha * p
            r -= alpha * ap
            iters_used = it

            r_norm = float(np.linalg.norm(r))
            rel_res = r_norm / b_norm
            if r_norm <= tol_abs:
                break

            z = inv_precond * r
            rz_new = float(np.sum(r * z))
            beta = rz_new / max(rz_old, 1e-30)
            p = z + beta * p
            rz_old = rz_new

    mesh.vel += delta_v
    mesh.pos += dt * mesh.vel
    mesh.enforce_pins()

    enforce_provot_constraints(mesh, config, dt=dt, update_velocity=True)
    resolve_collisions(mesh, config)
    return StepDiagnostics(cg_iterations=iters_used, cg_residual=rel_res)


def advance_one_step(mesh: ClothMesh, config: SimulationConfig, dt: float, sim_time: float) -> StepDiagnostics:
    """Dispatch a single physics step to the configured time integrator."""
    scheme = config.integrator
    if scheme == IntegratorType.EXPLICIT_EULER:
        return step_explicit_euler(mesh, config, dt, sim_time)
    if scheme == IntegratorType.SEMI_IMPLICIT_EULER:
        return step_semi_implicit_euler(mesh, config, dt, sim_time)
    if scheme == IntegratorType.VERLET:
        return step_verlet(mesh, config, dt, sim_time)
    if scheme == IntegratorType.IMPLICIT_EULER:
        return step_implicit_euler(mesh, config, dt, sim_time)
    raise ValueError(f"Unknown integrator: {scheme}")
