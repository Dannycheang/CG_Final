"""Unit tests for the four time-integration schemes and Implicit Conjugate Gradient solver."""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import spsolve

from cloth_sim.config import IntegratorType, PinMode, SimulationConfig, SphereObstacle
from cloth_sim.forces import compute_mechanical_energy
from cloth_sim.integrators import assemble_implicit_sparse_system
from cloth_sim.simulator import ClothSimulator


def test_implicit_system_is_spd_and_matches_direct_solve() -> None:
    rng = np.random.default_rng(123)
    cfg = SimulationConfig(
        rows=7,
        cols=7,
        pin_mode=PinMode.TOP_CORNERS,
        stiffness=2500.0,
        viscous_damping=1.0,
        dt=0.01,
        cg_tol=1e-9,
        cg_max_iters=200,
        provot_enabled=False,
        ground_enabled=False,
        sphere=SphereObstacle(enabled=False),
        integrator=IntegratorType.IMPLICIT_EULER,
    )
    sim = ClothSimulator(config=cfg)
    # Perturb positions so both stretched and compressed springs are present
    free = ~sim.mesh.pinned
    sim.mesh.pos[free] += rng.normal(0.0, 0.02, size=(int(np.sum(free)), 3))
    sim.mesh.vel[free] = rng.normal(0.0, 0.3, size=(int(np.sum(free)), 3))

    a_mat, b_vec = assemble_implicit_sparse_system(sim.mesh, cfg, dt=cfg.dt)
    a_dense = a_mat.toarray()

    # 1. Symmetry check
    sym_err = np.linalg.norm(a_dense - a_dense.T) / np.linalg.norm(a_dense)
    assert sym_err < 1e-13

    # 2. Strict Positive Definiteness check (all eigenvalues > 0 even with compressed springs)
    eigvals = np.linalg.eigvalsh(a_dense)
    assert float(np.min(eigvals)) > 0.0

    # 3. Matrix-free PCG solution matches direct sparse LU solver
    v_before = sim.mesh.vel.copy()
    direct_dv = spsolve(a_mat, b_vec).reshape(-1, 3)

    diag = sim.step(cfg.dt)
    pcg_dv = sim.mesh.vel - v_before

    rel_diff = np.linalg.norm(pcg_dv - direct_dv) / np.linalg.norm(direct_dv)
    assert diag.cg_residual < 1e-8
    assert rel_diff < 1e-6


def test_conservative_energy_across_integrators() -> None:
    """In an undamped oscillation without collisions/Provot:
    - Explicit Euler pumps energy upward (E_final > E_init)
    - Semi-Implicit Euler and Verlet maintain bounded symplectic energy
    - Implicit Euler numerically damps energy (E_final < E_init)
    """
    results = {}
    for scheme in IntegratorType:
        cfg = SimulationConfig(
            rows=8,
            cols=8,
            pin_mode=PinMode.TOP_CORNERS,
            stiffness=150.0,
            spring_damping_ratio=0.0,
            viscous_damping=0.0,
            wind_enabled=False,
            provot_enabled=False,
            ground_enabled=False,
            sphere=SphereObstacle(enabled=False),
            integrator=scheme,
            dt=0.001,
        )
        sim = ClothSimulator(config=cfg)
        e0 = compute_mechanical_energy(sim.mesh, cfg)["total"]
        for _ in range(300):
            sim.step()
        e1 = compute_mechanical_energy(sim.mesh, cfg)["total"]
        results[scheme] = (e0, e1)

    e0_exp, e1_exp = results[IntegratorType.EXPLICIT_EULER]
    assert e1_exp > e0_exp + 0.02, "Explicit Euler should artificially gain mechanical energy"

    e0_semi, e1_semi = results[IntegratorType.SEMI_IMPLICIT_EULER]
    assert abs(e1_semi - e0_semi) < 0.02, f"Semi-Implicit Euler energy drifted too much: {e0_semi} -> {e1_semi}"

    e0_ver, e1_ver = results[IntegratorType.VERLET]
    assert abs(e1_ver - e0_ver) < 0.02, f"Verlet energy drifted too much: {e0_ver} -> {e1_ver}"

    e0_imp, e1_imp = results[IntegratorType.IMPLICIT_EULER]
    assert e1_imp < e0_imp, "Implicit Backward Euler should exhibit numerical energy dissipation"


def test_implicit_euler_large_step_high_stiffness_stability() -> None:
    """At k = 6000 N/m and large step dt = 0.012 s, Explicit & Semi-Implicit blow up while Implicit remains stable."""
    common_kwargs = dict(
        rows=12,
        cols=12,
        pin_mode=PinMode.TOP_CORNERS,
        stiffness=6000.0,
        dt=0.012,
        provot_enabled=False,
        ground_enabled=False,
        sphere=SphereObstacle(enabled=False),
    )

    sim_exp = ClothSimulator(config=SimulationConfig(integrator=IntegratorType.EXPLICIT_EULER, **common_kwargs))
    for _ in range(50):
        sim_exp.step()
        if sim_exp.is_blown_up():
            break
    assert sim_exp.is_blown_up()

    sim_imp = ClothSimulator(config=SimulationConfig(integrator=IntegratorType.IMPLICIT_EULER, **common_kwargs))
    for _ in range(80):
        sim_imp.step()
    assert not sim_imp.is_blown_up()
