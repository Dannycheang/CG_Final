"""Unit tests for Provot deformation constraints, obstacle collisions, interaction, and headless rendering."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pygame

from cloth_sim.config import IntegratorType, PinMode, SceneType, SimulationConfig, SphereObstacle
from cloth_sim.simulator import ClothSimulator


def test_provot_constraint_prevents_super_elastic_stretching() -> None:
    base_kwargs = dict(
        rows=15,
        cols=15,
        total_mass=0.55,
        pin_mode=PinMode.TOP_CORNERS,
        stiffness=45.0,  # Low stiffness exhibits strong super-elasticity near pinned corners
        viscous_damping=2.5,
        integrator=IntegratorType.SEMI_IMPLICIT_EULER,
        dt=0.0025,
        ground_enabled=False,
        sphere=SphereObstacle(enabled=False),
    )

    sim_no_provot = ClothSimulator(config=SimulationConfig(provot_enabled=False, **base_kwargs))
    sim_with_provot = ClothSimulator(config=SimulationConfig(provot_enabled=True, provot_max_stretch=0.10, **base_kwargs))

    for _ in range(320):
        sim_no_provot.step()
        sim_with_provot.step()

    stretch_off = sim_no_provot.mesh.compute_spring_strain_stats()["max_elongation_pct"]
    stretch_on = sim_with_provot.mesh.compute_spring_strain_stats()["max_elongation_pct"]

    assert stretch_off > 30.0, f"Expected noticeable super-elastic stretch without Provot, got {stretch_off:.2f}%"
    assert stretch_on < 12.5, f"Provot 10% constraint failed to bound stretch: got {stretch_on:.2f}%"


def test_sphere_table_and_ground_collisions_prevent_penetration() -> None:
    # 1. Sphere drape collision invariant
    sim_sphere = ClothSimulator(scene=SceneType.SPHERE_DRAPE)
    for _ in range(250):
        sim_sphere.step()

    center = np.asarray(sim_sphere.config.sphere.center)
    r_min = sim_sphere.config.sphere.radius + sim_sphere.config.cloth_thickness - 1e-5
    dists = np.linalg.norm(sim_sphere.mesh.pos - center[None, :], axis=1)
    assert float(np.min(dists)) >= r_min
    assert float(np.min(sim_sphere.mesh.pos[:, 1])) >= sim_sphere.config.ground_y + sim_sphere.config.cloth_thickness - 1e-5

    # 2. Table drape rounded-box SDF invariant
    sim_table = ClothSimulator(scene=SceneType.TABLE_DRAPE)
    for _ in range(250):
        sim_table.step()

    t_center = np.asarray(sim_table.config.table.center)
    half_ext = np.asarray(sim_table.config.table.half_extents)
    r_shell = sim_table.config.table.bevel_radius + sim_table.config.cloth_thickness - 1e-5

    p = sim_table.mesh.pos - t_center[None, :]
    q = np.abs(p) - half_ext[None, :]
    sdf = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(np.max(q, axis=1), 0.0) - r_shell
    assert float(np.min(sdf)) >= -1e-5


def test_interactive_dragging_pin_toggle_and_headless_cli() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    from cloth_sim.renderer3d import ClothRenderer3D

    sim = ClothSimulator(scene=SceneType.PINNED_CURTAIN)
    mid_idx = sim.mesh.idx(10, 10)
    assert not sim.mesh.pinned[mid_idx]

    # Drag particle forward in +Z
    target = sim.mesh.pos[mid_idx] + np.array([0.0, 0.0, 0.25])
    sim.start_drag(mid_idx, target)
    for _ in range(25):
        sim.step()
    assert sim.mesh.pos[mid_idx, 2] > 0.15
    sim.end_drag()
    assert not sim.mesh.pinned[mid_idx]

    # Toggle pin directly
    assert sim.toggle_pin(mid_idx) is True
    assert sim.mesh.pinned[mid_idx]
    assert sim.toggle_pin(mid_idx) is False

    # Render frame to offscreen surface
    pygame.init()
    surf = pygame.Surface((960, 600))
    renderer = ClothRenderer3D(width=960, height=600, show_sidebar=True)
    renderer.render_scene(surf, sim, fps=60.0)
    arr = pygame.surfarray.array3d(surf)
    assert arr.shape == (960, 600, 3)
    assert int(np.std(arr)) > 15

    # Dragging a particle directly toward the center of the sphere must stay clamped outside the sphere
    sim_sp = ClothSimulator(scene=SceneType.SPHERE_DRAPE)
    center = np.asarray(sim_sp.config.sphere.center)
    r_min = sim_sp.config.sphere.radius + sim_sp.config.cloth_thickness - 1e-5
    top_idx = sim_sp.mesh.idx(10, 10)
    sim_sp.start_drag(top_idx, center.copy())
    for _ in range(40):
        sim_sp.step()
    assert float(np.linalg.norm(sim_sp.mesh.pos[top_idx] - center)) >= r_min
    sim_sp.end_drag()

    # CFL limit estimator returns finite bound for symplectic/explicit and None for implicit
    sim_sp.set_stiffness(6000.0)
    sim_sp.set_integrator(IntegratorType.SEMI_IMPLICIT_EULER)
    cfl_semi = sim_sp.estimate_cfl_limit_s()
    assert cfl_semi is not None and 0.0002 < cfl_semi < 0.0005
    sim_sp.set_integrator(IntegratorType.IMPLICIT_EULER)
    assert sim_sp.estimate_cfl_limit_s() is None

    # Run main.py CLI headlessly
    proc = subprocess.run(
        [sys.executable, "main.py", "--scene", "wind_flag", "--integrator", "implicit_euler", "--headless-frames", "6"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"main.py failed: {proc.stderr}"
