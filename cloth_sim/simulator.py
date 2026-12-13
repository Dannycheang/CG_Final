"""High-level ClothSimulator managing simulation loop, scenes, mouse dragging, and telemetry."""

from __future__ import annotations

import time
from typing import Dict

import numpy as np

from .collisions import project_point_outside_obstacles
from .config import IntegratorType, SceneType, SimulationConfig, make_scene_config
from .forces import compute_mechanical_energy
from .integrators import StepDiagnostics, advance_one_step
from .mesh import ClothMesh


class ClothSimulator:
    """Orchestrates cloth mesh state, time stepping, interactive manipulation, and diagnostics."""

    def __init__(self, config: SimulationConfig | None = None, scene: SceneType = SceneType.PINNED_CURTAIN) -> None:
        self.scene: SceneType = scene
        self.config: SimulationConfig = config if config is not None else make_scene_config(scene)
        self.mesh: ClothMesh = ClothMesh(self.config)

        self.sim_time: float = 0.0
        self.step_count: int = 0
        self.last_step_ms: float = 0.0
        self.last_diagnostics: StepDiagnostics = StepDiagnostics()

        # Interactive mouse drag state
        self.drag_particle_idx: int | None = None
        self.drag_was_pinned: bool = False
        self.drag_target: np.ndarray | None = None

    def load_scene(self, scene: SceneType, preserve_integrator: bool = True) -> None:
        """Switch to a built-in scene preset and rebuild the cloth mesh."""
        prev_integrator = self.config.integrator
        prev_rows, prev_cols = self.config.rows, self.config.cols
        self.scene = scene
        self.config = make_scene_config(scene, rows=prev_rows, cols=prev_cols)
        if preserve_integrator:
            self.config.integrator = prev_integrator
        self.mesh = ClothMesh(self.config)
        self.sim_time = 0.0
        self.step_count = 0
        self.end_drag()

    def reset(self) -> None:
        """Reset cloth positions, velocities, and time to initial configuration."""
        self.end_drag()
        if self.mesh.rows != self.config.rows or self.mesh.cols != self.config.cols:
            self.mesh = ClothMesh(self.config)
        else:
            self.mesh.reset_state(self.config)
        self.sim_time = 0.0
        self.step_count = 0
        self.last_diagnostics = StepDiagnostics()

    def set_integrator(self, integrator: IntegratorType) -> None:
        """Switch time-integration scheme seamlessly during live simulation."""
        if self.config.integrator != integrator:
            self.config.integrator = integrator
            # Re-seed Verlet history cleanly from current (pos, vel)
            self.mesh.prev_pos = None

    def set_stiffness(self, stiffness: float) -> None:
        """Update base structural spring stiffness (N/m) and propagate ratios."""
        self.config.stiffness = float(stiffness)
        self.mesh.update_spring_constants(self.config)

    def start_drag(self, particle_idx: int, target_pos: np.ndarray) -> None:
        """Begin interactive dragging of a cloth particle toward a 3D world position."""
        if self.drag_particle_idx is not None:
            self.end_drag()
        idx = int(particle_idx)
        self.drag_particle_idx = idx
        self.drag_was_pinned = bool(self.mesh.pinned[idx])
        self.drag_target = np.asarray(target_pos, dtype=np.float64).copy()
        self.mesh.set_particle_pinned(idx, True)

    def update_drag(self, target_pos: np.ndarray) -> None:
        """Update target 3D world position of the currently dragged particle."""
        if self.drag_particle_idx is not None:
            self.drag_target = np.asarray(target_pos, dtype=np.float64).copy()

    def end_drag(self, keep_pinned: bool = False) -> None:
        """Release the currently dragged particle."""
        if self.drag_particle_idx is not None:
            idx = self.drag_particle_idx
            should_pin = True if keep_pinned else self.drag_was_pinned
            self.mesh.set_particle_pinned(idx, should_pin)
            self.drag_particle_idx = None
            self.drag_target = None

    def toggle_pin(self, particle_idx: int) -> bool:
        """Toggle pinned status of a particle; returns new pinned state."""
        idx = int(particle_idx)
        if idx == self.drag_particle_idx:
            self.drag_was_pinned = not self.drag_was_pinned
            return self.drag_was_pinned
        new_state = not bool(self.mesh.pinned[idx])
        self.mesh.set_particle_pinned(idx, new_state)
        return new_state

    def _advance_drag_anchor(self, dt: float) -> None:
        """Move dragged anchor smoothly with bounded per-substep displacement."""
        if self.drag_particle_idx is None or self.drag_target is None:
            return
        idx = self.drag_particle_idx
        curr = self.mesh.pin_positions[idx]
        delta = self.drag_target - curr
        dist = float(np.linalg.norm(delta))
        max_step = max(0.65 * min(self.mesh.dx, self.mesh.dy), 3.5 * dt)
        if dist > max_step:
            new_pos = curr + (max_step / dist) * delta
        else:
            new_pos = self.drag_target.copy()
        # Prevent mouse dragging from pulling the anchor inside the sphere, table, or ground
        new_pos = project_point_outside_obstacles(new_pos, self.config)
        self.mesh.pin_positions[idx] = new_pos
        self.mesh.pos[idx] = new_pos
        self.mesh.vel[idx] = 0.0
        if self.mesh.prev_pos is not None:
            self.mesh.prev_pos[idx] = new_pos

    def estimate_cfl_limit_s(self) -> float | None:
        """Estimate the maximum stable time step (seconds) for the active integrator; None if unconditional."""
        scheme = self.config.integrator
        if scheme == IntegratorType.IMPLICIT_EULER:
            return None
        m_part = float(self.config.total_mass) / self.mesh.num_particles
        k = max(float(self.config.stiffness), 1e-6)
        # Validated 2D structural+shear+bend lattice CFL constant (~0.80 * sqrt(m/k))
        dt_symplectic = 0.80 * float(np.sqrt(m_part / k))
        if scheme in (IntegratorType.SEMI_IMPLICIT_EULER, IntegratorType.VERLET):
            return dt_symplectic
        # Explicit Euler requires tiny step proportional to damping / omega_max^2
        gamma = max(0.05, float(self.config.viscous_damping))
        omega_max_sq = 6.25 * k / m_part
        return min(dt_symplectic * 0.25, 2.0 * gamma / omega_max_sq)

    def step(self, dt: float | None = None) -> StepDiagnostics:
        """Advance simulation by one physics time step dt."""
        h = float(self.config.dt if dt is None else dt)
        t0 = time.perf_counter()
        self._advance_drag_anchor(h)
        diag = advance_one_step(self.mesh, self.config, h, self.sim_time)
        self.sim_time += h
        self.step_count += 1
        self.last_step_ms = (time.perf_counter() - t0) * 1000.0
        self.last_diagnostics = diag
        return diag

    def step_frame(self, substeps: int | None = None) -> float:
        """Advance simulation by `substeps` time steps (one visual frame) and return elapsed ms."""
        n_sub = int(self.config.substeps if substeps is None else substeps)
        t0 = time.perf_counter()
        total_cg = 0
        last_res = 0.0
        for _ in range(max(1, n_sub)):
            diag = self.step()
            total_cg += diag.cg_iterations
            last_res = diag.cg_residual
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_step_ms = elapsed_ms
        self.last_diagnostics = StepDiagnostics(
            cg_iterations=int(round(total_cg / max(1, n_sub))),
            cg_residual=last_res,
        )
        return elapsed_ms

    def is_blown_up(self) -> bool:
        """Detect numerical blow-up (NaN/Inf, excessive displacement, or runaway energy)."""
        if not np.all(np.isfinite(self.mesh.pos)) or not np.all(np.isfinite(self.mesh.vel)):
            return True
        max_coord = float(np.max(np.abs(self.mesh.pos)))
        if max_coord > float(self.config.blowup_position_limit):
            return True
        energy = compute_mechanical_energy(self.mesh, self.config)["total"]
        if not np.isfinite(energy) or abs(energy) > float(self.config.blowup_energy_limit):
            return True
        return False

    def get_metrics(self) -> Dict[str, float]:
        """Collect current physical energy, strain, and solver telemetry."""
        energy = compute_mechanical_energy(self.mesh, self.config)
        strain = self.mesh.compute_spring_strain_stats(structural_and_shear_only=True)
        return {
            "time": self.sim_time,
            "steps": float(self.step_count),
            "energy_total": energy["total"],
            "energy_kinetic": energy["kinetic"],
            "energy_gravity": energy["gravity"],
            "energy_spring": energy["spring"],
            "max_elongation_pct": strain["max_elongation_pct"],
            "mean_elongation_pct": strain["mean_elongation_pct"],
            "cg_iterations": float(self.last_diagnostics.cg_iterations),
            "cg_residual": float(self.last_diagnostics.cg_residual),
            "frame_physics_ms": self.last_step_ms,
        }
