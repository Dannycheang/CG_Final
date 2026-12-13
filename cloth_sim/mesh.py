"""Cloth particle-spring mesh representation, topology builder, and curvature metrics."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .config import PinMode, SimulationConfig, SpringType


class ClothMesh:
    """Discretized M x N mass-spring cloth sheet.

    Grid indexing: particle (r, c) -> flat index r * cols + c,
    where r = 0 is the top row and r = rows - 1 is the bottom row.
    """

    def __init__(self, config: SimulationConfig) -> None:
        self.rows: int = int(config.rows)
        self.cols: int = int(config.cols)
        if self.rows < 3 or self.cols < 3:
            raise ValueError("ClothMesh requires at least a 3x3 particle grid.")

        self.width: float = float(config.width)
        self.height: float = float(config.height)
        self.num_particles: int = self.rows * self.cols
        self.dx: float = self.width / (self.cols - 1)
        self.dy: float = self.height / (self.rows - 1)

        # Particle state arrays
        self.pos = np.zeros((self.num_particles, 3), dtype=np.float64)
        self.vel = np.zeros((self.num_particles, 3), dtype=np.float64)
        self.prev_pos: np.ndarray | None = None

        particle_mass = float(config.total_mass) / self.num_particles
        self.mass = np.full(self.num_particles, particle_mass, dtype=np.float64)
        self.pinned = np.zeros(self.num_particles, dtype=bool)
        self.pin_positions = np.zeros((self.num_particles, 3), dtype=np.float64)
        self.inv_mass = 1.0 / self.mass

        # Build topology (springs, 8-color conflict-free constraint batches, triangles, interior edges)
        self._build_springs(config)
        self._build_triangles_and_edges()

        # Initialize particle positions and pinned constraints
        self.reset_state(config)

    def idx(self, r: int, c: int) -> int:
        """Convert (row, col) to flat particle index."""
        return r * self.cols + c

    def _build_springs(self, config: SimulationConfig) -> None:
        rows, cols = self.rows, self.cols
        r_grid, c_grid = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
        node_idx = r_grid * cols + c_grid

        i_list: List[np.ndarray] = []
        j_list: List[np.ndarray] = []
        type_list: List[np.ndarray] = []
        rest_list: List[np.ndarray] = []

        # 8 vertex-disjoint color batches covering all structural and shear springs
        # for conflict-free vectorized Gauss-Seidel Provot constraint projection.
        self.color_batches: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        def add_group(
            ia: np.ndarray,
            ja: np.ndarray,
            stype: SpringType,
            rest_length: float,
            add_to_colors: bool = False,
        ) -> None:
            ia_flat = ia.ravel().astype(np.int32)
            ja_flat = ja.ravel().astype(np.int32)
            if ia_flat.size == 0:
                return
            rl = np.full(ia_flat.size, rest_length, dtype=np.float64)
            i_list.append(ia_flat)
            j_list.append(ja_flat)
            type_list.append(np.full(ia_flat.size, int(stype), dtype=np.int8))
            rest_list.append(rl)
            if add_to_colors:
                self.color_batches.append((ia_flat, ja_flat, rl))

        # 1. Structural springs: horizontal (even/odd cols) & vertical (even/odd rows)
        add_group(node_idx[:, 0 : cols - 1 : 2], node_idx[:, 1:cols:2], SpringType.STRUCTURAL, self.dx, True)
        add_group(node_idx[:, 1 : cols - 1 : 2], node_idx[:, 2:cols:2], SpringType.STRUCTURAL, self.dx, True)
        add_group(node_idx[0 : rows - 1 : 2, :], node_idx[1:rows:2, :], SpringType.STRUCTURAL, self.dy, True)
        add_group(node_idx[1 : rows - 1 : 2, :], node_idx[2:rows:2, :], SpringType.STRUCTURAL, self.dy, True)

        # 2. Shear springs: main diagonal & anti-diagonal (even/odd rows)
        diag_len = float(np.hypot(self.dx, self.dy))
        add_group(
            node_idx[0 : rows - 1 : 2, :-1],
            node_idx[1:rows:2, 1:],
            SpringType.SHEAR,
            diag_len,
            True,
        )
        add_group(
            node_idx[1 : rows - 1 : 2, :-1],
            node_idx[2:rows:2, 1:],
            SpringType.SHEAR,
            diag_len,
            True,
        )
        add_group(
            node_idx[0 : rows - 1 : 2, 1:],
            node_idx[1:rows:2, :-1],
            SpringType.SHEAR,
            diag_len,
            True,
        )
        add_group(
            node_idx[1 : rows - 1 : 2, 1:],
            node_idx[2:rows:2, :-1],
            SpringType.SHEAR,
            diag_len,
            True,
        )

        # 3. Bend (flexion) springs: skip-one horizontal and vertical
        add_group(node_idx[:, :-2], node_idx[:, 2:], SpringType.BEND, 2.0 * self.dx, False)
        add_group(node_idx[:-2, :], node_idx[2:, :], SpringType.BEND, 2.0 * self.dy, False)

        self.spring_i = np.concatenate(i_list)
        self.spring_j = np.concatenate(j_list)
        self.spring_type = np.concatenate(type_list)
        self.rest_len = np.concatenate(rest_list)
        self.num_springs = int(self.spring_i.size)

        # Mask of structural + shear springs subject to Provot maximum elongation constraint
        self.provot_mask = self.spring_type != int(SpringType.BEND)

        self.update_spring_constants(config)

    def update_spring_constants(self, config: SimulationConfig) -> None:
        """Refresh per-spring stiffness and dashpot damping coefficients from config."""
        k_base = float(config.stiffness)
        k_map = np.array(
            [
                k_base,
                k_base * float(config.shear_stiffness_ratio),
                k_base * float(config.bend_stiffness_ratio),
            ],
            dtype=np.float64,
        )
        self.spring_k = k_map[self.spring_type]
        particle_mass = float(config.total_mass) / self.num_particles
        zeta = max(0.0, float(config.spring_damping_ratio))
        self.spring_c = 2.0 * zeta * np.sqrt(self.spring_k * particle_mass)

    def _build_triangles_and_edges(self) -> None:
        """Build triangle connectivity (2 per quad cell) and adjacent triangle pairs for fold angle metrics."""
        rows, cols = self.rows, self.cols
        r_grid, c_grid = np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij")
        p00 = (r_grid * cols + c_grid).ravel()
        p01 = (r_grid * cols + (c_grid + 1)).ravel()
        p10 = ((r_grid + 1) * cols + c_grid).ravel()
        p11 = ((r_grid + 1) * cols + (c_grid + 1)).ravel()

        # Counter-clockwise winding when viewed from +Z (vertical orientation)
        t1 = np.stack([p00, p10, p11], axis=1)
        t2 = np.stack([p00, p11, p01], axis=1)
        self.triangles = np.empty((2 * p00.size, 3), dtype=np.int32)
        self.triangles[0::2] = t1
        self.triangles[1::2] = t2

        # Build pairs of adjacent triangles across shared edges for dihedral fold angle statistics
        ncells_c = cols - 1
        cell_ids = np.arange(p00.size).reshape(rows - 1, cols - 1)
        # Diagonal inside each quad: t1 (2*cell) and t2 (2*cell + 1)
        diag_t1 = (2 * cell_ids).ravel()
        diag_t2 = (2 * cell_ids + 1).ravel()
        # Horizontal shared edge between cell (r, c) bottom? Wait:
        # t1 = (p00, p10, p11) has left edge (p00,p10) and bottom edge (p10,p11)
        # t2 = (p00, p11, p01) has top edge (p00,p01) and right edge (p11,p01)
        # Shared vertical grid edge between cell (r, c) right [t2] and cell (r, c+1) left [t1]:
        vert_t1 = (2 * cell_ids[:, :-1] + 1).ravel()
        vert_t2 = (2 * cell_ids[:, 1:]).ravel()
        # Shared horizontal grid edge between cell (r, c) bottom [t1] and cell (r+1, c) top [t2]:
        horz_t1 = (2 * cell_ids[:-1, :]).ravel()
        horz_t2 = (2 * cell_ids[1:, :] + 1).ravel()

        self.adj_tri_a = np.concatenate([diag_t1, vert_t1, horz_t1]).astype(np.int32)
        self.adj_tri_b = np.concatenate([diag_t2, vert_t2, horz_t2]).astype(np.int32)
        _ = ncells_c

    def reset_state(self, config: SimulationConfig) -> None:
        """Initialize particle positions, zero velocities, and apply preset pinning."""
        cx, cy, cz = config.origin_center
        u = np.linspace(-0.5 * self.width, 0.5 * self.width, self.cols)
        v = np.linspace(0.5 * self.height, -0.5 * self.height, self.rows)
        uu, vv = np.meshgrid(u, v, indexing="xy")  # shape (rows, cols)

        pos_grid = np.zeros((self.rows, self.cols, 3), dtype=np.float64)
        if config.orientation == "horizontal":
            # Flat horizontal sheet in XZ plane at height cy
            pos_grid[:, :, 0] = cx + uu
            pos_grid[:, :, 1] = cy
            pos_grid[:, :, 2] = cz - vv
        else:
            # Vertical hanging sheet in XY plane, with optional slight tilt/offset along Z
            row_frac = np.linspace(0.0, 1.0, self.rows)[:, None]
            pos_grid[:, :, 0] = cx + uu
            pos_grid[:, :, 1] = cy + vv
            pos_grid[:, :, 2] = cz + float(config.initial_z_offset) * row_frac

        self.pos[:] = pos_grid.reshape(-1, 3)
        self.vel.fill(0.0)
        self.prev_pos = None

        particle_mass = float(config.total_mass) / self.num_particles
        self.mass.fill(particle_mass)
        self.update_spring_constants(config)
        self.apply_pin_mode(config.pin_mode)

    def apply_pin_mode(self, pin_mode: PinMode) -> None:
        """Apply a preset pinning mask and refresh inverse masses."""
        self.pinned.fill(False)
        if pin_mode == PinMode.TOP_CORNERS:
            self.pinned[self.idx(0, 0)] = True
            self.pinned[self.idx(0, self.cols - 1)] = True
        elif pin_mode == PinMode.TOP_ROW:
            for c in range(self.cols):
                self.pinned[self.idx(0, c)] = True
        elif pin_mode == PinMode.LEFT_EDGE:
            for r in range(self.rows):
                self.pinned[self.idx(r, 0)] = True
        elif pin_mode == PinMode.FOUR_CORNERS:
            self.pinned[self.idx(0, 0)] = True
            self.pinned[self.idx(0, self.cols - 1)] = True
            self.pinned[self.idx(self.rows - 1, 0)] = True
            self.pinned[self.idx(self.rows - 1, self.cols - 1)] = True

        self.pin_positions[:] = self.pos
        self._refresh_inv_mass()

    def set_particle_pinned(self, particle_idx: int, pinned: bool) -> None:
        """Pin or unpin an individual particle at its current position."""
        self.pinned[particle_idx] = bool(pinned)
        if pinned:
            self.pin_positions[particle_idx] = self.pos[particle_idx]
            self.vel[particle_idx] = 0.0
        self._refresh_inv_mass()

    def _refresh_inv_mass(self) -> None:
        self.inv_mass = np.where(self.pinned, 0.0, 1.0 / self.mass)

    def enforce_pins(self) -> None:
        """Clamp pinned particles to their fixed anchor positions and zero velocity."""
        if np.any(self.pinned):
            self.pos[self.pinned] = self.pin_positions[self.pinned]
            self.vel[self.pinned] = 0.0
            if self.prev_pos is not None:
                self.prev_pos[self.pinned] = self.pin_positions[self.pinned]

    def compute_face_normals(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return unit face normals (T, 3) and triangle areas (T,)."""
        v0 = self.pos[self.triangles[:, 0]]
        v1 = self.pos[self.triangles[:, 1]]
        v2 = self.pos[self.triangles[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        dbl_area = np.linalg.norm(cross, axis=1)
        areas = 0.5 * dbl_area
        normals = cross / np.maximum(dbl_area[:, None], 1e-12)
        return normals, areas

    def compute_vertex_normals(self) -> np.ndarray:
        """Return smooth area-weighted unit vertex normals (N, 3)."""
        v0 = self.pos[self.triangles[:, 0]]
        v1 = self.pos[self.triangles[:, 1]]
        v2 = self.pos[self.triangles[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)

        v_normals = np.zeros_like(self.pos)
        for corner in range(3):
            idx = self.triangles[:, corner]
            for axis in range(3):
                v_normals[:, axis] += np.bincount(idx, weights=cross[:, axis], minlength=self.num_particles)
        norms = np.linalg.norm(v_normals, axis=1, keepdims=True)
        return v_normals / np.maximum(norms, 1e-12)

    def compute_spring_strain_stats(self, structural_and_shear_only: bool = True) -> Dict[str, float]:
        """Compute relative spring elongation statistics (in percent)."""
        mask = self.provot_mask if structural_and_shear_only else np.ones(self.num_springs, dtype=bool)
        diff = self.pos[self.spring_j[mask]] - self.pos[self.spring_i[mask]]
        lengths = np.linalg.norm(diff, axis=1)
        rel_strain = (lengths - self.rest_len[mask]) / self.rest_len[mask]
        elongation_pct = np.maximum(0.0, rel_strain) * 100.0
        return {
            "max_elongation_pct": float(np.max(elongation_pct)),
            "mean_elongation_pct": float(np.mean(elongation_pct)),
            "p95_elongation_pct": float(np.percentile(elongation_pct, 95)),
        }

    def compute_curvature_metrics(self) -> Dict[str, float]:
        """Compute quantitative mesh curvature, dihedral fold angle, and silhouette smoothness statistics."""
        pos_grid = self.pos.reshape(self.rows, self.cols, 3)
        v_normals = self.compute_vertex_normals().reshape(self.rows, self.cols, 3)

        # 1. Scale-invariant discrete mean curvature |H| (1/m) on interior grid vertices
        d2_r = (pos_grid[:-2, 1:-1] - 2.0 * pos_grid[1:-1, 1:-1] + pos_grid[2:, 1:-1]) / (self.dy**2)
        d2_c = (pos_grid[1:-1, :-2] - 2.0 * pos_grid[1:-1, 1:-1] + pos_grid[1:-1, 2:]) / (self.dx**2)
        laplacian = d2_r + d2_c
        mean_curv = 0.5 * np.abs(np.sum(laplacian * v_normals[1:-1, 1:-1], axis=-1))

        # 2. Dihedral fold angles (degrees) across adjacent triangles
        face_normals, _ = self.compute_face_normals()
        dots = np.sum(face_normals[self.adj_tri_a] * face_normals[self.adj_tri_b], axis=1)
        dots = np.clip(dots, -1.0, 1.0)
        dihedral_deg = np.degrees(np.arccos(dots))

        # 3. Boundary silhouette turning angle (degrees) along the 4 outer edges
        edges = [
            pos_grid[0, :],
            pos_grid[-1, :],
            pos_grid[:, 0],
            pos_grid[:, -1],
        ]
        turn_angles: List[np.ndarray] = []
        for chain in edges:
            seg1 = chain[1:-1] - chain[:-2]
            seg2 = chain[2:] - chain[1:-1]
            n1 = seg1 / np.maximum(np.linalg.norm(seg1, axis=1, keepdims=True), 1e-12)
            n2 = seg2 / np.maximum(np.linalg.norm(seg2, axis=1, keepdims=True), 1e-12)
            cos_turn = np.clip(np.sum(n1 * n2, axis=1), -1.0, 1.0)
            turn_angles.append(np.degrees(np.arccos(cos_turn)))
        all_turns = np.concatenate(turn_angles)

        strain_stats = self.compute_spring_strain_stats(structural_and_shear_only=True)

        return {
            "mean_curvature_avg": float(np.mean(mean_curv)),
            "mean_curvature_std": float(np.std(mean_curv)),
            "mean_curvature_p95": float(np.percentile(mean_curv, 95)),
            "dihedral_deg_mean": float(np.mean(dihedral_deg)),
            "dihedral_deg_p95": float(np.percentile(dihedral_deg, 95)),
            "dihedral_deg_max": float(np.max(dihedral_deg)),
            "fold_edge_ratio_gt15deg": float(np.mean(dihedral_deg > 15.0)),
            "boundary_turn_deg_mean": float(np.mean(all_turns)),
            "boundary_turn_deg_p95": float(np.percentile(all_turns, 95)),
            **strain_stats,
        }
