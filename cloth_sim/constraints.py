"""Provot (1995) iterative deformation constraints to prevent super-elastic stretching."""

from __future__ import annotations

import numpy as np

from .config import SimulationConfig
from .mesh import ClothMesh


def enforce_provot_constraints(
    mesh: ClothMesh,
    config: SimulationConfig,
    dt: float,
    update_velocity: bool = True,
    locked_mask: np.ndarray | None = None,
) -> None:
    """Enforce maximum spring elongation threshold tau (e.g., 10%) via colored Gauss-Seidel projection.

    Follows Provot (1995), 'Deformation constraints in a mass-spring model to describe rigid
    cloth behavior':
      - If a structural or shear spring exceeds (1 + tau) * L0:
        - If both endpoints are free, move each halfway toward the other.
        - If one endpoint is pinned/locked, move the free endpoint by the full excess.
        - If both endpoints are pinned/locked, do nothing.
    """
    if not config.provot_enabled or config.provot_iterations <= 0:
        return

    max_ratio = 1.0 + float(config.provot_max_stretch)
    fixed = mesh.pinned if locked_mask is None else (mesh.pinned | locked_mask)
    pos_before = mesh.pos.copy() if update_velocity else None

    for _ in range(int(config.provot_iterations)):
        for ci, cj, rest_l in mesh.color_batches:
            diff = mesh.pos[cj] - mesh.pos[ci]
            dist = np.sqrt(diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1] + diff[:, 2] * diff[:, 2])
            max_len = max_ratio * rest_l
            over = dist > max_len
            if not np.any(over):
                continue

            oi = ci[over]
            oj = cj[over]
            o_diff = diff[over]
            o_dist = dist[over]
            o_excess = o_dist - max_len[over]
            direction = o_diff / np.maximum(o_dist[:, None], 1e-12)

            fi = fixed[oi]
            fj = fixed[oj]

            # Weights (wi moves + along i->j, wj moves - along i->j)
            both_free = (~fi) & (~fj)
            only_i_free = (~fi) & fj
            only_j_free = fi & (~fj)

            wi = np.where(both_free, 0.5, np.where(only_i_free, 1.0, 0.0))
            wj = np.where(both_free, 0.5, np.where(only_j_free, 1.0, 0.0))

            corr = o_excess[:, None] * direction
            # Because each color batch is strictly vertex-disjoint, direct indexed assignment is race-free
            mesh.pos[oi] += wi[:, None] * corr
            mesh.pos[oj] -= wj[:, None] * corr

    mesh.enforce_pins()

    # PBD-consistent velocity update (Muller et al. 2007 [3]): add constraint impulse delta_x / dt
    if update_velocity and pos_before is not None and dt > 0.0:
        mesh.vel += (mesh.pos - pos_before) / dt
        mesh.enforce_pins()
