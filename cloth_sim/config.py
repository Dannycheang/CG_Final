"""Configuration dataclasses and enumerations for the cloth simulation system."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Tuple


class SpringType(int, Enum):
    """Spring categories matching Figure 1 of the project brief."""

    STRUCTURAL = 0
    SHEAR = 1
    BEND = 2


class IntegratorType(str, Enum):
    """Supported numerical time-integration schemes."""

    EXPLICIT_EULER = "explicit_euler"
    SEMI_IMPLICIT_EULER = "semi_implicit_euler"
    VERLET = "verlet"
    IMPLICIT_EULER = "implicit_euler"

    @property
    def label(self) -> str:
        labels = {
            IntegratorType.EXPLICIT_EULER: "Explicit Euler",
            IntegratorType.SEMI_IMPLICIT_EULER: "Semi-Implicit Euler",
            IntegratorType.VERLET: "Verlet",
            IntegratorType.IMPLICIT_EULER: "Implicit Euler (CG)",
        }
        return labels[self]


class SceneType(str, Enum):
    """Built-in interactive and experimental simulation scenes."""

    PINNED_CURTAIN = "pinned_curtain"
    SPHERE_DRAPE = "sphere_drape"
    TABLE_DRAPE = "table_drape"
    WIND_FLAG = "wind_flag"

    @property
    def label(self) -> str:
        labels = {
            SceneType.PINNED_CURTAIN: "Pinned Curtain + Sphere",
            SceneType.SPHERE_DRAPE: "Sphere Drape",
            SceneType.TABLE_DRAPE: "Table Edge Drape",
            SceneType.WIND_FLAG: "Flag in Wind",
        }
        return labels[self]


class PinMode(str, Enum):
    """Preset particle pinning configurations."""

    NONE = "none"
    TOP_CORNERS = "top_corners"
    TOP_ROW = "top_row"
    LEFT_EDGE = "left_edge"
    FOUR_CORNERS = "four_corners"


@dataclass
class SphereObstacle:
    """3D sphere collision primitive."""

    enabled: bool = True
    center: Tuple[float, float, float] = (0.0, 0.35, 0.0)
    radius: float = 0.22
    friction: float = 0.35


@dataclass
class TableObstacle:
    """Rounded-edge rectangular table obstacle for table-edge drape studies."""

    enabled: bool = False
    center: Tuple[float, float, float] = (0.0, 0.28, 0.0)
    half_extents: Tuple[float, float, float] = (0.24, 0.26, 0.24)
    bevel_radius: float = 0.025
    friction: float = 0.45


@dataclass
class SimulationConfig:
    """Complete physical and numerical parameters for a cloth simulation."""

    # Cloth discretization & geometry
    rows: int = 20
    cols: int = 20
    width: float = 1.0
    height: float = 1.0
    total_mass: float = 0.40  # kg (400 g/m^2 medium-heavy fabric)

    # Initial pose & pinning
    orientation: str = "vertical"  # "vertical" (XY plane) or "horizontal" (XZ plane)
    origin_center: Tuple[float, float, float] = (0.0, 0.72, 0.0)
    initial_z_offset: float = 0.02  # small offset to trigger natural 3D out-of-plane motion
    pin_mode: PinMode = PinMode.TOP_CORNERS

    # Spring stiffness & ratios (Hooke's law, N/m)
    stiffness: float = 300.0
    shear_stiffness_ratio: float = 0.50
    bend_stiffness_ratio: float = 0.20

    # Damping parameters
    spring_damping_ratio: float = 0.03  # dimensionless critical damping fraction zeta: c = 2*zeta*sqrt(k*m)
    viscous_damping: float = 1.2  # nodal air drag rate gamma (1/s), F_visc = -gamma * m * v

    # External forces
    gravity: Tuple[float, float, float] = (0.0, -9.81, 0.0)
    wind_enabled: bool = False
    wind_velocity: Tuple[float, float, float] = (3.8, 0.4, 2.6)
    wind_turbulence: float = 1.6
    wind_drag_coeff: float = 0.35

    # Time integration
    integrator: IntegratorType = IntegratorType.SEMI_IMPLICIT_EULER
    dt: float = 0.001  # seconds per physics step (within CFL limit for default k <= 450 N/m)
    substeps: int = 10  # physics steps per rendered frame (~10 ms sim time/frame)

    # Implicit CG solver parameters (Baraff & Witkin 1998)
    cg_max_iters: int = 60
    cg_tol: float = 1e-5
    implicit_spd_clamp: bool = True

    # Provot (1995) deformation constraint
    provot_enabled: bool = True
    provot_max_stretch: float = 0.10  # 10% maximum spring elongation
    provot_iterations: int = 6

    # Collisions
    ground_enabled: bool = True
    ground_y: float = 0.0
    ground_friction: float = 0.40
    cloth_thickness: float = 0.012  # collision offset preventing chord sagitta & z-fighting
    sphere: SphereObstacle = field(default_factory=SphereObstacle)
    table: TableObstacle = field(default_factory=TableObstacle)

    # Blow-up threshold for automated stability detection
    blowup_position_limit: float = 50.0
    blowup_energy_limit: float = 1e6


def make_scene_config(scene: SceneType, rows: int = 20, cols: int = 20) -> SimulationConfig:
    """Create a curated SimulationConfig preset for a given scene."""
    if scene == SceneType.PINNED_CURTAIN:
        return SimulationConfig(
            rows=rows,
            cols=cols,
            orientation="vertical",
            origin_center=(0.0, 0.78, 0.0),
            initial_z_offset=0.14,
            pin_mode=PinMode.TOP_CORNERS,
            stiffness=300.0,
            viscous_damping=1.2,
            wind_enabled=False,
            sphere=SphereObstacle(enabled=True, center=(0.0, 0.42, 0.0), radius=0.19, friction=0.30),
            table=TableObstacle(enabled=False),
        )
    if scene == SceneType.SPHERE_DRAPE:
        return SimulationConfig(
            rows=rows,
            cols=cols,
            orientation="horizontal",
            origin_center=(0.0, 0.78, 0.0),
            initial_z_offset=0.0,
            pin_mode=PinMode.NONE,
            stiffness=400.0,
            bend_stiffness_ratio=0.12,
            viscous_damping=2.2,
            wind_enabled=False,
            sphere=SphereObstacle(enabled=True, center=(0.0, 0.50, 0.0), radius=0.21, friction=0.55),
            table=TableObstacle(enabled=False),
        )
    if scene == SceneType.TABLE_DRAPE:
        return SimulationConfig(
            rows=rows,
            cols=cols,
            orientation="horizontal",
            origin_center=(0.0, 0.70, 0.0),
            initial_z_offset=0.0,
            pin_mode=PinMode.NONE,
            stiffness=450.0,
            bend_stiffness_ratio=0.10,
            viscous_damping=2.4,
            wind_enabled=False,
            sphere=SphereObstacle(enabled=False),
            table=TableObstacle(
                enabled=True,
                center=(0.0, 0.28, 0.0),
                half_extents=(0.22, 0.26, 0.22),
                bevel_radius=0.02,
                friction=0.60,
            ),
        )
    if scene == SceneType.WIND_FLAG:
        return SimulationConfig(
            rows=rows,
            cols=cols,
            width=1.15,
            height=0.80,
            orientation="vertical",
            origin_center=(0.0, 0.78, 0.0),
            initial_z_offset=0.01,
            pin_mode=PinMode.LEFT_EDGE,
            stiffness=450.0,
            viscous_damping=0.85,
            wind_enabled=True,
            wind_velocity=(5.2, 0.5, 2.2),
            wind_turbulence=2.4,
            wind_drag_coeff=0.45,
            sphere=SphereObstacle(enabled=False),
            table=TableObstacle(enabled=False),
        )
    raise ValueError(f"Unsupported scene type: {scene}")
