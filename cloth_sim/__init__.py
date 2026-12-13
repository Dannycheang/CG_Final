"""Mass-Spring Cloth Simulation System.

Implements an M x N mass-spring cloth model with structural, shear, and bend springs,
Provot (1995) deformation constraints, ground/sphere/table collisions, aerodynamic wind,
and four numerical time-integration schemes:
  1. Explicit (Forward) Euler
  2. Semi-Implicit (Symplectic) Euler
  3. Position Verlet
  4. Implicit (Backward) Euler with Baraff-Witkin Conjugate Gradient (CG) solver
"""

from .config import IntegratorType, PinMode, SceneType, SimulationConfig
from .mesh import ClothMesh, SpringType
from .simulator import ClothSimulator

__all__ = [
    "ClothMesh",
    "ClothSimulator",
    "IntegratorType",
    "PinMode",
    "SceneType",
    "SimulationConfig",
    "SpringType",
]
