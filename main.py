"""Entry point for the interactive 3D Mass-Spring Cloth Simulator."""

from __future__ import annotations

import argparse
import os

from cloth_sim.config import IntegratorType, SceneType


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive 3D Mass-Spring Cloth Simulation System")
    parser.add_argument(
        "--scene",
        type=str,
        default=SceneType.PINNED_CURTAIN.value,
        choices=[s.value for s in SceneType],
        help="Initial simulation scene preset",
    )
    parser.add_argument(
        "--integrator",
        type=str,
        default=IntegratorType.SEMI_IMPLICIT_EULER.value,
        choices=[i.value for i in IntegratorType],
        help="Initial numerical time-integration scheme",
    )
    parser.add_argument("--rows", type=int, default=20, help="Cloth grid rows (M)")
    parser.add_argument("--cols", type=int, default=20, help="Cloth grid columns (N)")
    parser.add_argument("--stiffness", type=float, default=None, help="Override base spring stiffness k (N/m)")
    parser.add_argument("--width", type=int, default=1280, help="Window width in pixels")
    parser.add_argument("--height", type=int, default=780, help="Window height in pixels")
    parser.add_argument(
        "--headless-frames",
        type=int,
        default=None,
        help="Run N frames headlessly with dummy video driver for automated testing",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.headless_frames is not None:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    from cloth_sim.renderer3d import InteractiveClothApp

    scene = SceneType(args.scene)
    app = InteractiveClothApp(width=args.width, height=args.height, scene=scene)
    if args.rows != 20 or args.cols != 20:
        app.sim.config.rows = args.rows
        app.sim.config.cols = args.cols
        app.sim.reset()
    app._switch_integrator(IntegratorType(args.integrator))
    if args.stiffness is not None:
        app.sim.set_stiffness(args.stiffness)

    app.run(max_frames=args.headless_frames)


if __name__ == "__main__":
    main()
