"""Render an HD multi-scene demonstration video (MP4 + GIF preview) of the 3D Cloth Simulator."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import imageio.v2 as imageio
import numpy as np
import pygame

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cloth_sim.config import IntegratorType, SceneType
from cloth_sim.renderer3d import ClothRenderer3D
from cloth_sim.simulator import ClothSimulator

DEMO_DIR = ROOT_DIR / "demo"


def render_demo() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    pygame.init()

    width, height = 960, 540
    fps = 30
    surf = pygame.Surface((width, height))
    renderer = ClothRenderer3D(width=width, height=height, show_sidebar=False)

    mp4_path = DEMO_DIR / "cloth_simulation_demo.mp4"
    gif_path = DEMO_DIR / "demo_preview.gif"

    gif_frames = []
    writer = imageio.get_writer(str(mp4_path), fps=fps, codec="libx264", quality=8, macro_block_size=1)

    try:
        # --- Act 1: Pinned Curtain + Sphere + Interactive Pull & Release (110 frames) ---
        print("Rendering Act 1: Pinned Curtain + Sphere + Interactive Drag...")
        sim = ClothSimulator(scene=SceneType.PINNED_CURTAIN)
        sim.set_integrator(IntegratorType.SEMI_IMPLICIT_EULER)
        sim.config.dt = 0.0012
        sim.config.substeps = 20
        renderer.show_strain_heatmap = False
        renderer.show_springs = False
        renderer.camera.pitch = 0.25
        renderer.camera.distance = 2.05
        renderer.camera.target[:] = (0.0, 0.44, 0.0)

        grab_idx = sim.mesh.idx(12, 10)
        for f in range(110):
            if f == 32:
                sim.start_drag(grab_idx, sim.mesh.pos[grab_idx] + np.array([0.16, 0.10, 0.34]))
            elif 32 < f < 65:
                sim.update_drag(np.array([0.18 * np.sin(0.08 * f), 0.52, 0.36]))
            elif f == 65:
                sim.end_drag()

            ms = sim.step_frame()
            renderer.camera.yaw = 0.42 + 0.004 * f
            banner = "Scene 1: Pinned Cloth + Sphere + Interactive Pull (Semi-Implicit Euler)"
            renderer.render_scene(surf, sim, fps=min(240.0, 1000.0 / max(ms, 0.5)), banner_text=banner)
            frame = np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2))
            writer.append_data(frame)
            if f % 4 == 0:
                gif_frames.append(frame[::2, ::2])

        # --- Act 2: Sphere Drape with Strain Heatmap & Verlet Integration (105 frames) ---
        print("Rendering Act 2: Sphere Drape + Strain Heatmap (Verlet)...")
        sim = ClothSimulator(scene=SceneType.SPHERE_DRAPE)
        sim.config.rows = 26
        sim.config.cols = 26
        sim.reset()
        sim.set_integrator(IntegratorType.VERLET)
        sim.config.dt = 0.0009
        sim.config.substeps = 24
        renderer.show_strain_heatmap = True
        renderer.camera.pitch = 0.43
        renderer.camera.distance = 1.82
        renderer.camera.target[:] = (0.0, 0.33, 0.0)

        for f in range(105):
            ms = sim.step_frame()
            renderer.camera.yaw = 0.45 + 0.007 * f
            banner = "Scene 2: 26x26 Sphere Drape & Strain Heatmap (Verlet + Provot 10%)"
            renderer.render_scene(surf, sim, fps=min(240.0, 1000.0 / max(ms, 0.5)), banner_text=banner)
            frame = np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2))
            writer.append_data(frame)
            if f % 4 == 0:
                gif_frames.append(frame[::2, ::2])

        # --- Act 3: Table-Edge Drape with Large-Step Implicit Euler CG (105 frames) ---
        print("Rendering Act 3: Table-Edge Drape (Large-Step Implicit Euler CG)...")
        sim = ClothSimulator(scene=SceneType.TABLE_DRAPE)
        sim.config.rows = 24
        sim.config.cols = 24
        sim.reset()
        sim.set_integrator(IntegratorType.IMPLICIT_EULER)
        sim.config.stiffness = 1800.0
        sim.mesh.update_spring_constants(sim.config)
        sim.config.dt = 0.011  # Large 11 ms time step at k = 1800 N/m!
        sim.config.substeps = 2
        renderer.show_strain_heatmap = False
        renderer.camera.pitch = 0.45
        renderer.camera.distance = 1.88
        renderer.camera.target[:] = (0.0, 0.30, 0.0)

        for f in range(105):
            ms = sim.step_frame()
            renderer.camera.yaw = 0.52 + 0.007 * f
            banner = "Scene 3: Table-Edge Drape at k=1800 N/m, dt=11 ms (Implicit Euler CG)"
            renderer.render_scene(surf, sim, fps=min(240.0, 1000.0 / max(ms, 0.5)), banner_text=banner)
            frame = np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2))
            writer.append_data(frame)
            if f % 4 == 0:
                gif_frames.append(frame[::2, ::2])

        # --- Act 4: Flag Billowing in Turbulent Aerodynamic Wind (105 frames) ---
        print("Rendering Act 4: Flag in Turbulent Wind...")
        sim = ClothSimulator(scene=SceneType.WIND_FLAG)
        sim.config.rows = 22
        sim.config.cols = 26
        sim.reset()
        sim.set_integrator(IntegratorType.SEMI_IMPLICIT_EULER)
        sim.config.dt = 0.0010
        sim.config.substeps = 22
        renderer.camera.pitch = 0.20
        renderer.camera.distance = 2.08
        renderer.camera.target[:] = (0.05, 0.56, 0.0)

        for f in range(105):
            ms = sim.step_frame()
            renderer.camera.yaw = 0.32 + 0.004 * f
            banner = "Scene 4: Aerodynamic Wind & Gust Billowing (22x26 Cloth Mesh)"
            renderer.render_scene(surf, sim, fps=min(240.0, 1000.0 / max(ms, 0.5)), banner_text=banner)
            frame = np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2))
            writer.append_data(frame)
            if f % 4 == 0:
                gif_frames.append(frame[::2, ::2])
    finally:
        writer.close()

    imageio.mimsave(str(gif_path), gif_frames, duration=120, loop=0)
    print(f"Saved HD demo video to {mp4_path} ({mp4_path.stat().st_size / 1024:.1f} KB)")
    print(f"Saved animated GIF preview to {gif_path} ({gif_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    render_demo()
