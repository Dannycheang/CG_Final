"""Generate all publication-quality figures (PNG + PDF) from experimental datasets."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pygame

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cloth_sim.config import IntegratorType, SceneType, make_scene_config
from cloth_sim.renderer3d import ClothRenderer3D
from cloth_sim.simulator import ClothSimulator

DATA_DIR = ROOT_DIR / "results" / "data"
FIG_DIR = ROOT_DIR / "results" / "figures"

PALETTE = {
    "explicit_euler": "#D94841",
    "semi_implicit_euler": "#2B7BBA",
    "verlet": "#2CA25F",
    "implicit_euler": "#7B4EA3",
}
MARKERS = {
    "explicit_euler": "X",
    "semi_implicit_euler": "o",
    "verlet": "s",
    "implicit_euler": "^",
}


def setup_mpl_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "legend.fontsize": 9.2,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"  Saved {stem}.png / .pdf")


def plot_fig2_stability_comparison() -> None:
    df_dt = pd.read_csv(DATA_DIR / "exp1_max_stable_dt.csv")
    df_en = pd.read_csv(DATA_DIR / "exp1_energy_timeseries.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Panel (a): Max stable dt vs k
    for scheme in IntegratorType:
        sub = df_dt[df_dt["integrator"] == scheme.value].sort_values("stiffness_N_per_m")
        y_vals = np.maximum(sub["max_stable_dt_ms"].to_numpy(), 0.025)
        lw = 3.4 if scheme == IntegratorType.SEMI_IMPLICIT_EULER else 2.0
        ls = "--" if scheme == IntegratorType.VERLET else "-"
        ms = 8.0 if scheme == IntegratorType.SEMI_IMPLICIT_EULER else 5.8
        ax1.plot(
            sub["stiffness_N_per_m"],
            y_vals,
            label=scheme.label,
            color=PALETTE[scheme.value],
            marker=MARKERS[scheme.value],
            linewidth=lw,
            linestyle=ls,
            markersize=ms,
        )

    # Theoretical k^{-1/2} reference slope
    k_ref = np.array([100.0, 10000.0])
    dt_ref = 3.2 * (k_ref / 100.0) ** (-0.5)
    ax1.plot(k_ref, dt_ref, "k:", linewidth=1.4, alpha=0.7, label=r"Theory slope $\propto k^{-1/2}$")
    ax1.axhline(16.67, color="#555555", linestyle="-.", linewidth=1.1, alpha=0.75, label="60 FPS single-step (16.7 ms)")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_ylim(0.02, 42.0)
    ax1.set_xlabel("Spring Stiffness $k$ (N/m)")
    ax1.set_ylabel(r"Maximum Stable Time Step $\Delta t_{\max}$ (ms)")
    ax1.set_title("(a) Maximum Stable Time Step vs. Spring Stiffness")
    ax1.legend(loc="lower left", framealpha=0.92)

    # Panel (b): Conservative mechanical energy drift E(t) - E(0)
    for scheme in IntegratorType:
        sub = df_en[df_en["integrator"] == scheme.value].sort_values("time_s")
        ax2.plot(
            sub["time_s"],
            sub["energy_drift_J"],
            label=scheme.label,
            color=PALETTE[scheme.value],
            linewidth=2.1,
        )

    ax2.axhline(0.0, color="black", linewidth=0.9, alpha=0.5)
    ax2.set_ylim(-0.65, 1.45)
    ax2.set_xlim(0.0, 1.2)
    ax2.set_xlabel("Simulation Time $t$ (s)")
    ax2.set_ylabel(r"Mechanical Energy Drift $\Delta E(t) = E(t) - E(0)$ (J)")
    ax2.set_title(r"(b) Undamped Energy Drift ($20\times 20$, $k=400$ N/m, $\Delta t=1.0$ ms)")
    ax2.annotate(
        "Explicit Euler blows up\n(exponential energy gain)",
        xy=(0.015, 1.15),
        xytext=(0.20, 1.02),
        arrowprops=dict(arrowstyle="->", color=PALETTE["explicit_euler"], lw=1.6),
        fontsize=9.2,
        color=PALETTE["explicit_euler"],
        fontweight="bold",
    )
    ax2.legend(loc="lower right", framealpha=0.92)

    fig.tight_layout()
    save_both(fig, "fig2_exp1_stability_comparison")


def plot_fig3_phase_heatmaps() -> None:
    df = pd.read_csv(DATA_DIR / "exp1_phase_grid.csv")
    ks = sorted(df["stiffness_N_per_m"].unique())
    dts = sorted(df["dt_ms"].unique())

    fig, axes = plt.subplots(1, 4, figsize=(14.2, 3.7), sharey=True)
    cmap = matplotlib.colors.ListedColormap(["#FADBD8", "#D4EFDF"])

    for ax, scheme in zip(axes, IntegratorType):
        sub = df[df["integrator"] == scheme.value]
        pivot_ok = sub.pivot(index="dt_ms", columns="stiffness_N_per_m", values="stable").loc[dts, ks]
        pivot_dr = sub.pivot(index="dt_ms", columns="stiffness_N_per_m", values="energy_drift_J").loc[dts, ks]

        ax.imshow(pivot_ok.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto", origin="lower")
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([f"{int(k)}" if k < 1000 else f"{int(k//1000)}k" for k in ks])
        ax.set_yticks(range(len(dts)))
        ax.set_yticklabels([f"{d:g}" for d in dts])
        ax.set_xlabel("Stiffness $k$ (N/m)")
        if ax is axes[0]:
            ax.set_ylabel(r"Time Step $\Delta t$ (ms)")
        stable_pct = 100.0 * float(np.mean(pivot_ok.to_numpy()))
        ax.set_title(f"{scheme.label}\n({stable_pct:.0f}% stable)")
        ax.grid(False)

        for r_i in range(len(dts)):
            for c_i in range(len(ks)):
                ok = int(pivot_ok.iloc[r_i, c_i])
                dr = float(pivot_dr.iloc[r_i, c_i])
                txt = "OK" if ok else "X"
                col = "#196F3D" if ok else "#943126"
                _ = dr
                ax.text(c_i, r_i, txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color=col)

    fig.suptitle("Experiment 1: Stability Phase Maps Across Stiffness $k$ and Time Step $\\Delta t$", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_both(fig, "fig3_exp1_phase_heatmaps")


def _render_offscreen_sim_rgb(sim: ClothSimulator, width: int, height: int, pitch: float, yaw: float, dist: float, target: tuple, banner: str = "") -> np.ndarray:
    pygame.init()
    surf = pygame.Surface((width, height))
    renderer = ClothRenderer3D(width=width, height=height, show_sidebar=False)
    renderer.camera.pitch = pitch
    renderer.camera.yaw = yaw
    renderer.camera.distance = dist
    renderer.camera.target[:] = target
    # Draw clean 3D frame without huge HUD box, then return RGB
    renderer._draw_background_and_floor(surf, sim.config.ground_y)
    renderer._draw_ground_shadow(surf, sim)
    renderer._ensure_obstacle_meshes(sim)
    # Use render_scene but crop or override HUD cleanly: actually render_scene with custom clean title!
    surf.fill((0, 0, 0))
    renderer.render_scene(surf, sim, fps=60.0, banner_text=banner)
    # Re-render a clean framing without the 5-line telemetry HUD for crisp gallery thumbnails
    surf2 = pygame.Surface((width, height))
    renderer_clean = _render_clean_viewport(renderer, surf2, sim)
    _ = renderer_clean
    arr = pygame.surfarray.array3d(surf2)
    return np.transpose(arr, (1, 0, 2))


def _render_clean_viewport(renderer: ClothRenderer3D, surface: pygame.Surface, sim: ClothSimulator) -> None:
    """Render clean 3D cloth + obstacle + shadow without text HUD overlay for publication figure panels."""
    orig_draw_hud = renderer._draw_viewport_hud
    renderer._draw_viewport_hud = lambda *args, **kwargs: None  # type: ignore[method-assign]
    try:
        renderer.render_scene(surface, sim)
    finally:
        renderer._draw_viewport_hud = orig_draw_hud  # type: ignore[method-assign]


def plot_fig4_drape_renders_grid() -> None:
    meshes = np.load(DATA_DIR / "exp2_drape_meshes.npz")
    df_drape = pd.read_csv(DATA_DIR / "exp2_drape_parameter_study.csv")
    df_res = df_drape[df_drape["study"] == "resolution"]

    resolutions = [10, 20, 30, 40]
    scenes = [
        (SceneType.SPHERE_DRAPE, 0.44, 0.58, 1.62, (0.0, 0.30, 0.0)),
        (SceneType.TABLE_DRAPE, 0.46, 0.64, 1.68, (0.0, 0.27, 0.0)),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(14.0, 7.2))
    for r_idx, (scene, pitch, yaw, dist, tgt) in enumerate(scenes):
        for c_idx, res in enumerate(resolutions):
            cfg = make_scene_config(scene, rows=res, cols=res)
            sim = ClothSimulator(config=cfg, scene=scene)
            sim.mesh.pos[:] = meshes[f"{scene.value}_res{res}_pos"]

            rgb = _render_offscreen_sim_rgb(sim, 540, 420, pitch, yaw, dist, tgt)
            ax = axes[r_idx, c_idx]
            ax.imshow(rgb)
            ax.axis("off")

            row_m = df_res[(df_res["scene"] == scene.value) & (df_res["grid_n"] == res)].iloc[0]
            ax.set_title(
                f"{scene.label} — {res}×{res}\n"
                f"|H|={row_m['mean_curvature_avg']:.1f} m⁻¹, Turn={row_m['boundary_turn_deg_mean']:.1f}°",
                fontsize=9.8,
                pad=5,
            )

    fig.suptitle(
        "Experiment 2: Static Drape Comparison Across Mesh Resolutions (10×10 to 40×40)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    save_both(fig, "fig4_exp2_drape_renders_grid")


def plot_fig5_parameter_metrics() -> None:
    df = pd.read_csv(DATA_DIR / "exp2_drape_parameter_study.csv")
    df_damp = pd.read_csv(DATA_DIR / "exp2_damping_settling.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.8))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # Panel (a): Resolution vs Silhouette turning angle & Dihedral fold angle
    df_res = df[df["study"] == "resolution"]
    for scene, col, mk in [(SceneType.SPHERE_DRAPE, "#2B7BBA", "o"), (SceneType.TABLE_DRAPE, "#D95F02", "s")]:
        sub = df_res[df_res["scene"] == scene.value].sort_values("grid_n")
        ax_a.plot(
            sub["grid_n"],
            sub["boundary_turn_deg_mean"],
            color=col,
            marker=mk,
            linewidth=2.1,
            label=f"{scene.label}: Boundary Turn (°) ↓ smoother",
        )
        ax_a.plot(
            sub["grid_n"],
            sub["dihedral_deg_p95"],
            color=col,
            marker=mk,
            linestyle="--",
            linewidth=1.8,
            alpha=0.82,
            label=f"{scene.label}: 95th-pct Fold Angle (°)",
        )
    ax_a.set_xticks([10, 20, 30, 40])
    ax_a.set_xticklabels(["10×10", "20×20", "30×30", "40×40"])
    ax_a.set_xlabel("Mesh Resolution")
    ax_a.set_ylabel("Angle (degrees)")
    ax_a.set_title("(a) Silhouette Smoothness & Fold Formation vs. Resolution")
    ax_a.legend(fontsize=8.3, loc="best")

    # Panel (b): Bend stiffness ratio vs Mean curvature & Fold edge fraction
    df_bend = df[df["study"] == "bend_stiffness"].sort_values("bend_ratio")
    ax_b_twin = ax_b.twinx()
    l1 = ax_b.plot(
        df_bend["bend_ratio"],
        df_bend["mean_curvature_avg"],
        color="#2CA25F",
        marker="o",
        linewidth=2.2,
        label="Mean Curvature $|H|$ (m⁻¹)",
    )
    l2 = ax_b_twin.plot(
        df_bend["bend_ratio"],
        100.0 * df_bend["fold_edge_ratio_gt15deg"],
        color="#7B4EA3",
        marker="^",
        linestyle="--",
        linewidth=2.1,
        label="Sharp Fold Edges > 15° (%)",
    )
    ax_b.set_xscale("log")
    ax_b.set_xlabel(r"Bending Stiffness Ratio $k_{\mathrm{bend}} / k_{\mathrm{struct}}$")
    ax_b.set_ylabel("Mean Curvature $|H|$ (m⁻¹)", color="#2CA25F")
    ax_b_twin.set_ylabel("Edges with Fold > 15° (%)", color="#7B4EA3")
    ax_b_twin.grid(False)
    ax_b.set_title("(b) Effect of Bending Stiffness on Wrinkle Curvature")
    lines = l1 + l2
    ax_b.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.8)

    # Panel (c): Provot deformation constraint ON vs OFF
    df_prov = df[df["study"] == "provot_comparison"].sort_values("provot_enabled")
    labels_p = ["Provot OFF\n(Super-elastic)", "Provot ON\n(10% Threshold)"]
    x_pos = np.arange(len(df_prov))
    width_b = 0.34
    bars1 = ax_c.bar(
        x_pos - 0.5 * width_b,
        df_prov["max_elongation_pct"],
        width=width_b,
        color="#D94841",
        label="Max Spring Elongation (%)",
    )
    bars2 = ax_c.bar(
        x_pos + 0.5 * width_b,
        df_prov["p95_elongation_pct"],
        width=width_b,
        color="#3B82F6",
        label="95th-Percentile Elongation (%)",
    )
    ax_c.axhline(10.0, color="#111111", linestyle="--", linewidth=1.3, label="Provot Target Threshold (10%)")
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(labels_p)
    ax_c.set_ylabel("Spring Elongation (%)")
    ax_c.set_title("(c) Provot Deformation Constraint Anti-Stretching Effect")
    for bar_group in (bars1, bars2):
        for bar in bar_group:
            h = bar.get_height()
            ax_c.text(bar.get_x() + 0.5 * bar.get_width(), h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8)
    ax_c.set_ylim(0, max(df_prov["max_elongation_pct"]) * 1.22)
    ax_c.legend(fontsize=8.6, loc="upper right")

    # Panel (d): Damping parameter sweep kinetic energy settling
    damp_colors = ["#E66101", "#2B7BBA", "#2CA25F", "#5E3C99"]
    for col, gamma in zip(damp_colors, sorted(df_damp["viscous_damping"].unique())):
        sub = df_damp[df_damp["viscous_damping"] == gamma].sort_values("time_s")
        ax_d.plot(
            sub["time_s"],
            np.maximum(sub["kinetic_energy_J"], 1e-6),
            color=col,
            linewidth=2.0,
            label=rf"$\gamma = {gamma:g}\ \mathrm{{s}}^{{-1}}$",
        )
    ax_d.set_yscale("log")
    ax_d.set_xlabel("Simulation Time $t$ (s)")
    ax_d.set_ylabel("Kinetic Energy $E_{\\mathrm{kin}}(t)$ (J, log scale)")
    ax_d.set_title("(d) Damping Effect on Settling Convergence to Static Drape")
    ax_d.legend(loc="upper right", fontsize=9.0)

    fig.tight_layout()
    save_both(fig, "fig5_exp2_parameter_metrics")


def plot_fig6_performance_benchmark() -> None:
    df = pd.read_csv(DATA_DIR / "exp3_performance_benchmark.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8))

    # Panel (a): Per-step runtime vs particle count N (log-log with fitted scaling exponent)
    for scheme in IntegratorType:
        sub = df[df["integrator"] == scheme.value].sort_values("num_particles")
        n_pts = sub["num_particles"].to_numpy(dtype=float)
        t_step = sub["ms_per_step"].to_numpy(dtype=float)
        # Fit scaling slope on N >= 400 where vectorized asymptotic scaling dominates Python overhead
        mask_fit = n_pts >= 400
        slope, _ = np.polyfit(np.log10(n_pts[mask_fit]), np.log10(t_step[mask_fit]), 1)
        ax1.plot(
            n_pts,
            t_step,
            color=PALETTE[scheme.value],
            marker=MARKERS[scheme.value],
            linewidth=2.2,
            markersize=6.2,
            label=f"{scheme.label} ($O(N^{{{slope:.2f}}})$)",
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Particle Count $N = M \\times M$")
    ax1.set_ylabel("Computation Time per Physics Step (ms)")
    ax1.set_title("(a) Per-Step Runtime Scaling vs. Particle Count")
    ax1.legend(loc="upper left", framealpha=0.92)

    # Panel (b): Effective FPS vs Grid Resolution against 30 FPS & 60 FPS budgets
    for scheme in IntegratorType:
        sub = df[df["integrator"] == scheme.value].sort_values("num_particles")
        sub_tag = "1 large step/frame" if scheme == IntegratorType.IMPLICIT_EULER else "5 substeps/frame"
        ax2.plot(
            sub["num_particles"],
            sub["effective_fps"],
            color=PALETTE[scheme.value],
            marker=MARKERS[scheme.value],
            linewidth=2.2,
            markersize=6.2,
            label=f"{scheme.label} ({sub_tag})",
        )

    ax2.axhline(30.0, color="#D94841", linestyle="--", linewidth=1.6, label="Target Real-Time Budget (30 FPS)")
    ax2.axhline(60.0, color="#2CA25F", linestyle=":", linewidth=1.5, label="Interactive Smooth Budget (60 FPS)")
    ax2.axvline(400.0, color="#666666", linestyle="-.", linewidth=1.1, alpha=0.7)
    ax2.text(425.0, 36.0, "20×20 grid\n(400 pts)", fontsize=8.8, color="#444444")

    ax2.set_yscale("log")
    ax2.set_xlabel("Particle Count $N$")
    ax2.set_ylabel("Effective Physics Frame Rate (FPS, log scale)")
    ax2.set_title("(b) Real-Time Frame Rate Budget Across Resolutions")
    ax2.legend(loc="upper right", fontsize=8.4, framealpha=0.92)

    fig.tight_layout()
    save_both(fig, "fig6_exp3_performance_benchmark")


def plot_fig7_simulator_showcase() -> None:
    """Render a 2x2 showcase of the full Interactive 3D Cloth Simulator interface across all 4 scenes."""
    pygame.init()
    w, h = 1120, 680
    panels = [
        (SceneType.PINNED_CURTAIN, IntegratorType.SEMI_IMPLICIT_EULER, True, False, 140, 0.24, 0.48, 2.05, (0.0, 0.44, 0.0)),
        (SceneType.SPHERE_DRAPE, IntegratorType.VERLET, False, True, 210, 0.42, 0.60, 1.88, (0.0, 0.34, 0.0)),
        (SceneType.TABLE_DRAPE, IntegratorType.IMPLICIT_EULER, False, False, 65, 0.44, 0.65, 1.92, (0.0, 0.31, 0.0)),
        (SceneType.WIND_FLAG, IntegratorType.SEMI_IMPLICIT_EULER, False, False, 150, 0.20, 0.38, 2.10, (0.0, 0.56, 0.0)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.8))
    for ax, (scene, scheme, show_sp, show_hm, n_steps, pitch, yaw, dist, tgt) in zip(axes.ravel(), panels):
        sim = ClothSimulator(scene=scene)
        sim.set_integrator(scheme)
        if scheme == IntegratorType.IMPLICIT_EULER:
            sim.config.dt = 0.006
            sim.config.substeps = 2
            steps_to_run = 100
        else:
            sim.config.dt = 0.001
            sim.config.substeps = 10
            steps_to_run = n_steps * 3
        for _ in range(steps_to_run):
            sim.step()

        surf = pygame.Surface((w, h))
        renderer = ClothRenderer3D(width=w, height=h, show_sidebar=True)
        renderer.show_springs = show_sp
        renderer.show_strain_heatmap = show_hm
        renderer.camera.pitch = pitch
        renderer.camera.yaw = yaw
        renderer.camera.distance = dist
        renderer.camera.target[:] = tgt

        # Build full sidebar preview buttons matching InteractiveClothApp layout
        px = renderer.vp_width + 16
        bw_full = renderer.sidebar_width - 32
        bw_half = (bw_full - 8) // 2
        from cloth_sim.renderer3d import UIButton

        preview_btns = (
            [
                UIButton(
                    pygame.Rect(px, 68 + i * 27, bw_full, 25),
                    f"[{i+1}] {it.label}",
                    lambda: None,
                    lambda s=it: s == scheme,
                )
                for i, it in enumerate(IntegratorType)
            ]
            + [
                UIButton(
                    pygame.Rect(px, 204 + i * 27, bw_full, 25),
                    f"[F{i+1}] {sc.label}",
                    lambda: None,
                    lambda s=sc: s == scene,
                )
                for i, sc in enumerate(SceneType)
            ]
            + [
                UIButton(pygame.Rect(px, 342, bw_half, 25), "[W] Wind", lambda: None, lambda: sim.config.wind_enabled),
                UIButton(
                    pygame.Rect(px + bw_half + 8, 342, bw_half, 25),
                    "[P] Provot 10%",
                    lambda: None,
                    lambda: sim.config.provot_enabled,
                ),
                UIButton(
                    pygame.Rect(px, 374, bw_half, 25),
                    "[O] Obstacle",
                    lambda: None,
                    lambda: sim.config.sphere.enabled or sim.config.table.enabled,
                ),
                UIButton(
                    pygame.Rect(px + bw_half + 8, 374, bw_half, 25),
                    "[G] Ground",
                    lambda: None,
                    lambda: sim.config.ground_enabled,
                ),
                UIButton(
                    pygame.Rect(px, 412, bw_full, 25),
                    f"k = {int(sim.config.stiffness)} N/m",
                    lambda: None,
                    lambda: True,
                ),
                UIButton(pygame.Rect(px, 554, bw_half, 25), "[M] Springs", lambda: None, lambda: show_sp),
                UIButton(
                    pygame.Rect(px + bw_half + 8, 554, bw_half, 25), "[H] Strain Map", lambda: None, lambda: show_hm
                ),
                UIButton(pygame.Rect(px, 588, bw_half, 25), "[Space] Pause", lambda: None, lambda: False),
                UIButton(pygame.Rect(px + bw_half + 8, 588, bw_half, 25), "[S] Step Once", lambda: None, lambda: False),
                UIButton(pygame.Rect(px, 622, bw_full, 28), "[R] Reset Cloth Simulation", lambda: None, lambda: False),
            ]
        )

        fps_est = min(240.0, 1000.0 / max(sim.last_step_ms * sim.config.substeps, 0.5))
        renderer.render_scene(surf, sim, fps=fps_est, buttons=preview_btns)
        rgb = np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2))
        ax.imshow(rgb)
        ax.axis("off")
        mode_note = " (Spring Network Overlay)" if show_sp else (" (Strain Heatmap)" if show_hm else "")
        ax.set_title(f"{scene.label} — {scheme.label}{mode_note}", fontsize=10.5)

    fig.suptitle("Interactive 3D Mass-Spring Cloth Simulator Interface & Built-in Scenes", fontsize=13.2, fontweight="bold", y=0.99)
    fig.tight_layout()
    save_both(fig, "fig7_interactive_simulator_showcase")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_mpl_style()
    print("Generating publication figures...")
    plot_fig2_stability_comparison()
    plot_fig3_phase_heatmaps()
    plot_fig4_drape_renders_grid()
    plot_fig5_parameter_metrics()
    plot_fig6_performance_benchmark()
    plot_fig7_simulator_showcase()
    print(f"All figures generated successfully in {FIG_DIR}")


if __name__ == "__main__":
    main()
