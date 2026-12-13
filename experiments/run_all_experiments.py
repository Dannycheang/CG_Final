"""Reproducible experimental validation suite for the Mass-Spring Cloth Simulation System.

Executes all three experiment groups specified in Section 4 of the Project Brief:
  1. Stability Comparison (max stable dt vs stiffness k = 100..10,000 N/m, energy drift time series, phase map)
  2. Drape Quality & Parameter Study (Sphere & Table-Edge static drape across 10x10..40x40 resolutions,
     bending/structural stiffness, Provot constraint ON/OFF, and damping settling dynamics)
  3. Performance Benchmark (per-step & per-frame runtime and FPS vs particle count N = 100..3,600)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cloth_sim.config import (
    IntegratorType,
    PinMode,
    SceneType,
    SimulationConfig,
    SphereObstacle,
    make_scene_config,
)
from cloth_sim.forces import compute_mechanical_energy
from cloth_sim.simulator import ClothSimulator

DATA_DIR = ROOT_DIR / "results" / "data"


def is_run_stable(
    integrator: IntegratorType,
    stiffness: float,
    dt: float,
    sim_duration: float = 1.0,
    rows: int = 20,
    cols: int = 20,
) -> Tuple[bool, float]:
    """Run a pinned 20x20 cloth for `sim_duration` seconds and return (is_stable, max_energy_drift_J)."""
    cfg = SimulationConfig(
        rows=rows,
        cols=cols,
        orientation="vertical",
        origin_center=(0.0, 0.75, 0.0),
        initial_z_offset=0.16,
        pin_mode=PinMode.TOP_CORNERS,
        stiffness=stiffness,
        spring_damping_ratio=0.008,
        viscous_damping=0.35,
        wind_enabled=False,
        provot_enabled=False,  # Disable artificial position clamping to expose true integrator stability
        ground_enabled=False,
        sphere=SphereObstacle(enabled=False),
        integrator=integrator,
        dt=dt,
        cg_max_iters=70,
        cg_tol=1e-5,
        blowup_position_limit=8.0,
        blowup_energy_limit=500.0,
    )
    sim = ClothSimulator(config=cfg)
    e0 = compute_mechanical_energy(sim.mesh, cfg)["total"]
    n_steps = max(10, int(round(sim_duration / dt)))

    max_pos_drift = 0.0
    final_drift = 0.0
    check_stride = min(12, max(1, n_steps // 80))

    for step_i in range(1, n_steps + 1):
        sim.step(dt)
        if step_i % check_stride == 0 or step_i == n_steps:
            if not np.all(np.isfinite(sim.mesh.pos)) or not np.all(np.isfinite(sim.mesh.vel)):
                return False, float("inf")
            if float(np.max(np.abs(sim.mesh.pos))) > 8.0:
                return False, float("inf")
            e_curr = compute_mechanical_energy(sim.mesh, cfg)["total"]
            if not np.isfinite(e_curr):
                return False, float("inf")
            drift = e_curr - e0
            max_pos_drift = max(max_pos_drift, drift)
            final_drift = drift
            # Passive damped system cannot physically gain > 1.5 J of total mechanical energy
            if drift > 1.5:
                return False, float(drift)

    return True, float(final_drift)


def run_experiment_1_stability() -> Dict[str, object]:
    """Experiment 1: Max stable time step & mechanical energy drift across k = 100..10,000 N/m."""
    print("\n[Exp 1] Running Stability Comparison (20x20 pinned cloth, k = 100..10,000 N/m)...")
    stiffness_list = [100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0]
    dt_ceiling = 0.025  # 25 ms ceiling (larger than one 60 FPS frame)
    dt_floor = 0.00004  # 0.04 ms floor

    max_dt_rows: List[Dict[str, object]] = []
    coarse_desc = [0.025, 0.0128, 0.0064, 0.0032, 0.0016, 0.0008, 0.0004, 0.0002, 0.0001, 0.00004]

    for scheme in IntegratorType:
        for k in stiffness_list:
            low_stable = 0.0
            high_unstable = None
            last_drift = 0.0

            for dt_test in coarse_desc:
                ok, drift = is_run_stable(scheme, k, dt_test, sim_duration=0.8)
                if ok:
                    low_stable = dt_test
                    last_drift = drift
                    break
                else:
                    high_unstable = dt_test

            if high_unstable is None:
                best_dt = dt_ceiling
                capped = True
            elif low_stable == 0.0:
                best_dt = 0.0
                capped = False
            else:
                lo, hi = low_stable, high_unstable
                for _ in range(6):
                    mid = 0.5 * (lo + hi)
                    ok, drift = is_run_stable(scheme, k, mid, sim_duration=0.8)
                    if ok:
                        lo = mid
                        last_drift = drift
                    else:
                        hi = mid
                best_dt = lo
                capped = False

            print(
                f"  {scheme.label:<20} | k = {k:7.0f} N/m | max_dt = {best_dt*1000:6.3f} ms"
                f"{' (unconditionally stable cap)' if capped else ''}"
            )
            max_dt_rows.append(
                {
                    "integrator": scheme.value,
                    "integrator_label": scheme.label,
                    "stiffness_N_per_m": k,
                    "max_stable_dt_s": best_dt,
                    "max_stable_dt_ms": best_dt * 1000.0,
                    "reached_ceiling": capped,
                    "energy_drift_at_max_dt_J": last_drift,
                }
            )

    df_max_dt = pd.DataFrame(max_dt_rows)
    df_max_dt.to_csv(DATA_DIR / "exp1_max_stable_dt.csv", index=False)

    # Exp 1B: Conservative undamped mechanical energy evolution E(t) - E(0) at k = 400 N/m, dt = 1.0 ms
    print("[Exp 1B] Recording conservative mechanical energy drift time series...")
    energy_rows: List[Dict[str, object]] = []
    dt_trace = 0.001
    n_steps_trace = 1200  # 1.2 s
    for scheme in IntegratorType:
        cfg = SimulationConfig(
            rows=20,
            cols=20,
            orientation="vertical",
            origin_center=(0.0, 0.75, 0.0),
            initial_z_offset=0.18,
            pin_mode=PinMode.TOP_CORNERS,
            stiffness=400.0,
            spring_damping_ratio=0.0,
            viscous_damping=0.0,
            wind_enabled=False,
            provot_enabled=False,
            ground_enabled=False,
            sphere=SphereObstacle(enabled=False),
            integrator=scheme,
            dt=dt_trace,
        )
        sim = ClothSimulator(config=cfg)
        e_init = compute_mechanical_energy(sim.mesh, cfg)["total"]
        energy_rows.append(
            {
                "integrator": scheme.value,
                "integrator_label": scheme.label,
                "time_s": 0.0,
                "energy_total_J": e_init,
                "energy_drift_J": 0.0,
            }
        )
        for s in range(1, n_steps_trace + 1):
            sim.step(dt_trace)
            if s % 6 == 0:
                if sim.is_blown_up():
                    break
                e_tot = compute_mechanical_energy(sim.mesh, cfg)["total"]
                if abs(e_tot - e_init) > 15.0:
                    energy_rows.append(
                        {
                            "integrator": scheme.value,
                            "integrator_label": scheme.label,
                            "time_s": s * dt_trace,
                            "energy_total_J": e_tot,
                            "energy_drift_J": e_tot - e_init,
                        }
                    )
                    break
                energy_rows.append(
                    {
                        "integrator": scheme.value,
                        "integrator_label": scheme.label,
                        "time_s": s * dt_trace,
                        "energy_total_J": e_tot,
                        "energy_drift_J": e_tot - e_init,
                    }
                )

    df_energy = pd.DataFrame(energy_rows)
    df_energy.to_csv(DATA_DIR / "exp1_energy_timeseries.csv", index=False)

    # Exp 1C: Stability phase grid across (k, dt)
    print("[Exp 1C] Computing (k, dt) stability phase matrix...")
    phase_ks = [100.0, 500.0, 2000.0, 5000.0, 10000.0]
    phase_dts = [0.0003, 0.0006, 0.0012, 0.0025, 0.005, 0.010, 0.020]
    phase_rows: List[Dict[str, object]] = []
    for scheme in IntegratorType:
        for k in phase_ks:
            for dt_val in phase_dts:
                ok, drift = is_run_stable(scheme, k, dt_val, sim_duration=0.45)
                phase_rows.append(
                    {
                        "integrator": scheme.value,
                        "integrator_label": scheme.label,
                        "stiffness_N_per_m": k,
                        "dt_ms": dt_val * 1000.0,
                        "stable": int(ok),
                        "energy_drift_J": drift if np.isfinite(drift) else 999.0,
                    }
                )
    pd.DataFrame(phase_rows).to_csv(DATA_DIR / "exp1_phase_grid.csv", index=False)
    _ = dt_floor
    return {"num_max_dt_records": len(df_max_dt), "num_energy_samples": len(df_energy)}


def run_experiment_2_drape_and_parameters() -> Dict[str, object]:
    """Experiment 2: Static drape quality over Sphere and Table Edge across resolution, stiffness, Provot, and damping."""
    print("\n[Exp 2] Running Drape Quality & Parameter Study...")
    resolutions = [10, 20, 30, 40]
    drape_rows: List[Dict[str, object]] = []
    saved_meshes: Dict[str, np.ndarray] = {}

    # 2A. Resolution sweep (10x10 to 40x40) over Sphere and Table Edge
    for scene in (SceneType.SPHERE_DRAPE, SceneType.TABLE_DRAPE):
        for res in resolutions:
            cfg = make_scene_config(scene, rows=res, cols=res)
            cfg.integrator = IntegratorType.SEMI_IMPLICIT_EULER
            # Scale dt with CFL limit sqrt(m_particle / k) across 10x10..40x40 grids
            m_part = cfg.total_mass / (res * res)
            cfg.dt = min(0.0022, 0.42 * float(np.sqrt(m_part / cfg.stiffness)))
            cfg.viscous_damping = 2.8
            sim = ClothSimulator(config=cfg, scene=scene)

            total_sim_t = 1.65
            n_steps = int(round(total_sim_t / cfg.dt))
            for _ in range(n_steps):
                sim.step(cfg.dt)

            curv = sim.mesh.compute_curvature_metrics()
            key = f"{scene.value}_res{res}"
            saved_meshes[f"{key}_pos"] = sim.mesh.pos.copy()
            saved_meshes[f"{key}_tris"] = sim.mesh.triangles.copy()

            row = {
                "study": "resolution",
                "scene": scene.value,
                "scene_label": scene.label,
                "resolution": f"{res}x{res}",
                "grid_n": res,
                "num_particles": sim.mesh.num_particles,
                "stiffness": cfg.stiffness,
                "bend_ratio": cfg.bend_stiffness_ratio,
                "viscous_damping": cfg.viscous_damping,
                "provot_enabled": cfg.provot_enabled,
                "min_y": float(np.min(sim.mesh.pos[:, 1])),
                **curv,
            }
            drape_rows.append(row)
            print(
                f"  {scene.label:<18} | {res}x{res} | |H|_avg = {curv['mean_curvature_avg']:5.2f} m^-1 | "
                f"dihedral_p95 = {curv['dihedral_deg_p95']:5.2f} deg | turn_mean = {curv['boundary_turn_deg_mean']:5.2f} deg"
            )

    # 2B. Bending stiffness & Provot constraint study (28x28 sphere drape & pinned curtain)
    bend_ratios = [0.02, 0.10, 0.30, 0.80]
    for b_ratio in bend_ratios:
        cfg = make_scene_config(SceneType.SPHERE_DRAPE, rows=28, cols=28)
        cfg.bend_stiffness_ratio = b_ratio
        m_part = cfg.total_mass / (28 * 28)
        cfg.dt = min(0.0016, 0.40 * float(np.sqrt(m_part / (cfg.stiffness * max(1.0, b_ratio)))))
        cfg.viscous_damping = 2.8
        sim = ClothSimulator(config=cfg, scene=SceneType.SPHERE_DRAPE)
        for _ in range(int(round(1.65 / cfg.dt))):
            sim.step(cfg.dt)
        curv = sim.mesh.compute_curvature_metrics()
        saved_meshes[f"bend_{b_ratio:.2f}_pos"] = sim.mesh.pos.copy()
        saved_meshes[f"bend_{b_ratio:.2f}_tris"] = sim.mesh.triangles.copy()
        drape_rows.append(
            {
                "study": "bend_stiffness",
                "scene": SceneType.SPHERE_DRAPE.value,
                "scene_label": SceneType.SPHERE_DRAPE.label,
                "resolution": "28x28",
                "grid_n": 28,
                "num_particles": sim.mesh.num_particles,
                "stiffness": cfg.stiffness,
                "bend_ratio": b_ratio,
                "viscous_damping": cfg.viscous_damping,
                "provot_enabled": True,
                "min_y": float(np.min(sim.mesh.pos[:, 1])),
                **curv,
            }
        )

    # Provot ON vs OFF super-elasticity study on soft pinned cloth (k = 50 N/m)
    for provot_on in (False, True):
        cfg = make_scene_config(SceneType.PINNED_CURTAIN, rows=24, cols=24)
        cfg.stiffness = 50.0
        cfg.total_mass = 0.55
        cfg.provot_enabled = provot_on
        cfg.sphere.enabled = False
        cfg.ground_enabled = False
        cfg.viscous_damping = 2.8
        cfg.dt = 0.0015
        sim = ClothSimulator(config=cfg, scene=SceneType.PINNED_CURTAIN)
        for _ in range(int(round(1.6 / cfg.dt))):
            sim.step(cfg.dt)
        curv = sim.mesh.compute_curvature_metrics()
        tag = "provot_on" if provot_on else "provot_off"
        saved_meshes[f"{tag}_pos"] = sim.mesh.pos.copy()
        saved_meshes[f"{tag}_tris"] = sim.mesh.triangles.copy()
        saved_meshes[f"{tag}_pinned"] = sim.mesh.pinned.copy()
        drape_rows.append(
            {
                "study": "provot_comparison",
                "scene": SceneType.PINNED_CURTAIN.value,
                "scene_label": "Pinned Hang (k=50 N/m)",
                "resolution": "24x24",
                "grid_n": 24,
                "num_particles": sim.mesh.num_particles,
                "stiffness": cfg.stiffness,
                "bend_ratio": cfg.bend_stiffness_ratio,
                "viscous_damping": cfg.viscous_damping,
                "provot_enabled": provot_on,
                "min_y": float(np.min(sim.mesh.pos[:, 1])),
                **curv,
            }
        )
        print(
            f"  Provot {'ON ' if provot_on else 'OFF'} (k=50 N/m) | "
            f"max_elongation = {curv['max_elongation_pct']:5.2f}% | min_y = {float(np.min(sim.mesh.pos[:, 1])):6.3f} m"
        )

    # 2C. Damping parameter sweep (settling kinetic energy trace & final curvature)
    damping_values = [0.4, 1.2, 2.8, 6.0]
    damping_traces: List[Dict[str, object]] = []
    for gamma in damping_values:
        cfg = make_scene_config(SceneType.SPHERE_DRAPE, rows=24, cols=24)
        cfg.viscous_damping = gamma
        cfg.dt = 0.00075
        sim = ClothSimulator(config=cfg, scene=SceneType.SPHERE_DRAPE)
        n_steps = int(round(1.8 / cfg.dt))
        for s in range(1, n_steps + 1):
            sim.step(cfg.dt)
            if s % 24 == 0:
                ke = compute_mechanical_energy(sim.mesh, cfg)["kinetic"]
                damping_traces.append(
                    {
                        "viscous_damping": gamma,
                        "time_s": s * cfg.dt,
                        "kinetic_energy_J": ke,
                    }
                )
        curv = sim.mesh.compute_curvature_metrics()
        drape_rows.append(
            {
                "study": "damping",
                "scene": SceneType.SPHERE_DRAPE.value,
                "scene_label": SceneType.SPHERE_DRAPE.label,
                "resolution": "24x24",
                "grid_n": 24,
                "num_particles": sim.mesh.num_particles,
                "stiffness": cfg.stiffness,
                "bend_ratio": cfg.bend_stiffness_ratio,
                "viscous_damping": gamma,
                "provot_enabled": True,
                "min_y": float(np.min(sim.mesh.pos[:, 1])),
                **curv,
            }
        )

    df_drape = pd.DataFrame(drape_rows)
    df_drape.to_csv(DATA_DIR / "exp2_drape_parameter_study.csv", index=False)
    pd.DataFrame(damping_traces).to_csv(DATA_DIR / "exp2_damping_settling.csv", index=False)
    np.savez_compressed(DATA_DIR / "exp2_drape_meshes.npz", **saved_meshes)
    return {"num_drape_configs": len(df_drape)}


def run_experiment_3_performance() -> Dict[str, object]:
    """Experiment 3: Per-step & per-frame computation time vs particle count across all 4 integrators."""
    print("\n[Exp 3] Running Performance Benchmark (10x10 up to 60x60 grids)...")
    grid_sizes = [10, 15, 20, 25, 30, 40, 50, 60]
    perf_rows: List[Dict[str, object]] = []

    for g in grid_sizes:
        for scheme in IntegratorType:
            cfg = make_scene_config(SceneType.PINNED_CURTAIN, rows=g, cols=g)
            cfg.integrator = scheme
            cfg.stiffness = 300.0
            # Explicit/Semi-Implicit/Verlet use 5 substeps per 60Hz frame (dt=2ms);
            # Implicit CG also benchmarked at 1 large step per frame (dt=10ms) AND 5 substeps.
            if scheme == IntegratorType.IMPLICIT_EULER:
                cfg.dt = 0.010
                frame_substeps = 1  # Large-step implicit advantage per Baraff & Witkin [2]
            else:
                cfg.dt = 0.0005 if (scheme == IntegratorType.EXPLICIT_EULER and g >= 30) else 0.002
                frame_substeps = 5

            sim = ClothSimulator(config=cfg, scene=SceneType.PINNED_CURTAIN)

            # Warm-up steps
            for _ in range(8):
                sim.step(cfg.dt)

            n_bench_steps = 40 if g <= 40 else 25
            cg_iters_accum = 0
            t0 = time.perf_counter()
            for _ in range(n_bench_steps):
                diag = sim.step(cfg.dt)
                cg_iters_accum += diag.cg_iterations
            elapsed_s = time.perf_counter() - t0

            ms_per_step = (elapsed_s / n_bench_steps) * 1000.0
            ms_per_frame = ms_per_step * frame_substeps
            effective_fps = 1000.0 / max(ms_per_frame, 1e-6)
            avg_cg = cg_iters_accum / n_bench_steps

            perf_rows.append(
                {
                    "grid_size": f"{g}x{g}",
                    "grid_n": g,
                    "num_particles": sim.mesh.num_particles,
                    "num_springs": sim.mesh.num_springs,
                    "integrator": scheme.value,
                    "integrator_label": scheme.label,
                    "substeps_per_frame": frame_substeps,
                    "ms_per_step": ms_per_step,
                    "ms_per_frame": ms_per_frame,
                    "effective_fps": effective_fps,
                    "avg_cg_iterations": avg_cg,
                }
            )
            if g in (10, 20, 40, 60):
                print(
                    f"  {g:2d}x{g:<2d} ({sim.mesh.num_particles:4d} pts) | {scheme.label:<20} | "
                    f"{ms_per_step:6.3f} ms/step | {ms_per_frame:6.3f} ms/frame ({effective_fps:6.1f} FPS)"
                )

    df_perf = pd.DataFrame(perf_rows)
    df_perf.to_csv(DATA_DIR / "exp3_performance_benchmark.csv", index=False)
    return {"num_perf_records": len(df_perf)}


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    summary = {
        "exp1": run_experiment_1_stability(),
        "exp2": run_experiment_2_drape_and_parameters(),
        "exp3": run_experiment_3_performance(),
    }
    summary["total_runtime_seconds"] = round(time.perf_counter() - t_start, 2)

    with open(DATA_DIR / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll experiments completed in {summary['total_runtime_seconds']:.2f} s. Data saved to {DATA_DIR}")


if __name__ == "__main__":
    main()
