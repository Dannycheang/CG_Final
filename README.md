# Mass-Spring 3D Cloth Simulation System

**Final Project: Implementation and Experimental Validation of a Mass-Spring Cloth Simulation System**  
**Team Members:** 周勃帆 (1230003950) · 周仁浩 (1230013909) · 鄭壯炫 (1230000065) · 梁爽 (1230027767) · 盛靖 (1230003777)

---

## 1. Overview

This repository implements a complete, interactive 3D mass-spring cloth simulator and reproducible experimental validation suite in Python/NumPy, fulfilling all objectives of the project brief:

- **Mass-Spring Fabric Model ($M \times N$ lattice):**
  - **Structural springs** ($2N(N-1)$) resisting tensile stretching
  - **Shear springs** ($2(N-1)^2$) resisting in-plane diagonal distortion
  - **Bend (flexion) springs** ($2N(N-2)$) resisting out-of-plane folding
  - Gravity, internal axial dashpot damping, resolution-consistent nodal air drag, and triangle-normal **aerodynamic wind + turbulent gusts**
- **8-Color Vectorized Provot (1995) Deformation Constraints:**
  - Limits structural and shear spring elongation to $\tau = 10\%$ to eliminate super-elastic stretching
  - Partitions 2D grid structural/shear edges into **8 strictly vertex-disjoint graph colors** for race-free, vectorized Gauss-Seidel updates
- **3D Obstacle Collisions with Friction:**
  - Ground plane, 3D sphere, and analytical rounded-box SDF rectangular table (for table-edge drape experiments)
- **Four Numerical Time-Integration Schemes:**
  1. **Explicit (Forward) Euler**
  2. **Semi-Implicit (Symplectic) Euler**
  3. **Position Verlet Integration**
  4. **Implicit (Backward) Euler** with matrix-free Jacobi-Preconditioned Conjugate Gradient (**PCG**) and SPD compression clamping following **Baraff & Witkin (SIGGRAPH '98)**
- **Interactive 3D Desktop Simulator (`main.py`):**
  - Real-time two-sided Blinn-Phong shaded cloth with depth-biased anti-z-fighting sphere/table rendering and planar ground shadows
  - 3D orbit/pan/zoom camera, **obstacle-clamped ray-cast mouse cloth dragging**, **right-click particle pinning/unpinning**
  - Spring topology overlay, real-time strain heatmap, clickable control sidebar, and **live CFL stability HUD alerts** with integrator-aware interactive stepping (`1.0 ms × 10` for explicit/symplectic schemes; `6.0 ms × 2` large steps for Implicit PCG)

---

## 2. Project Structure

```text
CG＿Final/
├── Cloth_Simulation_Project_Brief.pdf     # Original project proposal brief
├── README.md                              # Usage, controls, and reproduction instructions
├── requirements.txt                       # Python dependencies
├── main.py                                # Interactive 3D Cloth Simulator entry point
├── cloth_sim/                             # Core simulation & 3D rendering package
│   ├── config.py                          # Physical/solver parameters & scene presets
│   ├── mesh.py                            # M×N topology, 8-color batches, curvature metrics
│   ├── forces.py                          # Vectorized Hooke/dashpot, gravity, drag, wind, energy
│   ├── constraints.py                     # Vectorized Provot (1995) deformation constraints
│   ├── collisions.py                      # Sphere, rounded-table SDF, and ground collisions
│   ├── integrators.py                     # Explicit, Semi-Implicit, Verlet, and Implicit PCG
│   ├── simulator.py                       # High-level simulation controller & mouse picking state
│   └── renderer3d.py                      # 3D perspective software shader, HUD & Pygame GUI
├── tests/                                 # Automated pytest unit & numerical verification suite
│   ├── test_physics_and_mesh.py           # Topology counts, momentum conservation, FD Jacobians
│   ├── test_integrators_and_cg.py         # SPD matrix proof, PCG vs sparse LU, energy drift
│   └── test_constraints_collisions_ui.py  # Provot cap, collision invariants, headless CLI render
├── experiments/                           # Reproducible experimental benchmark scripts
│   ├── run_all_experiments.py             # Runs Experiments 1, 2, and 3 -> results/data/
│   └── plot_figures.py                    # Generates publication PNG/PDF plots -> results/figures/
├── demo/                                  # Multi-scene HD video & GIF generator
│   ├── generate_demo_video.py
│   ├── cloth_simulation_demo.mp4
│   └── demo_preview.gif
├── results/
│   ├── data/                              # Reproducible CSV & NPZ experimental datasets
│   └── figures/                           # High-DPI PNG & vector PDF figures
└── docs/
    ├── generate_report_and_slides.py      # Compiles report HTML/PDF & presentation PPTX
    ├── Final_Report.pdf                   # Final academic report (PDF)
    ├── Final_Report.html                  # Final academic report (standalone HTML)
    └── Cloth_Simulation_Presentation.pptx # 10-slide presentation deck
```

---

## 3. Quick Start

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Launch Interactive 3D Cloth Simulator

```bash
python main.py
```

Optional CLI flags:

```bash
python main.py --scene sphere_drape --integrator verlet --rows 25 --cols 25
python main.py --scene table_drape --integrator implicit_euler --stiffness 2500
python main.py --scene wind_flag --integrator semi_implicit_euler
```

### Interactive Controls

| Input | Action |
| :--- | :--- |
| **Left-Drag on Cloth** | Grab and pull cloth particle in 3D space |
| **Right-Click on Cloth** | Pin / Unpin individual cloth particle (orange square marker) |
| **Drag Empty Space** | Orbit 3D camera (yaw / pitch) |
| **Shift + Drag / Middle-Drag** | Pan 3D camera target |
| **Mouse Wheel** | Zoom camera in / out |
| **`1` / `2` / `3` / `4`** | Switch integrator: Explicit Euler / Semi-Implicit / Verlet / Implicit (CG) |
| **`F1` / `F2` / `F3` / `F4`** | Switch scene: Pinned Curtain / Sphere Drape / Table Drape / Flag in Wind |
| **`W`** | Toggle aerodynamic wind & gusts |
| **`P`** | Toggle Provot (10%) deformation constraint |
| **`K`** | Cycle spring stiffness presets ($k = 100 \dots 6000\text{ N/m}$) |
| **`M` / `H`** | Toggle Spring Topology Overlay / Real-time Strain Heatmap |
| **`O` / `G`** | Toggle Obstacle (Sphere/Table) / Ground Plane collision |
| **`Space` / `S` / `R`** | Pause & Resume / Single-Step / Reset simulation |

---

## 4. Reproducing Tests, Experiments, Figures, Demo & Report

```bash
# 1. Run all unit and numerical validation tests
pytest -v

# 2. Execute Experiments 1 (Stability), 2 (Drape & Parameters), and 3 (Performance)
python experiments/run_all_experiments.py

# 3. Generate all publication-quality PNG & PDF figures
python experiments/plot_figures.py

# 4. Render multi-scene HD MP4 demo video & animated GIF preview
python demo/generate_demo_video.py

# 5. Build Final Academic Report (HTML + PDF) and Presentation Slides (PPTX)
python docs/generate_report_and_slides.py
```
