"""Interactive 3D software-shaded renderer and Pygame GUI for the cloth simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np
import pygame

from .config import IntegratorType, SceneType, SpringType
from .simulator import ClothSimulator


class OrbitCamera:
    """3D perspective orbit camera supporting world-to-screen projection and ray picking."""

    def __init__(
        self,
        yaw: float = 0.52,
        pitch: float = 0.28,
        distance: float = 2.05,
        target: Tuple[float, float, float] = (0.0, 0.42, 0.0),
        fov_deg: float = 46.0,
    ) -> None:
        self.yaw = float(yaw)
        self.pitch = float(pitch)
        self.distance = float(distance)
        self.target = np.asarray(target, dtype=np.float64)
        self.fov_deg = float(fov_deg)

    def basis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (eye, right, up, forward) in world coordinates."""
        cp = np.cos(self.pitch)
        sp = np.sin(self.pitch)
        cy = np.cos(self.yaw)
        sy = np.sin(self.yaw)

        offset = self.distance * np.array([cp * sy, sp, cp * cy], dtype=np.float64)
        eye = self.target + offset
        forward = self.target - eye
        forward /= np.linalg.norm(forward)

        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        r_norm = np.linalg.norm(right)
        if r_norm < 1e-8:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            right /= r_norm
        up = np.cross(right, forward)
        return eye, right, up, forward

    def project(self, points: np.ndarray, vp_width: int, vp_height: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project 3D world points (N, 3) -> (screen_xy (N, 2), depth_z (N,), valid_mask (N,))."""
        eye, right, up, forward = self.basis()
        rel = points - eye[None, :]
        cam_x = rel @ right
        cam_y = rel @ up
        cam_z = rel @ forward

        valid = cam_z > 0.08
        safe_z = np.maximum(cam_z, 0.08)
        focal = 0.5 * vp_height / np.tan(0.5 * np.radians(self.fov_deg))

        sx = 0.5 * vp_width + (cam_x / safe_z) * focal
        sy = 0.5 * vp_height - (cam_y / safe_z) * focal
        screen_xy = np.stack([sx, sy], axis=1)
        return screen_xy, cam_z, valid

    def pick_particle(
        self,
        points: np.ndarray,
        mouse_x: int,
        mouse_y: int,
        vp_width: int,
        vp_height: int,
        pixel_radius: float = 20.0,
    ) -> Tuple[int | None, float]:
        """Find front-most cloth particle within `pixel_radius` of cursor; returns (idx, cam_depth)."""
        if mouse_x < 0 or mouse_x >= vp_width or mouse_y < 0 or mouse_y >= vp_height:
            return None, 0.0
        screen_xy, cam_z, valid = self.project(points, vp_width, vp_height)
        dx = screen_xy[:, 0] - float(mouse_x)
        dy = screen_xy[:, 1] - float(mouse_y)
        dist2 = dx * dx + dy * dy
        candidates = np.flatnonzero(valid & (dist2 <= pixel_radius * pixel_radius))
        if candidates.size == 0:
            return None, 0.0
        # Prefer closest particle to camera, breaking ties by screen proximity
        scores = cam_z[candidates] + 0.002 * np.sqrt(dist2[candidates])
        best = int(candidates[int(np.argmin(scores))])
        return best, float(cam_z[best])

    def unproject_at_depth(self, mouse_x: int, mouse_y: int, cam_depth: float, vp_width: int, vp_height: int) -> np.ndarray:
        """Unproject screen coordinates onto the view-parallel plane at `cam_depth`."""
        eye, right, up, forward = self.basis()
        focal = 0.5 * vp_height / np.tan(0.5 * np.radians(self.fov_deg))
        cam_x = (float(mouse_x) - 0.5 * vp_width) * cam_depth / focal
        cam_y = (0.5 * vp_height - float(mouse_y)) * cam_depth / focal
        return eye + cam_x * right + cam_y * up + cam_depth * forward


def _build_uv_sphere_mesh(
    center: Tuple[float, float, float],
    radius: float,
    n_lat: int = 18,
    n_lon: int = 28,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build triangle vertices (V, 3) and triangle indices (T, 3) for a smooth 3D sphere."""
    cx, cy, cz = center
    verts: List[Tuple[float, float, float]] = [(cx, cy + radius, cz)]  # north pole = 0
    for i in range(1, n_lat):
        phi = np.pi * i / n_lat
        sp, cp = np.sin(phi), np.cos(phi)
        for j in range(n_lon):
            theta = 2.0 * np.pi * j / n_lon
            verts.append((cx + radius * sp * np.cos(theta), cy + radius * cp, cz + radius * sp * np.sin(theta)))
    south_idx = len(verts)
    verts.append((cx, cy - radius, cz))

    tris: List[Tuple[int, int, int]] = []
    # Top cap
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        tris.append((0, 1 + jn, 1 + j))
    # Middle bands
    for i in range(n_lat - 2):
        row_a = 1 + i * n_lon
        row_b = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            tris.append((row_a + j, row_a + jn, row_b + jn))
            tris.append((row_a + j, row_b + jn, row_b + j))
    # Bottom cap
    last_row = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        tris.append((last_row + j, last_row + jn, south_idx))

    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def _build_rounded_table_mesh(
    center: Tuple[float, float, float],
    half_extents: Tuple[float, float, float],
    bevel: float,
    ground_y: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a subdivided rounded-box table mesh so occlusion & shading match the SDF collider."""
    cx, cy, cz = center
    hx, hy, hz = half_extents

    def sample_rounded_box_grid(nx: int = 13, ny: int = 9, nz: int = 13) -> Tuple[np.ndarray, np.ndarray]:
        xs = np.linspace(-(hx + bevel), hx + bevel, nx)
        ys = np.linspace(-(hy + bevel), hy + bevel, ny)
        zs = np.linspace(-(hz + bevel), hz + bevel, nz)

        verts_all: List[np.ndarray] = []
        tris_all: List[np.ndarray] = []
        v_offset = 0

        def project_surface(pts: np.ndarray) -> np.ndarray:
            sign = np.where(pts >= 0.0, 1.0, -1.0)
            core = sign * np.minimum(np.abs(pts), np.array([[hx, hy, hz]]))
            diff = pts - core
            norm = np.linalg.norm(diff, axis=1, keepdims=True)
            # If on flat face (norm == 0), push along dominant normalized coordinate
            unit = np.where(norm > 1e-9, diff / np.maximum(norm, 1e-9), 0.0)
            flat = (norm[:, 0] <= 1e-9)
            if np.any(flat):
                rel = pts[flat] / np.maximum(np.array([[hx, hy, hz]]), 1e-6)
                ax = np.argmax(np.abs(rel), axis=1)
                for k, a in enumerate(ax):
                    idx_f = np.flatnonzero(flat)[k]
                    unit[idx_f, a] = 1.0 if pts[idx_f, a] >= 0.0 else -1.0
            return core + bevel * unit + np.array([[cx, cy, cz]])

        faces = [
            # +Y top face
            (xs, zs, lambda u, w: np.stack([u, np.full_like(u, hy + bevel), w], axis=-1), False),
            # -Y bottom face
            (xs, zs, lambda u, w: np.stack([u, np.full_like(u, -(hy + bevel)), w], axis=-1), True),
            # +Z front face
            (xs, ys, lambda u, w: np.stack([u, w, np.full_like(u, hz + bevel)], axis=-1), True),
            # -Z back face
            (xs, ys, lambda u, w: np.stack([u, w, np.full_like(u, -(hz + bevel))], axis=-1), False),
            # +X right face
            (zs, ys, lambda u, w: np.stack([np.full_like(u, hx + bevel), w, u], axis=-1), False),
            # -X left face
            (zs, ys, lambda u, w: np.stack([np.full_like(u, -(hx + bevel)), w, u], axis=-1), True),
        ]

        for u_arr, w_arr, builder, flip in faces:
            uu, ww = np.meshgrid(u_arr, w_arr, indexing="ij")
            raw_pts = builder(uu.ravel(), ww.ravel())
            surf_pts = project_surface(raw_pts)
            verts_all.append(surf_pts)

            nu, nw = u_arr.size, w_arr.size
            ig, jg = np.meshgrid(np.arange(nu - 1), np.arange(nw - 1), indexing="ij")
            p00 = (v_offset + ig * nw + jg).ravel()
            p01 = (v_offset + ig * nw + (jg + 1)).ravel()
            p10 = (v_offset + (ig + 1) * nw + jg).ravel()
            p11 = (v_offset + (ig + 1) * nw + (jg + 1)).ravel()
            if flip:
                t1 = np.stack([p00, p11, p10], axis=1)
                t2 = np.stack([p00, p01, p11], axis=1)
            else:
                t1 = np.stack([p00, p10, p11], axis=1)
                t2 = np.stack([p00, p11, p01], axis=1)
            tris_all.append(t1)
            tris_all.append(t2)
            v_offset += surf_pts.shape[0]

        _ = ground_y
        return np.vstack(verts_all), np.vstack(tris_all).astype(np.int32)

    return sample_rounded_box_grid()


def _strain_colormap(strain_pct: np.ndarray) -> np.ndarray:
    """Map elongation percentage (0..18%) to smooth RGB colors (blue -> cyan -> green -> amber -> red)."""
    t = np.clip(strain_pct / 15.0, 0.0, 1.0)
    stops_t = np.array([0.0, 0.28, 0.55, 0.78, 1.0])
    stops_rgb = np.array(
        [
            [52.0, 118.0, 222.0],
            [42.0, 196.0, 186.0],
            [110.0, 212.0, 92.0],
            [244.0, 182.0, 52.0],
            [232.0, 56.0, 58.0],
        ]
    )
    rgb = np.empty((t.size, 3), dtype=np.float64)
    for ch in range(3):
        rgb[:, ch] = np.interp(t, stops_t, stops_rgb[:, ch])
    return rgb


@dataclass
class UIButton:
    """Clickable sidebar control button."""

    rect: pygame.Rect
    label: str
    callback: Callable[[], None]
    is_active: Callable[[], bool]


class ClothRenderer3D:
    """Vectorized 3D software shader & renderer usable both interactively and headlessly."""

    def __init__(self, width: int = 1280, height: int = 780, show_sidebar: bool = True) -> None:
        self.width = int(width)
        self.height = int(height)
        self.show_sidebar = bool(show_sidebar)
        self.sidebar_width = 310 if show_sidebar else 0
        self.vp_width = self.width - self.sidebar_width
        self.vp_height = self.height

        self.camera = OrbitCamera()
        self.show_springs = False
        self.show_strain_heatmap = False
        self.show_wireframe_edges = True

        # Studio directional + fill lighting
        light_dir = np.array([0.48, 0.78, 0.40], dtype=np.float64)
        self.light_dir = light_dir / np.linalg.norm(light_dir)

        self._cached_sphere_key: Tuple[float, ...] | None = None
        self._sphere_verts: np.ndarray | None = None
        self._sphere_tris: np.ndarray | None = None

        self._cached_table_key: Tuple[float, ...] | None = None
        self._table_verts: np.ndarray | None = None
        self._table_tris: np.ndarray | None = None

        if not pygame.get_init():
            pygame.init()
        if not pygame.font.get_init():
            pygame.font.init()

        self.font_title = pygame.font.SysFont("Segoe UI, Arial", 17, bold=True)
        self.font_section = pygame.font.SysFont("Segoe UI, Arial", 13, bold=True)
        self.font_ui = pygame.font.SysFont("Segoe UI, Arial", 13)
        self.font_mono = pygame.font.SysFont("Consolas, Courier New", 13)

    def _draw_background_and_floor(self, surface: pygame.Surface, ground_y: float) -> None:
        """Draw studio gradient backdrop and perspective ground grid."""
        vp_rect = pygame.Rect(0, 0, self.vp_width, self.vp_height)
        surface.fill((22, 26, 35), vp_rect)

        # Subtle vertical studio gradient bands
        bands = 18
        for b in range(bands):
            t = b / (bands - 1)
            col = (
                int(20 + 16 * t),
                int(24 + 19 * t),
                int(33 + 25 * t),
            )
            y0 = int(self.vp_height * b / bands)
            y1 = int(self.vp_height * (b + 1) / bands) + 1
            pygame.draw.rect(surface, col, (0, y0, self.vp_width, y1 - y0))

        # Perspective ground grid lines on y = ground_y
        grid_extent = 1.4
        grid_steps = 14
        coords = np.linspace(-grid_extent, grid_extent, grid_steps + 1)
        a_pts = np.stack([coords, np.full_like(coords, ground_y), np.full_like(coords, -grid_extent)], axis=1)
        b_pts = np.stack([coords, np.full_like(coords, ground_y), np.full_like(coords, grid_extent)], axis=1)
        c_pts = np.stack([np.full_like(coords, -grid_extent), np.full_like(coords, ground_y), coords], axis=1)
        d_pts = np.stack([np.full_like(coords, grid_extent), np.full_like(coords, ground_y), coords], axis=1)

        all_pts = np.vstack([a_pts, b_pts, c_pts, d_pts])
        scr, _, valid = self.camera.project(all_pts, self.vp_width, self.vp_height)
        n = coords.size
        for k in range(n):
            is_axis = abs(coords[k]) < 1e-6
            line_col = (72, 84, 108) if is_axis else (44, 51, 66)
            if valid[k] and valid[n + k]:
                pygame.draw.aaline(surface, line_col, scr[k], scr[n + k])
            if valid[2 * n + k] and valid[3 * n + k]:
                pygame.draw.aaline(surface, line_col, scr[2 * n + k], scr[3 * n + k])

    def _draw_ground_shadow(self, surface: pygame.Surface, sim: ClothSimulator) -> None:
        """Project soft planar shadow of the cloth onto y = ground_y."""
        if not sim.config.ground_enabled:
            return
        gy = float(sim.config.ground_y) + 0.002
        pos = sim.mesh.pos
        ly = max(float(self.light_dir[1]), 0.25)
        t = np.maximum(0.0, (pos[:, 1] - gy) / ly)
        shadow_pts = np.empty_like(pos)
        shadow_pts[:, 0] = pos[:, 0] - t * self.light_dir[0]
        shadow_pts[:, 1] = gy
        shadow_pts[:, 2] = pos[:, 2] - t * self.light_dir[2]

        scr, _, valid = self.camera.project(shadow_pts, self.vp_width, self.vp_height)
        # Render cloth boundary silhouette polygon shadow or downsampled quad shadows
        tris = sim.mesh.triangles
        tri_valid = valid[tris[:, 0]] & valid[tris[:, 1]] & valid[tris[:, 2]]
        valid_tris = tris[tri_valid]
        if valid_tris.size == 0:
            return

        shadow_col = (20, 24, 32)
        pts_2d = np.rint(scr).astype(np.int32)
        # Step by 2 (one triangle covers half quad; drawing both gives seamless silhouette)
        for tri in valid_tris:
            p0, p1, p2 = pts_2d[tri[0]], pts_2d[tri[1]], pts_2d[tri[2]]
            pygame.draw.polygon(surface, shadow_col, (p0.tolist(), p1.tolist(), p2.tolist()))

    def _ensure_obstacle_meshes(self, sim: ClothSimulator) -> None:
        if sim.config.sphere.enabled:
            # Render sphere slightly inset (4 mm) to prevent discrete chord-sagitta poke-through
            vis_r = max(0.02, float(sim.config.sphere.radius) - 0.004)
            s_key = (*sim.config.sphere.center, vis_r)
            if s_key != self._cached_sphere_key:
                self._sphere_verts, self._sphere_tris = _build_uv_sphere_mesh(
                    sim.config.sphere.center,
                    vis_r,
                )
                self._cached_sphere_key = s_key
        if sim.config.table.enabled:
            vis_bevel = max(0.004, float(sim.config.table.bevel_radius) - 0.003)
            t_key = (
                *sim.config.table.center,
                *sim.config.table.half_extents,
                vis_bevel,
            )
            if t_key != self._cached_table_key:
                self._table_verts, self._table_tris = _build_rounded_table_mesh(
                    sim.config.table.center,
                    sim.config.table.half_extents,
                    vis_bevel,
                    ground_y=float(sim.config.ground_y),
                )
                self._cached_table_key = t_key

    def render_scene(
        self,
        surface: pygame.Surface,
        sim: ClothSimulator,
        hovered_particle: int | None = None,
        fps: float = 0.0,
        paused: bool = False,
        buttons: List[UIButton] | None = None,
        banner_text: str | None = None,
    ) -> None:
        """Render complete 3D cloth, obstacles, shadows, overlays, and optional UI sidebar."""
        ViewportClip = pygame.Rect(0, 0, self.vp_width, self.vp_height)
        surface.set_clip(ViewportClip)

        self._draw_background_and_floor(surface, sim.config.ground_y)
        self._draw_ground_shadow(surface, sim)
        self._ensure_obstacle_meshes(sim)

        eye, _, _, _ = self.camera.basis()
        mesh = sim.mesh

        # Collect unified triangles across cloth + obstacles for exact painter's depth occlusion
        tri_scr_list: List[np.ndarray] = []
        tri_depth_list: List[np.ndarray] = []
        tri_color_list: List[np.ndarray] = []
        tri_edge_flag_list: List[np.ndarray] = []

        # --- A. Cloth triangles with two-sided Blinn-Phong + woven grid shading ---
        cloth_scr, cloth_z, cloth_valid = self.camera.project(mesh.pos, self.vp_width, self.vp_height)
        c_tris = mesh.triangles
        c_vis = cloth_valid[c_tris[:, 0]] & cloth_valid[c_tris[:, 1]] & cloth_valid[c_tris[:, 2]]
        if np.any(c_vis):
            vis_tris = c_tris[c_vis]
            v0 = mesh.pos[vis_tris[:, 0]]
            v1 = mesh.pos[vis_tris[:, 1]]
            v2 = mesh.pos[vis_tris[:, 2]]
            raw_n = np.cross(v1 - v0, v2 - v0)
            n_len = np.linalg.norm(raw_n, axis=1, keepdims=True)
            normals = raw_n / np.maximum(n_len, 1e-12)

            centers = (v0 + v1 + v2) / 3.0
            view_dirs = eye[None, :] - centers
            view_dirs /= np.maximum(np.linalg.norm(view_dirs, axis=1, keepdims=True), 1e-12)

            front_facing = np.sum(normals * view_dirs, axis=1) >= 0.0
            oriented_n = np.where(front_facing[:, None], normals, -normals)

            # Base cloth color: woven pattern or strain heatmap
            tri_ids = np.flatnonzero(c_vis)
            cell_ids = tri_ids // 2
            cell_r = cell_ids // (mesh.cols - 1)
            cell_c = cell_ids % (mesh.cols - 1)
            checker = ((cell_r + cell_c) % 2 == 0)

            if self.show_strain_heatmap:
                # Even triangles t1=(p00,p10,p11): e01=dy, e12=dx, e20=diag
                # Odd triangles  t2=(p00,p11,p01): e01=diag, e12=dy, e20=dx
                diag_l = float(np.hypot(mesh.dx, mesh.dy))
                is_odd = (tri_ids % 2) == 1
                r01 = np.where(is_odd, diag_l, mesh.dy)
                r12 = np.where(is_odd, mesh.dy, mesh.dx)
                r20 = np.where(is_odd, mesh.dx, diag_l)
                e01 = np.linalg.norm(v1 - v0, axis=1) / r01 - 1.0
                e12 = np.linalg.norm(v2 - v1, axis=1) / r12 - 1.0
                e20 = np.linalg.norm(v0 - v2, axis=1) / r20 - 1.0
                strain_pct = np.maximum(0.0, np.maximum(np.maximum(e01, e12), e20)) * 100.0
                base_rgb = _strain_colormap(strain_pct)
            else:
                front_a = np.array([58.0, 128.0, 228.0])
                front_b = np.array([74.0, 146.0, 242.0])
                back_a = np.array([98.0, 102.0, 172.0])
                back_b = np.array([114.0, 118.0, 188.0])
                front_rgb = np.where(checker[:, None], front_a, front_b)
                back_rgb = np.where(checker[:, None], back_a, back_b)
                base_rgb = np.where(front_facing[:, None], front_rgb, back_rgb)

            # Directional diffuse + sky hemisphere fill + Blinn-Phong specular sheen
            ndotl = np.maximum(0.0, oriented_n @ self.light_dir)
            sky_fill = 0.5 * (oriented_n[:, 1] + 1.0)
            half_vec = self.light_dir[None, :] + view_dirs
            half_vec /= np.maximum(np.linalg.norm(half_vec, axis=1, keepdims=True), 1e-12)
            spec = np.maximum(0.0, np.sum(oriented_n * half_vec, axis=1)) ** 22

            shade = 0.30 + 0.58 * ndotl + 0.14 * sky_fill
            shaded_rgb = np.clip(base_rgb * shade[:, None] + 34.0 * spec[:, None], 0.0, 255.0).astype(np.uint8)

            tri_scr_list.append(cloth_scr[vis_tris])
            tri_depth_list.append((cloth_z[vis_tris[:, 0]] + cloth_z[vis_tris[:, 1]] + cloth_z[vis_tris[:, 2]]) / 3.0)
            tri_color_list.append(shaded_rgb)
            tri_edge_flag_list.append(np.ones(vis_tris.shape[0], dtype=bool))

        # --- B. Sphere obstacle triangles ---
        if sim.config.sphere.enabled and self._sphere_verts is not None and self._sphere_tris is not None:
            sv, st = self._sphere_verts, self._sphere_tris
            s_scr, s_z, s_valid = self.camera.project(sv, self.vp_width, self.vp_height)
            s_vis = s_valid[st[:, 0]] & s_valid[st[:, 1]] & s_valid[st[:, 2]]
            if np.any(s_vis):
                vt = st[s_vis]
                p0, p1, p2 = sv[vt[:, 0]], sv[vt[:, 1]], sv[vt[:, 2]]
                raw_n = np.cross(p1 - p0, p2 - p0)
                normals = raw_n / np.maximum(np.linalg.norm(raw_n, axis=1, keepdims=True), 1e-12)
                centers = (p0 + p1 + p2) / 3.0
                view_dirs = eye[None, :] - centers
                # Back-face culling for closed convex sphere
                front = np.sum(normals * view_dirs, axis=1) > 0.0
                if np.any(front):
                    vt = vt[front]
                    normals = normals[front]
                    view_dirs = view_dirs[front] / np.maximum(
                        np.linalg.norm(view_dirs[front], axis=1, keepdims=True), 1e-12
                    )
                    ndotl = np.maximum(0.0, normals @ self.light_dir)
                    half_v = self.light_dir[None, :] + view_dirs
                    half_v /= np.maximum(np.linalg.norm(half_v, axis=1, keepdims=True), 1e-12)
                    spec = np.maximum(0.0, np.sum(normals * half_v, axis=1)) ** 32
                    base = np.array([218.0, 126.0, 78.0])  # warm terracotta sphere
                    rgb = np.clip(base * (0.28 + 0.66 * ndotl)[:, None] + 65.0 * spec[:, None], 0.0, 255.0).astype(
                        np.uint8
                    )
                    tri_scr_list.append(s_scr[vt])
                    # Slight depth bias (+0.018 m) prevents centroid tie-break z-fighting against resting cloth
                    tri_depth_list.append((s_z[vt[:, 0]] + s_z[vt[:, 1]] + s_z[vt[:, 2]]) / 3.0 + 0.018)
                    tri_color_list.append(rgb)
                    tri_edge_flag_list.append(np.zeros(vt.shape[0], dtype=bool))

        # --- C. Rounded Table obstacle triangles ---
        if sim.config.table.enabled and self._table_verts is not None and self._table_tris is not None:
            tv, tt = self._table_verts, self._table_tris
            t_scr, t_z, t_valid = self.camera.project(tv, self.vp_width, self.vp_height)
            t_vis = t_valid[tt[:, 0]] & t_valid[tt[:, 1]] & t_valid[tt[:, 2]]
            if np.any(t_vis):
                vt = tt[t_vis]
                p0, p1, p2 = tv[vt[:, 0]], tv[vt[:, 1]], tv[vt[:, 2]]
                raw_n = np.cross(p1 - p0, p2 - p0)
                n_len = np.linalg.norm(raw_n, axis=1, keepdims=True)
                non_deg = n_len[:, 0] > 1e-10
                vt = vt[non_deg]
                normals = raw_n[non_deg] / n_len[non_deg]
                centers = (p0[non_deg] + p1[non_deg] + p2[non_deg]) / 3.0
                view_dirs = eye[None, :] - centers
                front = np.sum(normals * view_dirs, axis=1) > 0.0
                if np.any(front):
                    vt = vt[front]
                    normals = normals[front]
                    view_dirs = view_dirs[front] / np.maximum(
                        np.linalg.norm(view_dirs[front], axis=1, keepdims=True), 1e-12
                    )
                    ndotl = np.maximum(0.0, normals @ self.light_dir)
                    half_v = self.light_dir[None, :] + view_dirs
                    half_v /= np.maximum(np.linalg.norm(half_v, axis=1, keepdims=True), 1e-12)
                    spec = np.maximum(0.0, np.sum(normals * half_v, axis=1)) ** 24
                    base = np.array([176.0, 138.0, 96.0])  # warm oak wood table
                    rgb = np.clip(base * (0.30 + 0.65 * ndotl)[:, None] + 38.0 * spec[:, None], 0.0, 255.0).astype(
                        np.uint8
                    )
                    tri_scr_list.append(t_scr[vt])
                    tri_depth_list.append((t_z[vt[:, 0]] + t_z[vt[:, 1]] + t_z[vt[:, 2]]) / 3.0 + 0.016)
                    tri_color_list.append(rgb)
                    tri_edge_flag_list.append(np.zeros(vt.shape[0], dtype=bool))

        # --- D. Unified back-to-front painter's rasterization ---
        if tri_scr_list:
            all_scr = np.rint(np.concatenate(tri_scr_list, axis=0)).astype(np.int32)
            all_depths = np.concatenate(tri_depth_list, axis=0)
            all_colors = np.concatenate(tri_color_list, axis=0)
            all_edges = np.concatenate(tri_edge_flag_list, axis=0)

            order = np.argsort(-all_depths)
            draw_poly = pygame.draw.polygon
            show_wire = self.show_wireframe_edges and not self.show_springs
            for idx in order:
                pts = (
                    (int(all_scr[idx, 0, 0]), int(all_scr[idx, 0, 1])),
                    (int(all_scr[idx, 1, 0]), int(all_scr[idx, 1, 1])),
                    (int(all_scr[idx, 2, 0]), int(all_scr[idx, 2, 1])),
                )
                c = (int(all_colors[idx, 0]), int(all_colors[idx, 1]), int(all_colors[idx, 2]))
                draw_poly(surface, c, pts)
                if show_wire and all_edges[idx]:
                    edge_c = (max(0, c[0] - 24), max(0, c[1] - 24), max(0, c[2] - 24))
                    draw_poly(surface, edge_c, pts, 1)

        # --- E. Optional Spring Topology Overlay (matching Figure 1 color legend) ---
        if self.show_springs:
            si = mesh.spring_i
            sj = mesh.spring_j
            stypes = mesh.spring_type
            s_valid = cloth_valid[si] & cloth_valid[sj]
            pts_int = np.rint(cloth_scr).astype(np.int32)
            spring_palette = {
                int(SpringType.BEND): (74, 198, 108),       # Green bend springs
                int(SpringType.SHEAR): (228, 92, 92),       # Red shear springs
                int(SpringType.STRUCTURAL): (78, 162, 248), # Blue structural springs
            }
            for stype_code, col in spring_palette.items():
                idxs = np.flatnonzero(s_valid & (stypes == stype_code))
                for e in idxs:
                    a, b = int(si[e]), int(sj[e])
                    pygame.draw.line(
                        surface,
                        col,
                        (int(pts_int[a, 0]), int(pts_int[a, 1])),
                        (int(pts_int[b, 0]), int(pts_int[b, 1])),
                        1,
                    )

        # --- F. Pinned particle markers (orange squares matching Figure 1) & hover/drag ring ---
        pinned_indices = np.flatnonzero(mesh.pinned & cloth_valid)
        for p_idx in pinned_indices:
            px, py = int(round(cloth_scr[p_idx, 0])), int(round(cloth_scr[p_idx, 1]))
            rect = pygame.Rect(px - 4, py - 4, 9, 9)
            pygame.draw.rect(surface, (245, 132, 38), rect)
            pygame.draw.rect(surface, (25, 25, 30), rect, 1)

        active_idx = sim.drag_particle_idx if sim.drag_particle_idx is not None else hovered_particle
        if active_idx is not None and cloth_valid[active_idx]:
            px, py = int(round(cloth_scr[active_idx, 0])), int(round(cloth_scr[active_idx, 1]))
            ring_col = (255, 232, 85) if sim.drag_particle_idx is not None else (140, 235, 255)
            pygame.draw.circle(surface, ring_col, (px, py), 8, 2)

        # --- G. Top-left viewport HUD overlay ---
        self._draw_viewport_hud(surface, sim, fps=fps, paused=paused, banner_text=banner_text)
        surface.set_clip(None)

        # --- H. Interactive Sidebar Control Panel ---
        if self.show_sidebar:
            self._draw_sidebar(surface, sim, buttons or [], paused=paused)

    def _draw_viewport_hud(
        self,
        surface: pygame.Surface,
        sim: ClothSimulator,
        fps: float,
        paused: bool,
        banner_text: str | None,
    ) -> None:
        metrics = sim.get_metrics()
        cfl_limit = sim.estimate_cfl_limit_s()
        cfl_exceeded = (cfl_limit is not None) and (sim.config.dt > cfl_limit * 1.15)

        hud_h = 176 if cfl_exceeded else 154
        hud_rect = pygame.Rect(14, 14, 366, hud_h)
        hud_surf = pygame.Surface((hud_rect.width, hud_rect.height), pygame.SRCALPHA)
        hud_surf.fill((16, 20, 28, 208))
        surface.blit(hud_surf, hud_rect.topleft)
        border_col = (232, 118, 62) if cfl_exceeded else (64, 82, 115)
        pygame.draw.rect(surface, border_col, hud_rect, 1, border_radius=6)

        title = banner_text or f"{sim.scene.label}  |  {sim.config.integrator.label}"
        surface.blit(self.font_title.render(title, True, (236, 242, 252)), (24, 20))

        if paused:
            status_tag = "PAUSED"
            status_col = (248, 196, 72)
        elif sim.is_blown_up():
            status_tag = "BLOWN UP!"
            status_col = (248, 82, 82)
        elif cfl_exceeded:
            status_tag = "CFL EXCEEDED"
            status_col = (252, 148, 68)
        else:
            status_tag = "RUNNING"
            status_col = (96, 226, 134)

        lines = [
            (f"Status: {status_tag:<12} FPS: {fps:5.1f}  Phys: {metrics['frame_physics_ms']:5.2f} ms", status_col),
            (
                f"Grid: {sim.mesh.rows}x{sim.mesh.cols} ({sim.mesh.num_particles} pts, {sim.mesh.num_springs} springs)",
                (196, 208, 226),
            ),
            (
                f"k = {sim.config.stiffness:6.0f} N/m   dt = {sim.config.dt*1000:4.2f} ms x {sim.config.substeps}",
                (196, 208, 226),
            ),
            (
                f"Max Stretch: {metrics['max_elongation_pct']:5.1f}%   Provot: {'ON (10%)' if sim.config.provot_enabled else 'OFF'}",
                (196, 208, 226),
            ),
            (
                f"Energy: {metrics['energy_total']:7.3f} J   CG Iters: {int(metrics['cg_iterations'])}   t = {sim.sim_time:5.2f}s",
                (196, 208, 226),
            ),
        ]
        if cfl_exceeded and cfl_limit is not None:
            lines.append(
                (
                    f"WARN: dt > CFL (~{cfl_limit*1000:.2f}ms); press [4] Implicit CG",
                    (255, 168, 88),
                )
            )

        for i, (line, col) in enumerate(lines):
            surface.blit(self.font_mono.render(line, True, col), (24, 46 + i * 20))

        # Bottom mouse hint bar
        hint = "L-Drag Cloth: Pull  |  R-Click Cloth: Pin/Unpin  |  Drag Empty: Orbit  |  Wheel: Zoom"
        hint_surf = self.font_ui.render(hint, True, (168, 180, 202))
        surface.blit(hint_surf, (16, self.vp_height - 26))

    def _draw_sidebar(
        self,
        surface: pygame.Surface,
        sim: ClothSimulator,
        buttons: List[UIButton],
        paused: bool,
    ) -> None:
        _ = (sim, paused)
        panel_x = self.vp_width
        panel_rect = pygame.Rect(panel_x, 0, self.sidebar_width, self.height)
        pygame.draw.rect(surface, (28, 33, 44), panel_rect)
        pygame.draw.line(surface, (58, 68, 88), (panel_x, 0), (panel_x, self.height), 2)

        surface.blit(
            self.font_title.render("Cloth Simulator Controls", True, (238, 243, 252)),
            (panel_x + 16, 14),
        )

        section_headers = [
            (46, "TIME INTEGRATOR (Keys 1-4)"),
            (182, "SCENE PRESETS (Keys F1-F4)"),
            (318, "PHYSICS & CONSTRAINTS"),
            (530, "VISUALIZATION & PLAYBACK"),
        ]
        for y_pos, text in section_headers:
            surface.blit(self.font_section.render(text, True, (132, 158, 202)), (panel_x + 16, y_pos))

        mouse_pos = pygame.mouse.get_pos() if pygame.display.get_init() and pygame.display.get_surface() else (-1, -1)
        for btn in buttons:
            active = btn.is_active()
            hovered = btn.rect.collidepoint(mouse_pos)
            if active:
                bg = (54, 116, 212) if not hovered else (68, 132, 230)
                border = (118, 174, 252)
                fg = (250, 252, 255)
            else:
                bg = (42, 49, 64) if not hovered else (54, 63, 82)
                border = (72, 84, 108)
                fg = (204, 214, 230)

            pygame.draw.rect(surface, bg, btn.rect, border_radius=5)
            pygame.draw.rect(surface, border, btn.rect, 1, border_radius=5)
            lbl = self.font_ui.render(btn.label, True, fg)
            lx = btn.rect.x + (btn.rect.width - lbl.get_width()) // 2
            ly = btn.rect.y + (btn.rect.height - lbl.get_height()) // 2
            surface.blit(lbl, (lx, ly))


class InteractiveClothApp:
    """Full interactive desktop 3D cloth simulator application."""

    STIFFNESS_PRESETS = [100.0, 300.0, 800.0, 2500.0, 6000.0]

    def __init__(self, width: int = 1280, height: int = 780, scene: SceneType = SceneType.PINNED_CURTAIN) -> None:
        pygame.init()
        pygame.display.set_caption("Mass-Spring 3D Cloth Simulation System")
        self.screen = pygame.display.set_mode((width, height))
        self.clock = pygame.time.Clock()

        self.sim = ClothSimulator(scene=scene)
        self.renderer = ClothRenderer3D(width=width, height=height, show_sidebar=True)
        self.paused = False
        self.running = True

        self.hovered_particle: int | None = None
        self.drag_cam_depth: float = 1.8
        self.orbiting = False
        self.panning = False
        self.last_mouse = (0, 0)

        self.buttons = self._build_buttons()

    def _build_buttons(self) -> List[UIButton]:
        px = self.renderer.vp_width + 16
        bw_full = self.renderer.sidebar_width - 32
        bw_half = (bw_full - 8) // 2
        bh = 26
        btns: List[UIButton] = []

        # 1. Integrators (4 rows)
        integrators = [
            ("[1] Explicit Euler", IntegratorType.EXPLICIT_EULER),
            ("[2] Semi-Implicit Euler", IntegratorType.SEMI_IMPLICIT_EULER),
            ("[3] Verlet Integration", IntegratorType.VERLET),
            ("[4] Implicit Euler (CG)", IntegratorType.IMPLICIT_EULER),
        ]
        for i, (text, scheme) in enumerate(integrators):
            rect = pygame.Rect(px, 68 + i * 27, bw_full, bh)
            btns.append(
                UIButton(
                    rect=rect,
                    label=text,
                    callback=lambda s=scheme: self._switch_integrator(s),
                    is_active=lambda s=scheme: self.sim.config.integrator == s,
                )
            )

        # 2. Scenes (4 rows)
        scenes = [
            ("[F1] Pinned Curtain + Sphere", SceneType.PINNED_CURTAIN),
            ("[F2] Sphere Drape", SceneType.SPHERE_DRAPE),
            ("[F3] Table Edge Drape", SceneType.TABLE_DRAPE),
            ("[F4] Flag in Wind", SceneType.WIND_FLAG),
        ]
        for i, (text, sc) in enumerate(scenes):
            rect = pygame.Rect(px, 204 + i * 27, bw_full, bh)
            btns.append(
                UIButton(
                    rect=rect,
                    label=text,
                    callback=lambda s=sc: self._switch_scene(s),
                    is_active=lambda s=sc: self.sim.scene == s,
                )
            )

        # 3. Physics & Constraints
        btns.append(
            UIButton(
                rect=pygame.Rect(px, 342, bw_half, bh),
                label="[W] Wind",
                callback=self._toggle_wind,
                is_active=lambda: self.sim.config.wind_enabled,
            )
        )
        btns.append(
            UIButton(
                rect=pygame.Rect(px + bw_half + 8, 342, bw_half, bh),
                label="[P] Provot 10%",
                callback=self._toggle_provot,
                is_active=lambda: self.sim.config.provot_enabled,
            )
        )
        btns.append(
            UIButton(
                rect=pygame.Rect(px, 374, bw_half, bh),
                label="[O] Obstacle",
                callback=self._toggle_obstacle,
                is_active=lambda: self.sim.config.sphere.enabled or self.sim.config.table.enabled,
            )
        )
        btns.append(
            UIButton(
                rect=pygame.Rect(px + bw_half + 8, 374, bw_half, bh),
                label="[G] Ground",
                callback=self._toggle_ground,
                is_active=lambda: self.sim.config.ground_enabled,
            )
        )

        # Stiffness preset buttons
        for idx, k_val in enumerate(self.STIFFNESS_PRESETS):
            col_i = idx % 2
            row_i = idx // 2
            w_btn = bw_full if idx == len(self.STIFFNESS_PRESETS) - 1 and col_i == 0 else bw_half
            rect = pygame.Rect(px + col_i * (bw_half + 8), 412 + row_i * 30, w_btn, bh)
            btns.append(
                UIButton(
                    rect=rect,
                    label=f"k = {int(k_val)} N/m",
                    callback=lambda kv=k_val: self.sim.set_stiffness(kv),
                    is_active=lambda kv=k_val: abs(self.sim.config.stiffness - kv) < 1.0,
                )
            )

        # 4. Visualization & Playback
        btns.append(
            UIButton(
                rect=pygame.Rect(px, 554, bw_half, bh),
                label="[M] Springs",
                callback=self._toggle_springs,
                is_active=lambda: self.renderer.show_springs,
            )
        )
        btns.append(
            UIButton(
                rect=pygame.Rect(px + bw_half + 8, 554, bw_half, bh),
                label="[H] Strain Map",
                callback=self._toggle_heatmap,
                is_active=lambda: self.renderer.show_strain_heatmap,
            )
        )
        btns.append(
            UIButton(
                rect=pygame.Rect(px, 588, bw_half, bh),
                label="[Space] Pause",
                callback=self._toggle_pause,
                is_active=lambda: self.paused,
            )
        )
        btns.append(
            UIButton(
                rect=pygame.Rect(px + bw_half + 8, 588, bw_half, bh),
                label="[S] Step Once",
                callback=self._step_once,
                is_active=lambda: False,
            )
        )
        btns.append(
            UIButton(
                rect=pygame.Rect(px, 622, bw_full, 30),
                label="[R] Reset Cloth Simulation",
                callback=self.sim.reset,
                is_active=lambda: False,
            )
        )
        return btns

    def _switch_integrator(self, scheme: IntegratorType) -> None:
        self.sim.set_integrator(scheme)
        if scheme == IntegratorType.IMPLICIT_EULER:
            # Showcase Baraff & Witkin large-step efficiency interactively
            self.sim.config.dt = 0.006
            self.sim.config.substeps = 2
        else:
            # Within CFL stability limit for default k = 100..450 N/m; exceeds CFL at k >= 800 N/m
            self.sim.config.dt = 0.001
            self.sim.config.substeps = 10

    def _switch_scene(self, scene: SceneType) -> None:
        prev_scheme = self.sim.config.integrator
        self.sim.load_scene(scene)
        self._switch_integrator(prev_scheme)
        if scene in (SceneType.SPHERE_DRAPE, SceneType.TABLE_DRAPE):
            self.renderer.camera.pitch = 0.42
            self.renderer.camera.yaw = 0.62
            self.renderer.camera.distance = 1.95
            self.renderer.camera.target[:] = (0.0, 0.34, 0.0)
        else:
            self.renderer.camera.pitch = 0.24
            self.renderer.camera.yaw = 0.48
            self.renderer.camera.distance = 2.10
            self.renderer.camera.target[:] = (0.0, 0.44, 0.0)

    def _toggle_wind(self) -> None:
        self.sim.config.wind_enabled = not self.sim.config.wind_enabled

    def _toggle_provot(self) -> None:
        self.sim.config.provot_enabled = not self.sim.config.provot_enabled

    def _toggle_obstacle(self) -> None:
        if self.sim.scene == SceneType.TABLE_DRAPE:
            self.sim.config.table.enabled = not self.sim.config.table.enabled
        else:
            self.sim.config.sphere.enabled = not self.sim.config.sphere.enabled

    def _toggle_ground(self) -> None:
        self.sim.config.ground_enabled = not self.sim.config.ground_enabled

    def _toggle_springs(self) -> None:
        self.renderer.show_springs = not self.renderer.show_springs

    def _toggle_heatmap(self) -> None:
        self.renderer.show_strain_heatmap = not self.renderer.show_strain_heatmap

    def _toggle_pause(self) -> None:
        self.paused = not self.paused

    def _step_once(self) -> None:
        self.paused = True
        self.sim.step_frame()

    def _cycle_stiffness(self) -> None:
        curr = self.sim.config.stiffness
        for idx, kv in enumerate(self.STIFFNESS_PRESETS):
            if abs(curr - kv) < 1.0:
                self.sim.set_stiffness(self.STIFFNESS_PRESETS[(idx + 1) % len(self.STIFFNESS_PRESETS)])
                return
        self.sim.set_stiffness(self.STIFFNESS_PRESETS[0])

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                self._handle_key(event.key)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                self._handle_mouse_down(event)
            elif event.type == pygame.MOUSEBUTTONUP:
                self._handle_mouse_up(event)
            elif event.type == pygame.MOUSEMOTION:
                self._handle_mouse_motion(event)
            elif event.type == pygame.MOUSEWHEEL:
                factor = 0.90 if event.y > 0 else 1.11
                self.renderer.camera.distance = float(np.clip(self.renderer.camera.distance * factor, 0.75, 5.0))

    def _handle_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_1:
            self._switch_integrator(IntegratorType.EXPLICIT_EULER)
        elif key == pygame.K_2:
            self._switch_integrator(IntegratorType.SEMI_IMPLICIT_EULER)
        elif key == pygame.K_3:
            self._switch_integrator(IntegratorType.VERLET)
        elif key == pygame.K_4:
            self._switch_integrator(IntegratorType.IMPLICIT_EULER)
        elif key == pygame.K_F1:
            self._switch_scene(SceneType.PINNED_CURTAIN)
        elif key == pygame.K_F2:
            self._switch_scene(SceneType.SPHERE_DRAPE)
        elif key == pygame.K_F3:
            self._switch_scene(SceneType.TABLE_DRAPE)
        elif key == pygame.K_F4:
            self._switch_scene(SceneType.WIND_FLAG)
        elif key == pygame.K_w:
            self._toggle_wind()
        elif key == pygame.K_p:
            self._toggle_provot()
        elif key == pygame.K_m:
            self._toggle_springs()
        elif key == pygame.K_h:
            self._toggle_heatmap()
        elif key == pygame.K_k:
            self._cycle_stiffness()
        elif key == pygame.K_o:
            self._toggle_obstacle()
        elif key == pygame.K_g:
            self._toggle_ground()
        elif key == pygame.K_SPACE:
            self._toggle_pause()
        elif key == pygame.K_s:
            self._step_once()
        elif key == pygame.K_r:
            self.sim.reset()

    def _handle_mouse_down(self, event: pygame.event.Event) -> None:
        mx, my = event.pos
        self.last_mouse = (mx, my)

        # Check sidebar buttons first
        if mx >= self.renderer.vp_width:
            if event.button == 1:
                for btn in self.buttons:
                    if btn.rect.collidepoint(mx, my):
                        btn.callback()
                        return
            return

        picked, depth = self.renderer.camera.pick_particle(
            self.sim.mesh.pos, mx, my, self.renderer.vp_width, self.renderer.vp_height
        )
        mods = pygame.key.get_mods()
        if event.button == 1:
            if (mods & pygame.KMOD_SHIFT) != 0:
                self.panning = True
            elif picked is not None:
                self.drag_cam_depth = depth
                target = self.renderer.camera.unproject_at_depth(
                    mx, my, self.drag_cam_depth, self.renderer.vp_width, self.renderer.vp_height
                )
                self.sim.start_drag(picked, target)
            else:
                self.orbiting = True
        elif event.button == 2:
            self.panning = True
        elif event.button == 3:
            if picked is not None:
                self.sim.toggle_pin(picked)
            else:
                self.orbiting = True

    def _handle_mouse_up(self, event: pygame.event.Event) -> None:
        if event.button == 1:
            self.sim.end_drag()
            self.orbiting = False
            self.panning = False
        elif event.button == 2:
            self.panning = False
        elif event.button == 3:
            self.orbiting = False

    def _handle_mouse_motion(self, event: pygame.event.Event) -> None:
        mx, my = event.pos
        dx = mx - self.last_mouse[0]
        dy = my - self.last_mouse[1]
        self.last_mouse = (mx, my)

        if self.sim.drag_particle_idx is not None:
            target = self.renderer.camera.unproject_at_depth(
                mx, my, self.drag_cam_depth, self.renderer.vp_width, self.renderer.vp_height
            )
            self.sim.update_drag(target)
        elif self.orbiting:
            self.renderer.camera.yaw -= 0.007 * dx
            self.renderer.camera.pitch = float(np.clip(self.renderer.camera.pitch + 0.007 * dy, -1.35, 1.42))
        elif self.panning:
            _, right, up, _ = self.renderer.camera.basis()
            scale = 0.0018 * self.renderer.camera.distance
            self.renderer.camera.target -= dx * scale * right
            self.renderer.camera.target += dy * scale * up
        else:
            self.hovered_particle, _ = self.renderer.camera.pick_particle(
                self.sim.mesh.pos, mx, my, self.renderer.vp_width, self.renderer.vp_height
            )

    def run(self, max_frames: int | None = None) -> None:
        """Run the interactive real-time simulation loop."""
        frames = 0
        while self.running:
            self._handle_events()
            if not self.paused and not self.sim.is_blown_up():
                self.sim.step_frame()

            fps = self.clock.get_fps()
            self.renderer.render_scene(
                self.screen,
                self.sim,
                hovered_particle=self.hovered_particle,
                fps=fps,
                paused=self.paused,
                buttons=self.buttons,
            )
            pygame.display.flip()
            self.clock.tick(60)

            frames += 1
            if max_frames is not None and frames >= max_frames:
                break

        pygame.quit()
