"""raylib renderer: 3D diorama, translucent effects and the debug HUD.

Rendering is intentionally separated from simulation.  This module is the only
place that imports pyray; every mesh it draws is produced by the pure NumPy
environment modules.  Static geometry is uploaded once to the GPU; ocean, fronds
and birds reuse pre-sized dynamic vertex buffers, while fire, smoke and glow use
camera-facing effect billboards.
"""
from __future__ import annotations

import math

import numpy as np
import pyray as pr
from raylib import ffi

from config import Palette, TARGET_FPS, WINDOW_HEIGHT, WINDOW_WIDTH, TITLE, AppConfig
from core.camera import FlyCamera
from core.geometry import MeshData
from core.simulation import Simulation
from environment.beach import build_beach_mesh, build_diorama_base
from environment.birds import build_bird_mesh
from environment.campfire import build_smoke_puffs
from environment.clouds import build_cloud_mesh
from environment.grass import Grass
from environment.palm import build_leaf_mesh, build_palm_shadow
from environment.ship import build_wake_mesh
from modules.particles import FLAME, SPARK


def _color(rgb, alpha: int = 255) -> pr.Color:
    return pr.Color(int(rgb[0]), int(rgb[1]), int(rgb[2]), int(alpha))


TEXT = pr.Color(232, 242, 244, 255)
TEXT_DIM = pr.Color(150, 174, 181, 255)
ACCENT = pr.Color(96, 226, 208, 255)
GOLD = pr.Color(246, 197, 110, 255)
PANEL = pr.Color(7, 18, 27, 210)
PANEL_LINE = pr.Color(84, 176, 184, 90)
BAD = pr.Color(255, 120, 110, 255)
WARN = pr.Color(255, 205, 110, 255)
GOOD = pr.Color(120, 230, 160, 255)


class GpuMesh:
    """Owns a raylib Mesh, its CFFI buffers and a shared material."""

    def __init__(self, data: MeshData, material, dynamic: bool = False) -> None:
        self.material = material
        self.dynamic = dynamic
        self.mesh = pr.Mesh()
        self._identity = pr.matrix_identity()
        self._arrays = None
        self._upload(data)

    def _upload(self, data: MeshData) -> None:
        verts = np.ascontiguousarray(data.vertices, dtype=np.float32)
        normals = np.ascontiguousarray(data.normals, dtype=np.float32)
        colors = np.ascontiguousarray(data.colors, dtype=np.uint8)
        if colors.shape[1] != 4:
            raise ValueError("vertex colours must be RGBA")
        count = verts.shape[0]
        texcoords = np.zeros((count, 2), dtype=np.float32)
        indices16 = None
        if data.indices is not None:
            if int(data.indices.max()) > 65535:
                raise ValueError("mesh has too many vertices for 16-bit indices")
            indices16 = np.ascontiguousarray(data.indices, dtype=np.uint16)
            triangle_count = indices16.size // 3
        else:
            triangle_count = count // 3

        self._arrays = (verts, normals, colors, texcoords, indices16)
        self.mesh.vertexCount = int(count)
        self.mesh.triangleCount = int(triangle_count)
        self.mesh.vertices = ffi.cast("float *", ffi.from_buffer(verts))
        self.mesh.normals = ffi.cast("float *", ffi.from_buffer(normals))
        self.mesh.texcoords = ffi.cast("float *", ffi.from_buffer(texcoords))
        self.mesh.colors = ffi.cast("unsigned char *", ffi.from_buffer(colors))
        self.mesh.indices = (ffi.cast("unsigned short *", ffi.from_buffer(indices16))
                             if indices16 is not None else ffi.NULL)
        pr.upload_mesh(self.mesh, self.dynamic)

    def update(self, data: MeshData) -> None:
        if not self.dynamic:
            return
        verts = np.ascontiguousarray(data.vertices, dtype=np.float32)
        colors = np.ascontiguousarray(data.colors, dtype=np.uint8)
        if verts.shape[0] != self.mesh.vertexCount or colors.shape[0] != self.mesh.vertexCount:
            # topology changed (e.g. wake trail length): rebuild the buffers
            pr.unload_mesh(self.mesh)
            self.mesh = pr.Mesh()
            self._upload(data)
            return
        pr.update_mesh_buffer(self.mesh, 0, ffi.cast("void *", ffi.from_buffer(verts)),
                              verts.nbytes, 0)
        pr.update_mesh_buffer(self.mesh, 3, ffi.cast("void *", ffi.from_buffer(colors)),
                              colors.nbytes, 0)
        # keep the CPU-side pointers valid too (raylib keeps them in the Mesh
        # struct even though the VAO is what actually renders)
        self.mesh.vertices = ffi.cast("float *", ffi.from_buffer(verts))
        self.mesh.colors = ffi.cast("unsigned char *", ffi.from_buffer(colors))
        self._arrays = (verts, self._arrays[1], colors, self._arrays[3], self._arrays[4])

    def draw(self) -> None:
        pr.draw_mesh(self.mesh, self.material, self._identity)

    def unload(self) -> None:
        pr.unload_mesh(self.mesh)


class Renderer:
    def __init__(self, simulation: Simulation, config: AppConfig) -> None:
        self.simulation = simulation
        self.config = config
        pr.set_config_flags(pr.FLAG_VSYNC_HINT)
        pr.init_window(WINDOW_WIDTH, WINDOW_HEIGHT, TITLE)
        if not pr.is_window_ready():
            raise RuntimeError("raylib could not create an OpenGL window")
        pr.set_target_fps(TARGET_FPS)
        pr.set_exit_key(pr.KEY_NULL)
        pr.disable_cursor()

        self.material = pr.load_material_default()
        self.glow_texture = self._make_glow_texture()
        self.camera = pr.Camera3D(pr.Vector3(-7, 7.5, 17), pr.Vector3(0, 1.2, 0),
                                  pr.Vector3(0, 1, 0), 48.0, pr.CAMERA_PERSPECTIVE)

        static = {
            "base": build_diorama_base(config.world),
            "beach": build_beach_mesh(config.world),
            "clouds": build_cloud_mesh(),
            "campfire": simulation.campfire.mesh,
            "ship": simulation.ship.mesh,
        }
        self.static = {name: GpuMesh(mesh, self.material) for name, mesh in static.items()}
        self.ocean = GpuMesh(simulation.ocean.mesh, self.material, dynamic=True)
        leaves = build_leaf_mesh(simulation.palm)
        self.palm = GpuMesh(simulation.palm.trunk_mesh, self.material, dynamic=True)
        self.leaves = GpuMesh(leaves, self.material, dynamic=True)
        self.palm_shadow = GpuMesh(build_palm_shadow(simulation.palm, leaves),
                                   self.material, dynamic=True)
        self.birds = GpuMesh(build_bird_mesh(simulation.flock, 0.0),
                             self.material, dynamic=True)
        self.grass_model = Grass(config.world)
        self.grass = GpuMesh(self.grass_model.rest, self.material, dynamic=True)
        self.cloth = GpuMesh(simulation.ship.cloth_mesh, self.material, dynamic=True)
        self.flame = GpuMesh(simulation.campfire.flame_mesh_at(0.0, simulation.fire_wind),
                             self.material, dynamic=True)
        self._notice = ""
        self._notice_until = 0.0

    def notify(self, text: str, seconds: float = 2.2) -> None:
        """Show a short message about a module control at the bottom centre."""
        self._notice = text
        self._notice_until = pr.get_time() + seconds

    # --------------------------------------------------------------- resources
    def _make_glow_texture(self):
        size = 64
        image = pr.gen_image_color(size, size, pr.BLANK)
        if hasattr(pr, "image_draw_circle_gradient"):
            pr.image_draw_circle_gradient(image, pr.Vector2(32.0, 32.0), 30.0, pr.WHITE,
                                          pr.Color(255, 255, 255, 0))
        else:
            # Fallback for raylib < 6.2 (e.g. raylib 6.0.x), where
            # ImageDrawCircleGradient is not yet exposed by pyray.
            yy, xx = np.mgrid[0:size, 0:size]
            dist = np.hypot(xx - 32.0, yy - 32.0)
            alpha = np.clip(1.0 - dist / 30.0, 0.0, 1.0)
            pixels = np.frombuffer(
                ffi.buffer(image.data, size * size * 4), dtype=np.uint8
            ).reshape((size, size, 4))
            mask = alpha > 0.0
            pixels[mask, :3] = 255
            pixels[mask, 3] = np.round(alpha[mask] * 255.0).astype(np.uint8)
        texture = pr.load_texture_from_image(image)
        pr.set_texture_filter(texture, pr.TEXTURE_FILTER_BILINEAR)
        pr.unload_image(image)
        return texture

    def close(self) -> None:
        for mesh in self.static.values():
            mesh.unload()
        for mesh in (self.ocean, self.palm, self.leaves, self.palm_shadow, self.birds,
                     self.grass, self.cloth, self.flame):
            mesh.unload()
        pr.unload_texture(self.glow_texture)
        pr.unload_material(self.material)
        pr.enable_cursor()
        pr.close_window()

    # ------------------------------------------------------------------- frame
    def draw(self, camera: FlyCamera, fps: int, frame_ms: float, show_help: bool,
             screenshot: str | None = None) -> None:
        sim = self.simulation
        # dynamic GPU data
        self.ocean.update(sim.ocean.mesh)
        leaves = build_leaf_mesh(sim.palm)
        self.palm.update(sim.palm.trunk_mesh)
        self.leaves.update(leaves)
        self.palm_shadow.update(build_palm_shadow(sim.palm, leaves))
        self.birds.update(build_bird_mesh(sim.flock, sim.time))
        self.grass.update(self.grass_model.mesh_at(sim.time, sim.fire_wind))
        self.cloth.update(sim.ship.cloth_mesh)
        self.flame.update(sim.campfire.flame_mesh_at(sim.time, sim.fire_wind))

        self.camera.position = pr.Vector3(*[float(v) for v in camera.position])
        self.camera.target = pr.Vector3(*[float(v) for v in camera.target()])
        self.camera.up = pr.Vector3(0.0, 1.0, 0.0)
        self.camera.fovy = float(camera.fov)

        pr.begin_drawing()
        self._draw_sky()
        pr.begin_mode_3d(self.camera)
        pr.rl_disable_backface_culling()
        self._draw_opaque()
        self._draw_palm_shadow()
        self._draw_wake()
        self._draw_smoke(camera.position)
        self._draw_fire_and_particles()
        pr.rl_enable_backface_culling()
        pr.end_mode_3d()
        self._draw_vignette()
        self._draw_hud(camera, fps, frame_ms, show_help)
        if screenshot is not None:
            # flush the 2-D batch before reading the framebuffer; the actual
            # buffer swap in EndDrawing would leave a blank screenshot
            pr.rl_draw_render_batch_active()
            pr.take_screenshot(screenshot)
        pr.end_drawing()

    # --------------------------------------------------------------------- sky
    def _draw_sky(self) -> None:
        # A 2-D gradient does not clear the depth buffer.  Clear both colour
        # and depth first, otherwise last frame's depth values occlude parts of
        # the ocean and any moving object.
        pr.clear_background(_color(Palette.SKY_TOP))
        top = _color(Palette.SKY_TOP)
        mid = _color(Palette.SKY_MID)
        horizon = _color(Palette.SKY_HORIZON)
        split = int(WINDOW_HEIGHT * 0.52)
        pr.draw_rectangle_gradient_v(0, 0, WINDOW_WIDTH, split, top, mid)
        pr.draw_rectangle_gradient_v(0, split - 1, WINDOW_WIDTH,
                                     WINDOW_HEIGHT - split + 1, mid, horizon)

        pr.begin_blend_mode(pr.BLEND_ALPHA)
        sx = int(WINDOW_WIDTH * 0.22)
        sy = int(WINDOW_HEIGHT * 0.20)
        pr.draw_circle_gradient(pr.Vector2(sx, sy), 300,
                                pr.Color(255, 231, 174, 42),
                                pr.Color(255, 231, 174, 0))
        pr.draw_circle_gradient(pr.Vector2(sx, sy), 120,
                                pr.Color(255, 244, 210, 110),
                                pr.Color(255, 240, 200, 0))
        pr.draw_circle(sx, sy, 33, pr.Color(255, 249, 226, 235))
        pr.end_blend_mode()

    # ----------------------------------------------------------------- opaque
    def _draw_opaque(self) -> None:
        self.static["base"].draw()
        self.static["beach"].draw()
        self.ocean.draw()
        self.grass.draw()
        self.static["campfire"].draw()
        self.palm.draw()
        self._draw_ship()
        pr.rl_push_matrix()
        pr.rl_rotatef(0.5 * self.simulation.time, 0.0, 1.0, 0.0)   # slow drift
        self.static["clouds"].draw()
        pr.rl_pop_matrix()
        self.leaves.draw()
        self.birds.draw()

    def _draw_ship(self) -> None:
        ship = self.simulation.ship
        pr.rl_push_matrix()
        pr.rl_translatef(float(ship.position[0]), float(ship.position[1]),
                         float(ship.position[2]))
        pr.rl_rotatef(math.degrees(ship.yaw), 0.0, 1.0, 0.0)
        pr.rl_rotatef(math.degrees(ship.pitch), 1.0, 0.0, 0.0)
        pr.rl_rotatef(math.degrees(ship.roll), 0.0, 0.0, 1.0)
        self.static["ship"].draw()
        self.cloth.draw()
        pr.rl_pop_matrix()

    # --------------------------------------------------------------- transparent
    def _draw_palm_shadow(self) -> None:
        pr.begin_blend_mode(pr.BLEND_ALPHA)
        pr.rl_disable_depth_mask()
        self.palm_shadow.draw()
        pr.rl_enable_depth_mask()
        pr.end_blend_mode()

    def _draw_wake(self) -> None:
        wake = build_wake_mesh(self.simulation.ship)
        if wake.triangle_count == 0:
            return
        pr.begin_blend_mode(pr.BLEND_ALPHA)
        pr.rl_disable_depth_mask()
        verts = wake.vertices
        colors = wake.colors
        for i in range(0, verts.shape[0], 3):
            c = colors[i]
            pr.draw_triangle_3d(
                pr.Vector3(float(verts[i, 0]), float(verts[i, 1]), float(verts[i, 2])),
                pr.Vector3(float(verts[i + 1, 0]), float(verts[i + 1, 1]), float(verts[i + 1, 2])),
                pr.Vector3(float(verts[i + 2, 0]), float(verts[i + 2, 1]), float(verts[i + 2, 2])),
                pr.Color(int(c[0]), int(c[1]), int(c[2]), int(c[3])),
            )
        pr.rl_enable_depth_mask()
        pr.end_blend_mode()

    def _draw_smoke(self, camera_position) -> None:
        positions, sizes, colors = build_smoke_puffs(
            self.simulation.fluid,
            self.simulation.campfire.position,
            np.asarray(camera_position, dtype=np.float64),
            self.simulation.time,
        )
        if positions.shape[0] == 0:
            return
        pr.begin_blend_mode(pr.BLEND_ALPHA)
        pr.rl_disable_depth_mask()
        for i in range(positions.shape[0]):
            c = colors[i]
            pr.draw_billboard(self.camera, self.glow_texture,
                              pr.Vector3(float(positions[i, 0]), float(positions[i, 1]),
                                         float(positions[i, 2])),
                              float(sizes[i]),
                              pr.Color(int(c[0]), int(c[1]), int(c[2]), int(c[3])))
        pr.rl_enable_depth_mask()
        pr.end_blend_mode()

    def _draw_fire_and_particles(self) -> None:
        sim = self.simulation
        pulse = 1.0 + 0.10 * math.sin(sim.time * 7.5) + 0.05 * math.sin(sim.time * 13.0)
        glow_pos = sim.campfire.glow_position
        fire_pos = sim.campfire.position
        # flame_level follows the emission keys (5 / 6): x0 shrinks the flame and
        # its glow to nothing, so the fire really goes out
        level = float(sim.flame_level)

        pr.rl_disable_depth_mask()
        if level > 0.01:
            # The solid low-poly flame silhouette is alpha blended; the sparks and
            # licks on top are additive so they glow without washing it out.
            pr.begin_blend_mode(pr.BLEND_ALPHA)
            pr.rl_push_matrix()
            pr.rl_translatef(float(fire_pos[0]), float(fire_pos[1]), float(fire_pos[2]))
            pr.rl_scalef(level, level, level)
            self.flame.draw()
            pr.rl_pop_matrix()
            pr.end_blend_mode()

        pr.begin_blend_mode(pr.BLEND_ADDITIVE)
        if level > 0.01:
            glow = min(1.0, level)
            pr.draw_billboard(self.camera, self.glow_texture,
                              pr.Vector3(float(glow_pos[0]), float(glow_pos[1] + 0.55 * level),
                                         float(glow_pos[2])),
                              2.10 * pulse * level, pr.Color(112, 52, 210, int(58 * glow)))
            pr.draw_billboard(self.camera, self.glow_texture,
                              pr.Vector3(float(glow_pos[0]), float(glow_pos[1] + 0.30 * level),
                                         float(glow_pos[2])),
                              1.10 * pulse * level, pr.Color(190, 124, 255, int(44 * glow)))

        particles = sim.particles
        idx = particles.active_indices()
        if idx.size:
            ages = particles.ages[idx]
            lives = particles.lifetimes[idx]
            t = np.clip(ages / np.maximum(lives, 1e-6), 0.0, 1.0)
            kinds = particles.kinds[idx]
            base = particles.colors[idx]
            sizes = particles.sizes[idx]
            deep = np.array(Palette.FIRE_DEEP, dtype=np.float64)
            for k in range(idx.size):
                ti = float(t[k])
                pk = int(kinds[k])
                if pk == FLAME:
                    size = float(sizes[k]) * (1.0 + 0.55 * math.sin(math.pi * ti)) * (1.0 - 0.30 * ti)
                    rgb = base[k] * (1.0 - ti) + deep * ti
                    alpha = int(120 * (1.0 - ti) ** 1.25)
                elif pk == SPARK:
                    size = float(sizes[k])
                    flicker = 0.65 + 0.35 * math.sin(sim.time * 22.0 + k * 1.7)
                    rgb = base[k]
                    alpha = int(190 * (1.0 - ti) ** 0.7 * flicker)
                else:
                    size = float(sizes[k]) * (1.0 + 0.35 * ti)
                    rgb = base[k]
                    alpha = int(145 * (1.0 - ti) ** 1.1)
                if alpha <= 2 or size <= 1e-4:
                    continue
                p = particles.positions[idx[k]]
                pr.draw_billboard(self.camera, self.glow_texture,
                                  pr.Vector3(float(p[0]), float(p[1]), float(p[2])),
                                  float(size), _color(rgb, alpha))
        pr.rl_enable_depth_mask()
        pr.end_blend_mode()

    # ---------------------------------------------------------------------- hud
    def _draw_vignette(self) -> None:
        pr.begin_blend_mode(pr.BLEND_ALPHA)
        pr.draw_rectangle_gradient_v(0, 0, WINDOW_WIDTH, 110,
                                     pr.Color(0, 0, 0, 90), pr.Color(0, 0, 0, 0))
        pr.draw_rectangle_gradient_v(0, WINDOW_HEIGHT - 120, WINDOW_WIDTH, 120,
                                     pr.Color(0, 0, 0, 0), pr.Color(0, 0, 0, 85))
        pr.end_blend_mode()

    def _draw_hud(self, camera: FlyCamera, fps: int, frame_ms: float,
                  show_help: bool) -> None:
        sim = self.simulation
        metrics = sim.metrics()
        controls = sim.controls()
        changed = controls["changed"]

        def live(key: str) -> pr.Color:
            # a module value the user changed with its key is drawn in gold
            return GOLD if changed[key] else TEXT

        x, y, w = 18, 18, 336
        h = 642
        right = x + w - 16
        self._panel(x, y, w, h)
        pr.draw_text("TROPICAL BEACH DIORAMA", x + 16, y + 12, 18, GOLD)
        pr.draw_text("UAS COMPUTER ANIMATION", x + 16, y + 33, 12, TEXT_DIM)
        pr.draw_line(x + 16, y + 52, x + w - 16, y + 52, PANEL_LINE)
        cursor_y = y + 62

        # GLOBAL
        fps_color = GOOD if fps >= 55 else (WARN if fps >= 40 else BAD)
        cursor_y = self._section("GLOBAL", x + 16, cursor_y)
        cursor_y = self._line("FPS", f"{fps}", x + 16, cursor_y, w, fps_color)
        cursor_y = self._line("Frame", f"{frame_ms:5.1f} ms", x + 16, cursor_y, w)
        cursor_y = self._line("Simulation", f"{metrics['total_ms']:5.1f} ms", x + 16, cursor_y, w)
        pos = camera.position
        cursor_y = self._line("Camera", f"{pos[0]:5.1f} {pos[1]:5.1f} {pos[2]:5.1f}",
                              x + 16, cursor_y, w)

        # SPLINE
        cursor_y += 4
        cursor_y = self._section("SPLINE", x + 16, cursor_y, "keys 1 / 2", right)
        cursor_y = self._line("Ship speed", f"{metrics['ship_speed']:.2f} m/s",
                              x + 16, cursor_y, w, live("ship_speed"))
        cursor_y = self._progress("Path progress", metrics["ship_progress"],
                                  x + 16, cursor_y, w - 32)

        # PARTICLES
        cursor_y += 4
        cursor_y = self._section("PARTICLES", x + 16, cursor_y, "keys 5 / 6", right)
        cursor_y = self._line("Active", f"{metrics['particles']}", x + 16, cursor_y, w)
        cursor_y = self._line("Emission rate", f"x{controls['fire_scale']:.1f}",
                              x + 16, cursor_y, w, live("fire_scale"))

        # BOIDS
        cursor_y += 4
        cursor_y = self._section("BOIDS", x + 16, cursor_y, "keys 7 / 8", right)
        cursor_y = self._line("Birds", f"{metrics['birds']}", x + 16, cursor_y, w)
        v = metrics["flock_velocity"]
        cursor_y = self._line("Avg velocity", f"{v[0]:5.2f} {v[1]:5.2f} {v[2]:5.2f}",
                              x + 16, cursor_y, w)
        cursor_y = self._line("Separation / nearest",
                              f"{controls['separation']:.1f} / {metrics['nearest_bird']:.2f} m",
                              x + 16, cursor_y, w, live("separation"))

        # FLUID
        cursor_y += 4
        cursor_y = self._section("FLUID", x + 16, cursor_y, "keys 9 / 0", right)
        cursor_y = self._line("Grid", metrics["fluid_grid"], x + 16, cursor_y, w)
        cursor_y = self._line("Step", f"{metrics['fluid_ms']:.2f} ms", x + 16, cursor_y, w)
        cursor_y = self._line("Ambient wind", f"{controls['wind']:+.2f} m/s",
                              x + 16, cursor_y, w, live("wind"))

        # SPRING-MASS
        cursor_y += 4
        cursor_y = self._section("SPRING-MASS", x + 16, cursor_y, "keys 3 / 4, G", right)
        cursor_y = self._line("Max displacement", f"{metrics['leaf_displacement']:.2f} m",
                              x + 16, cursor_y, w)
        cursor_y = self._line("Frond stiffness",
                              f"x{controls['spring_scale']:.2f}  k {controls['spring_k']:.0f}",
                              x + 16, cursor_y, w, live("spring_scale"))

        # INTERACTIONS (state indicators)
        cursor_y += 4
        cursor_y = self._section("INTERACTIONS", x + 16, cursor_y)
        fw = metrics["fire_wind"]
        self._line("Fluid -> leaves", f"{fw[0]:.2f} {fw[1]:.2f} m/s",
                   x + 16, cursor_y, w, ACCENT)
        self._line("Fluid -> boids", "active", x + 16, cursor_y + 18, w, ACCENT)
        self._line("Ship -> boids", "avoidance", x + 16, cursor_y + 36, w, ACCENT)

        # title / footer chips
        self._title_chip()
        pr.draw_text("WASD move   Q/E vertical   SHIFT boost   1-0, G module keys   "
                     "H help   ESC exit",
                     20, WINDOW_HEIGHT - 30, 14, pr.Color(230, 240, 240, 185))
        self._crosshair()
        if show_help:
            self._draw_help()
        self._draw_notice()

    def _draw_notice(self) -> None:
        remaining = self._notice_until - pr.get_time()
        if not self._notice or remaining <= 0.0:
            return
        alpha = min(1.0, remaining / 0.4)
        size = 18
        width = pr.measure_text(self._notice, size)
        x = (WINDOW_WIDTH - width) // 2
        y = WINDOW_HEIGHT - 86
        pr.draw_rectangle_rounded(pr.Rectangle(x - 18, y - 10, width + 36, size + 20),
                                  0.45, 8, pr.Color(7, 18, 27, int(225 * alpha)))
        pr.draw_rectangle_rounded_lines(pr.Rectangle(x - 18, y - 10, width + 36, size + 20),
                                        0.45, 8, pr.Color(246, 197, 110, int(160 * alpha)))
        pr.draw_text(self._notice, x, y, size, pr.Color(246, 197, 110, int(255 * alpha)))

    def _title_chip(self) -> None:
        text = "ONE PALM  |  ONE PURPLE FIRE  |  ONE SHIP  |  A FLOCK"
        width = pr.measure_text(text, 13)
        x = (WINDOW_WIDTH - width) // 2
        pr.draw_rectangle_rounded(pr.Rectangle(x - 14, 20, width + 28, 28),
                                  0.45, 8, pr.Color(6, 16, 24, 145))
        pr.draw_text(text, x, 27, 13, pr.Color(244, 232, 206, 220))

    def _panel(self, x: float, y: float, w: float, h: float) -> None:
        pr.draw_rectangle_rounded(pr.Rectangle(x, y, w, h), 0.035, 10, PANEL)
        pr.draw_rectangle_rounded_lines(pr.Rectangle(x, y, w, h), 0.035, 10, PANEL_LINE)

    def _section(self, label: str, x: float, y: float, keys: str | None = None,
                 right: float | None = None) -> float:
        pr.draw_text(label, int(x), int(y), 12, ACCENT)
        pr.draw_line(int(x), int(y + 17), int(x + 40), int(y + 17), ACCENT)
        if keys and right is not None:
            pr.draw_text(keys, int(right - pr.measure_text(keys, 12)), int(y), 12, GOLD)
        return y + 24

    def _line(self, label: str, value: str, x: float, y: float, width: float,
              color: pr.Color = TEXT) -> float:
        pr.draw_text(label, int(x), int(y), 14, TEXT_DIM)
        value_width = pr.measure_text(value, 14)
        pr.draw_text(value, int(x + width - 32 - value_width), int(y), 14, color)
        return y + 19

    def _progress(self, label: str, value: float, x: float, y: float,
                  width: float) -> float:
        pr.draw_text(label, int(x), int(y), 14, TEXT_DIM)
        pr.draw_text(f"{value * 100:5.1f}%", int(x + width - 46), int(y), 14, TEXT)
        bar_y = y + 18
        pr.draw_rectangle_rounded(pr.Rectangle(x, bar_y, width, 7), 0.5, 6,
                                  pr.Color(40, 65, 72, 220))
        pr.draw_rectangle_rounded(pr.Rectangle(x, bar_y, max(4.0, width * value), 7),
                                  0.5, 6, GOLD)
        return y + 32

    def _crosshair(self) -> None:
        cx, cy = WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2
        pr.draw_circle(cx, cy, 2.0, pr.Color(255, 255, 255, 170))
        pr.draw_line(cx - 10, cy, cx - 5, cy, pr.Color(255, 255, 255, 120))
        pr.draw_line(cx + 5, cy, cx + 10, cy, pr.Color(255, 255, 255, 120))
        pr.draw_line(cx, cy - 10, cx, cy - 5, pr.Color(255, 255, 255, 120))
        pr.draw_line(cx, cy + 5, cx, cy + 10, pr.Color(255, 255, 255, 120))

    def _draw_help(self) -> None:
        camera_rows = [
            ("W / S", "Fly forward / backward along view"),
            ("A / D", "Strafe left / right"),
            ("Q / E", "Rise / descend on world Y"),
            ("SHIFT", "Boost movement speed"),
            ("MOUSE", "Look (yaw + pitch, clamped)"),
            ("TAB", "Release / recapture the mouse"),
            ("R", "Reset the camera"),
            ("H", "Show / hide this help"),
            ("ESC", "Exit"),
        ]
        module_rows = [
            ("1 / 2", "A  Ship speed  - / +"),
            ("3 / 4", "C  Frond stiffness  - / +"),
            ("G", "C  Gust: kick the palm fronds"),
            ("5 / 6", "D  Fire emission rate  - / +"),
            ("7 / 8", "D  Boid separation weight  - / +"),
            ("9 / 0", "F  Ambient wind  left / right"),
            ("BKSP", "Reset all module parameters"),
        ]
        row_h = 21
        w = 372
        h = 52 + 22 + row_h * len(camera_rows) + 30 + row_h * len(module_rows) + 54
        x = WINDOW_WIDTH - w - 18
        y = 64
        self._panel(x, y, w, h)
        pr.draw_text("CONTROLS", x + 18, y + 14, 16, GOLD)
        pr.draw_line(x + 18, y + 38, x + w - 18, y + 38, PANEL_LINE)
        cy = y + 50
        for title, rows in (("CAMERA", camera_rows), ("MODULES (change the simulation)",
                                                      module_rows)):
            pr.draw_text(title, x + 18, cy, 12, TEXT_DIM)
            cy += 22
            for key, desc in rows:
                pr.draw_text(key, x + 18, cy, 14, ACCENT)
                pr.draw_text(desc, x + 100, cy, 14, TEXT)
                cy += row_h
            cy += 8
        pr.draw_text("Changed values turn gold in the HUD.", x + 18, cy, 13, TEXT_DIM)
        pr.draw_text("The simulation runs on one shared dt.", x + 18, cy + 20, 12,
                     pr.Color(120, 145, 150, 220))
