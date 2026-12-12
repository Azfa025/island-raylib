"""Offline software preview renderer.

This tool does not use OpenGL.  It rasterises the exact same `MeshData` that the
raylib renderer uploads, using a NumPy z-buffer, so the static composition can
be inspected on a headless machine.  It is a development aid, not part of the
interactive application.

    python tools/preview.py --out docs/preview.png --seconds 2.5
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import zlib

import numpy as np

# allow "python tools/preview.py" from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DEFAULT_APP, Palette  # noqa: E402
from environment.beach import build_beach_mesh, build_diorama_base  # noqa: E402
from environment.birds import build_bird_mesh  # noqa: E402
from environment.campfire import build_smoke_puffs  # noqa: E402
from environment.clouds import build_cloud_mesh  # noqa: E402
from environment.grass import Grass  # noqa: E402
from environment.palm import build_leaf_mesh  # noqa: E402
from environment.ship import build_wake_mesh  # noqa: E402
from core.camera import FlyCamera  # noqa: E402
from core.simulation import Simulation  # noqa: E402
from modules.particles import FLAME, SPARK  # noqa: E402


# --------------------------------------------------------------------------
# png writer
# --------------------------------------------------------------------------
def write_png(path: str, image: np.ndarray) -> None:
    height, width, _ = image.shape
    raw = np.concatenate((np.zeros((height, 1), dtype=np.uint8),
                          image.reshape(height, width * 3)), axis=1)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw.tobytes(), 6))
    png += chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(png)


# --------------------------------------------------------------------------
# rasteriser
# --------------------------------------------------------------------------
def _rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    cx, sx = math.cos(pitch), math.sin(pitch)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    cz, sz = math.cos(roll), math.sin(roll)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return ry @ rx @ rz


class PreviewRenderer:
    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        image = np.zeros((height, width, 3), dtype=np.float64)
        top = np.array(Palette.SKY_TOP, dtype=np.float64) / 255.0
        mid = np.array(Palette.SKY_MID, dtype=np.float64) / 255.0
        horizon = np.array(Palette.SKY_HORIZON, dtype=np.float64) / 255.0
        split = int(height * 0.52)
        for y in range(height):
            if y < split:
                t = y / max(split - 1, 1)
                image[y, :, :] = top * (1 - t) + mid * t
            else:
                t = (y - split) / max(height - split - 1, 1)
                image[y, :, :] = mid * (1 - t) + horizon * t
        self.image = image
        self.zbuffer = np.full((height, width), np.inf, dtype=np.float64)

        # soft sun in the upper left
        yy, xx = np.mgrid[0:height, 0:width]
        sx, sy = width * 0.22, height * 0.20
        dist = np.hypot(xx - sx, yy - sy)
        glow = np.clip(1.0 - dist / 320.0, 0.0, 1.0) ** 2.2
        self.image += glow[..., None] * np.array([60.0, 44.0, 18.0]) / 255.0
        disc = np.clip(1.0 - dist / 34.0, 0.0, 1.0) ** 0.4
        self.image = self.image * (1 - disc[..., None]) + (np.array([255.0, 248.0, 224.0]) / 255.0) * disc[..., None]

    # ------------------------------------------------------------------ project
    def _project(self, points: np.ndarray, camera: FlyCamera):
        forward = camera.forward
        right = camera.right
        up = np.cross(right, forward)
        rel = points - camera.position
        x = rel @ right
        y = rel @ up
        z = rel @ forward
        focal = 0.5 * self.height / math.tan(math.radians(camera.fov) * 0.5)
        aspect = self.width / self.height
        sx = self.width * 0.5 + (x / (z * aspect)) * focal
        sy = self.height * 0.5 - (y / z) * focal
        return sx, sy, z

    def _triangles(self, mesh):
        if mesh.indices is not None:
            idx = mesh.indices.astype(np.int64).reshape(-1, 3)
            return mesh.vertices[idx], mesh.colors[idx]
        verts = mesh.vertices.reshape(-1, 3, 3)
        colors = mesh.colors.reshape(-1, 3, 4)
        return verts, colors

    def draw_mesh(self, mesh, transform: np.ndarray | None = None,
                  alpha: bool = False, tint=None) -> None:
        verts, colors = self._triangles(mesh)
        if verts.shape[0] == 0:
            return
        if transform is not None:
            verts = verts @ transform[:3, :3].T + transform[:3, 3]
        if alpha:
            # painter's algorithm for transparent geometry
            depth_order = np.argsort(-self._view_depth(verts.mean(axis=1)))
            verts = verts[depth_order]
            colors = colors[depth_order]
        for i in range(verts.shape[0]):
            self._raster_triangle(verts[i], colors[i], alpha=alpha)

    def _view_depth(self, points):
        # camera is fixed for a preview; supplied later via attribute
        return points @ self.camera_forward

    def _raster_triangle(self, tri: np.ndarray, colors: np.ndarray,
                         alpha: bool = False) -> None:
        sx, sy, z = self._project(tri, self.camera)
        if np.any(z <= 0.06):
            return
        minx = max(int(np.floor(sx.min())), 0)
        maxx = min(int(np.ceil(sx.max())), self.width - 1)
        miny = max(int(np.floor(sy.min())), 0)
        maxy = min(int(np.ceil(sy.max())), self.height - 1)
        if minx > maxx or miny > maxy:
            return
        area = ((sx[1] - sx[0]) * (sy[2] - sy[0])
                - (sx[2] - sx[0]) * (sy[1] - sy[0]))
        if abs(area) < 1e-9:
            return
        ys, xs = np.mgrid[miny:maxy + 1, minx:maxx + 1]
        px = xs + 0.5
        py = ys + 0.5
        w0 = ((sx[1] - px) * (sy[2] - py) - (sx[2] - px) * (sy[1] - py)) / area
        w1 = ((sx[2] - px) * (sy[0] - py) - (sx[0] - px) * (sy[2] - py)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.001) & (w1 >= -0.001) & (w2 >= -0.001)
        if not np.any(inside):
            return
        depth = w0 * z[0] + w1 * z[1] + w2 * z[2]
        region_depth = self.zbuffer[miny:maxy + 1, minx:maxx + 1]
        if alpha:
            visible = inside & (depth < region_depth)
            if not np.any(visible):
                return
            rgb = (w0[..., None] * colors[0, :3] + w1[..., None] * colors[1, :3]
                   + w2[..., None] * colors[2, :3]) / 255.0
            a = (w0 * colors[0, 3] + w1 * colors[1, 3] + w2 * colors[2, 3]) / 255.0
            region = self.image[miny:maxy + 1, minx:maxx + 1]
            src = rgb * a[..., None]
            region[visible] = src[visible] + region[visible] * (1.0 - a[visible, None])
        else:
            mask = inside & (depth < region_depth)
            if not np.any(mask):
                return
            rgb = (w0[..., None] * colors[0, :3] + w1[..., None] * colors[1, :3]
                   + w2[..., None] * colors[2, :3]) / 255.0
            region = self.image[miny:maxy + 1, minx:maxx + 1]
            region[mask] = rgb[mask]
            region_depth[mask] = depth[mask]

    def draw_particles(self, sim: Simulation) -> None:
        particles = sim.particles
        idx = particles.active_indices()
        forward = self.camera_forward
        right = self.camera_right
        up = np.cross(right, forward)
        focal = 0.5 * self.height / math.tan(math.radians(self.camera.fov) * 0.5)
        for k in idx:
            p = particles.positions[k]
            rel = p - self.camera.position
            z = float(rel @ forward)
            if z <= 0.2:
                continue
            x = float(rel @ right)
            y = float(rel @ up)
            cx = self.width * 0.5 + (x / (z * (self.width / self.height))) * focal
            cy = self.height * 0.5 - (y / z) * focal
            size = particles.sizes[k] * focal / z
            if size < 0.5:
                continue
            ti = float(particles.ages[k] / max(particles.lifetimes[k], 1e-6))
            kind = int(particles.kinds[k])
            base = particles.colors[k]
            if kind == FLAME:
                rgb = base * (1 - ti) + np.array(Palette.FIRE_DEEP) * ti
                strength = max(0.0, 1.0 - ti) ** 1.4 * 0.32
            elif kind == SPARK:
                rgb = np.array(Palette.EMBER)
                strength = max(0.0, 1.0 - ti) ** 0.7 * 0.65
            else:
                rgb = base
                strength = max(0.0, 1.0 - ti) * 0.35
            radius = max(1, int(size * 1.6))
            x0, x1 = max(int(cx) - radius, 0), min(int(cx) + radius + 1, self.width)
            y0, y1 = max(int(cy) - radius, 0), min(int(cy) + radius + 1, self.height)
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d = np.hypot(xx - cx, yy - cy) / radius
            falloff = np.clip(1.0 - d, 0.0, 1.0) ** 2.0
            # depth test against opaque geometry
            depth = z * np.ones_like(falloff)
            visible = (depth < self.zbuffer[y0:y1, x0:x1]) & (falloff > 0.01)
            region = self.image[y0:y1, x0:x1]
            add = rgb[None, None, :] / 255.0 * (falloff * strength)[..., None]
            region[visible] += add[visible]

    def draw_smoke(self, positions, sizes, colors) -> None:
        forward = self.camera_forward
        right = self.camera_right
        up = np.cross(right, forward)
        focal = 0.5 * self.height / math.tan(math.radians(self.camera.fov) * 0.5)
        for i in range(positions.shape[0]):
            rel = positions[i] - self.camera.position
            z = float(rel @ forward)
            if z <= 0.2:
                continue
            x = float(rel @ right)
            y = float(rel @ up)
            cx = self.width * 0.5 + (x / (z * (self.width / self.height))) * focal
            cy = self.height * 0.5 - (y / z) * focal
            radius = max(2, int(float(sizes[i]) * 0.62 * focal / z))
            x0, x1 = max(int(cx) - radius, 0), min(int(cx) + radius + 1, self.width)
            y0, y1 = max(int(cy) - radius, 0), min(int(cy) + radius + 1, self.height)
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d = np.hypot(xx - cx, yy - cy) / radius
            falloff = np.clip(1.0 - d, 0.0, 1.0) ** 1.7
            a = (colors[i, 3] / 255.0) * falloff
            visible = (self.zbuffer[y0:y1, x0:x1] > z) & (a > 0.004)
            if not np.any(visible):
                continue
            src = colors[i, :3] / 255.0
            region = self.image[y0:y1, x0:x1]
            region[visible] = (src[None, None, :] * a[..., None]
                               + region * (1.0 - a[..., None]))[visible]

    def draw_glow(self, position, scale: float, color, sim: Simulation) -> None:
        forward = self.camera_forward
        right = self.camera_right
        up = np.cross(right, forward)
        rel = np.asarray(position) - self.camera.position
        z = float(rel @ forward)
        if z <= 0.2:
            return
        focal = 0.5 * self.height / math.tan(math.radians(self.camera.fov) * 0.5)
        x = float(rel @ right)
        y = float(rel @ up)
        cx = self.width * 0.5 + (x / (z * (self.width / self.height))) * focal
        cy = self.height * 0.5 - (y / z) * focal
        radius = max(2, int(scale * focal / z * 1.2))
        x0, x1 = max(int(cx) - radius, 0), min(int(cx) + radius + 1, self.width)
        y0, y1 = max(int(cy) - radius, 0), min(int(cy) + radius + 1, self.height)
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx - cx, yy - cy) / radius
        falloff = np.clip(1.0 - d, 0.0, 1.0) ** 2.2
        visible = (self.zbuffer[y0:y1, x0:x1] > z - 0.5) & (falloff > 0.01)
        add = np.asarray(color)[None, None, :] / 255.0 * (falloff * 0.28)[..., None]
        self.image[y0:y1, x0:x1][visible] += add[visible]

    def to_image(self) -> np.ndarray:
        return (np.clip(self.image, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="docs/preview.png")
    parser.add_argument("--seconds", type=float, default=3.2)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--camera", type=str, default="-7.5,7.2,19,-1.6,3,0",
                        help="x,y,z,target_x,target_y,target_z")
    parser.add_argument("--fov", type=float, default=48.0)
    args = parser.parse_args()

    config = DEFAULT_APP
    sim = Simulation(config)
    sim.warmup(args.seconds)
    output = os.path.abspath(args.out)

    camera = FlyCamera.looking_at(
        tuple(float(v) for v in args.camera.split(",")[:3]),
        tuple(float(v) for v in args.camera.split(",")[3:6]),
        speed=6.2,
        fov=args.fov,
    )
    renderer = PreviewRenderer(args.width, args.height)
    renderer.camera = camera
    renderer.camera_forward = camera.forward
    renderer.camera_right = camera.right

    # opaque static geometry
    renderer.draw_mesh(build_diorama_base(config.world))
    renderer.draw_mesh(build_beach_mesh(config.world))
    renderer.draw_mesh(sim.ocean.mesh)
    renderer.draw_mesh(Grass(config.world).mesh_at(sim.time, sim.fire_wind))
    renderer.draw_mesh(sim.campfire.mesh)
    flame_transform = np.eye(4)
    flame_transform[:3, 3] = sim.campfire.position
    renderer.draw_mesh(sim.campfire.flame_mesh_at(sim.time, sim.fire_wind), flame_transform)
    renderer.draw_mesh(sim.palm.trunk_mesh)
    transform = np.eye(4)
    transform[:3, :3] = _rotation_matrix(sim.ship.yaw, sim.ship.pitch, sim.ship.roll)
    transform[:3, 3] = sim.ship.position
    renderer.draw_mesh(sim.ship.mesh, transform)
    renderer.draw_mesh(sim.ship.cloth_mesh, transform)
    renderer.draw_mesh(build_cloud_mesh())
    renderer.draw_mesh(build_leaf_mesh(sim.palm))
    renderer.draw_mesh(build_bird_mesh(sim.flock, sim.time))

    # transparent wake and volumetric smoke puffs generated from the fluid grid
    renderer.draw_mesh(build_wake_mesh(sim.ship), alpha=True)
    puff_pos, puff_size, puff_color = build_smoke_puffs(
        sim.fluid, sim.campfire.position, camera.position, sim.time)
    renderer.draw_smoke(puff_pos, puff_size, puff_color)

    # fire glow + particles
    renderer.draw_glow(sim.campfire.glow_position + np.array([0, 0.35, 0]),
                       1.8, (126, 62, 225), sim)
    renderer.draw_particles(sim)

    write_png(output, renderer.to_image())
    print(f"wrote {output}  ({args.width}x{args.height}, {sim.time:.2f}s simulated)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
