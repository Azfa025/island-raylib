"""Procedural mesh construction with baked stylised lighting.

The renderer never uses raylib's flat primitive colours for scene geometry:
every face is generated here with an outward normal and a pre-shaded vertex
colour.  This produces the low-poly / painted-miniature look while keeping the
GPU work to one vertex-buffer draw per object.

`MeshData` is pure NumPy, so the same geometry can be used by the raylib
renderer, unit tests and the software preview tool.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from config import WORLD

Color = tuple[float, float, float] | tuple[float, float, float, float] | np.ndarray

SUN_DIR = np.asarray(WORLD.sun_direction, dtype=np.float64)
SUN_DIR = SUN_DIR / np.linalg.norm(SUN_DIR)
# Warm key light + cool sky bounce.  Tuned for golden sand / turquoise water.
_AMBIENT = np.array([0.46, 0.52, 0.62])
_DIRECT = np.array([0.56, 0.51, 0.43])


def shade_color(color: Color, normal: np.ndarray) -> np.ndarray:
    """Lambert shade an RGB(A) colour and return RGBA uint8."""
    base = np.asarray(color, dtype=np.float64)
    rgb = base[:3] / 255.0
    alpha = int(base[3]) if base.size > 3 else 255
    n = np.asarray(normal, dtype=np.float64)
    length = float(np.linalg.norm(n))
    if length < 1e-12:
        n = np.array([0.0, 1.0, 0.0])
    else:
        n = n / length
    lambert = max(float(np.dot(n, SUN_DIR)), 0.0)
    light = _AMBIENT + _DIRECT * lambert
    rgb = np.clip(rgb * light, 0.0, 1.0)
    return np.array([int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255), alpha],
                    dtype=np.uint8)


def flat_color(color: Color) -> np.ndarray:
    """RGBA uint8 with no lighting (emissive surfaces)."""
    base = np.asarray(color, dtype=np.float64)
    alpha = int(base[3]) if base.size > 3 else 255
    rgb = np.clip(base[:3], 0.0, 255.0).astype(np.uint8)
    return np.array([rgb[0], rgb[1], rgb[2], alpha], dtype=np.uint8)


def shade_colors(colors: np.ndarray, normals: np.ndarray, *,
                 two_sided: bool = False) -> np.ndarray:
    """Vectorised lambert shading for arrays of RGB colours and normals.

    Used by per-frame geometry (palm fronds, birds, smoke) to avoid per-vertex
    Python calls while keeping the exact same light as the static meshes.
    """
    base = np.asarray(colors, dtype=np.float64) / 255.0
    n = np.asarray(normals, dtype=np.float64)
    if two_sided:
        lambert = np.abs(n @ SUN_DIR)
    else:
        lambert = np.clip(n @ SUN_DIR, 0.0, 1.0)
    light = _AMBIENT + _DIRECT * lambert[:, None]
    rgb = np.clip(base * light, 0.0, 1.0)
    out = np.empty((rgb.shape[0], 4), dtype=np.uint8)
    out[:, :3] = (rgb * 255.0).astype(np.uint8)
    out[:, 3] = 255
    return out


def jitter(color: Color, amount: float, rng: np.random.Generator,
           alpha: int | None = None) -> np.ndarray:
    """Small per-face value variation, the key to a hand-painted low-poly look."""
    base = np.asarray(color, dtype=np.float64)
    factor = 1.0 + rng.uniform(-amount, amount)
    rgb = np.clip(base[:3] * factor, 0.0, 255.0)
    a = int(base[3]) if base.size > 3 else 255
    if alpha is not None:
        a = alpha
    return np.array([int(rgb[0]), int(rgb[1]), int(rgb[2]), a], dtype=np.uint8)


@dataclass
class MeshData:
    vertices: np.ndarray       # (N, 3) float32
    normals: np.ndarray        # (N, 3) float32
    colors: np.ndarray         # (N, 4) uint8
    indices: np.ndarray | None = None  # (M,) uint32, optional

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def triangle_count(self) -> int:
        if self.indices is not None:
            return int(self.indices.size // 3)
        return int(self.vertices.shape[0] // 3)

    def transformed(self, rotation: np.ndarray | None = None,
                    translation=(0.0, 0.0, 0.0),
                    scale: float | tuple[float, float, float] = 1.0) -> "MeshData":
        verts = self.vertices.astype(np.float64) * np.asarray(scale, dtype=np.float64)
        if rotation is not None:
            verts = verts @ np.asarray(rotation, dtype=np.float64).T
        verts = (verts + np.asarray(translation, dtype=np.float64)).astype(np.float32)
        normals = self.normals.astype(np.float64)
        if rotation is not None:
            normals = normals @ np.asarray(rotation, dtype=np.float64).T
        normals = normals.astype(np.float32)
        return MeshData(verts, normals, self.colors.copy(),
                        None if self.indices is None else self.indices.copy())

    def with_alpha(self, alpha: int) -> "MeshData":
        colors = self.colors.copy()
        colors[:, 3] = alpha
        return MeshData(self.vertices.copy(), self.normals.copy(), colors,
                        None if self.indices is None else self.indices.copy())


def displaced(mesh: MeshData, offsets: np.ndarray) -> MeshData:
    """The same mesh with every vertex moved by `offsets` (cheap animation)."""
    return MeshData((mesh.vertices + offsets).astype(np.float32),
                    mesh.normals, mesh.colors)


def concat_meshes(meshes: list[MeshData]) -> MeshData:
    """Merge non-indexed triangle soups into one static mesh."""
    meshes = [m for m in meshes if m.vertex_count > 0]
    if not meshes:
        return MeshData(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32),
                        np.zeros((0, 4), np.uint8))
    if any(m.indices is not None for m in meshes):
        raise ValueError("concat_meshes only supports non-indexed soups")
    return MeshData(
        np.concatenate([m.vertices for m in meshes], axis=0),
        np.concatenate([m.normals for m in meshes], axis=0),
        np.concatenate([m.colors for m in meshes], axis=0),
    )


class MeshBuilder:
    """Accumulates flat-shaded triangles with baked lighting."""

    def __init__(self) -> None:
        self._verts: list[np.ndarray] = []
        self._normals: list[np.ndarray] = []
        self._colors: list[np.ndarray] = []

    @property
    def triangle_count(self) -> int:
        return len(self._verts) // 3

    def add_triangle(self, p0, p1, p2, color: Color, *, shade: bool = True,
                     normal: np.ndarray | None = None,
                     normal_hint: np.ndarray | None = None,
                     outward_from=None) -> None:
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        c = np.asarray(p2, dtype=np.float64)
        n = np.cross(b - a, c - a)
        length = float(np.linalg.norm(n))
        if length < 1e-10:
            return
        n = n / length
        hint = None
        if normal is not None:
            hint = np.asarray(normal, dtype=np.float64)
        elif normal_hint is not None:
            hint = np.asarray(normal_hint, dtype=np.float64)
        elif outward_from is not None:
            centroid = (a + b + c) / 3.0
            hint = centroid - np.asarray(outward_from, dtype=np.float64)
        if hint is not None and float(np.dot(n, hint)) < 0.0:
            b, c = c, b
            n = -n
        if shade:
            rgba = shade_color(color, n)
        else:
            rgba = flat_color(color)
        self._verts.extend((a.astype(np.float32), b.astype(np.float32), c.astype(np.float32)))
        self._normals.extend((n.astype(np.float32),) * 3)
        self._colors.extend((rgba,) * 3)

    def add_quad(self, p0, p1, p2, p3, color: Color, **kwargs) -> None:
        a, b, c, d = (np.asarray(p, dtype=np.float64) for p in (p0, p1, p2, p3))
        if "outward_from" not in kwargs:
            n = np.cross(b - a, c - a)
            if np.linalg.norm(n) > 1e-10:
                kwargs["outward_from"] = (a + b + c + d) / 4.0 - n
        self.add_triangle(a, b, c, color, **kwargs)
        self.add_triangle(a, c, d, color, **kwargs)

    # ---------------------------------------------------------------- boxes
    def add_box(self, center, size, color: Color, yaw: float = 0.0,
                shade: bool = True) -> None:
        cx, cy, cz = (float(v) for v in center)
        sx, sy, sz = (float(v) * 0.5 for v in size)
        c, s = math.cos(yaw), math.sin(yaw)
        corners = {}
        for ix in (0, 1):
            for iy in (0, 1):
                for iz in (0, 1):
                    x = (ix * 2 - 1) * sx
                    y = (iy * 2 - 1) * sy
                    z = (iz * 2 - 1) * sz
                    corners[(ix, iy, iz)] = np.array([
                        cx + x * c + z * s,
                        cy + y,
                        cz - x * s + z * c,
                    ])
        faces = (
            ((1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)),  # +X
            ((0, 0, 1), (0, 0, 0), (0, 1, 0), (0, 1, 1)),  # -X
            ((0, 1, 1), (1, 1, 1), (1, 1, 0), (0, 1, 0)),  # +Y
            ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),  # -Y
            ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),  # +Z
            ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)),  # -Z
        )
        for face in faces:
            pts = [corners[key] for key in face]
            self.add_quad(*pts, color, shade=shade, outward_from=(cx, cy, cz))

    # ------------------------------------------------------------ primitives
    def add_cylinder(self, p0, p1, radius0: float, radius1: float,
                     segments: int, color: Color, *, caps: bool = True,
                     shade: bool = True) -> None:
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        axis = b - a
        length = float(np.linalg.norm(axis))
        if length < 1e-9:
            return
        axis /= length
        ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(axis, ref)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        ring0 = []
        ring1 = []
        for i in range(segments):
            ang = 2.0 * math.pi * i / segments
            radial = u * math.cos(ang) + v * math.sin(ang)
            ring0.append(a + radial * radius0)
            ring1.append(b + radial * radius1)
        for i in range(segments):
            j = (i + 1) % segments
            mid_radial = (ring0[i] + ring0[j] + ring1[i] + ring1[j]) * 0.25 - (a + b) * 0.5
            self.add_quad(ring0[i], ring1[i], ring1[j], ring0[j], color,
                          shade=shade, normal_hint=mid_radial)
        if caps:
            for ring, point, sign in ((ring0, a, -1.0), (ring1, b, 1.0)):
                for i in range(segments):
                    j = (i + 1) % segments
                    self.add_triangle(point, ring[i], ring[j], color, shade=shade,
                                      normal_hint=axis * sign)

    def add_ellipsoid(self, center, radii, color: Color, *, segments: int = 10,
                      rings: int = 6, shade: bool = True,
                      color_jitter: float = 0.0, rng: np.random.Generator | None = None,
                      yaw: float = 0.0) -> None:
        cx, cy, cz = (float(v) for v in center)
        rx, ry, rz = (float(v) for v in radii)
        c, s = math.cos(yaw), math.sin(yaw)
        grid = []
        for j in range(rings + 1):
            phi = -math.pi / 2 + math.pi * j / rings
            row = []
            for i in range(segments):
                theta = 2.0 * math.pi * i / segments
                x = math.cos(phi) * math.cos(theta) * rx
                y = math.sin(phi) * ry
                z = math.cos(phi) * math.sin(theta) * rz
                row.append(np.array([cx + x * c + z * s, cy + y, cz - x * s + z * c]))
            grid.append(row)
        south = np.array([cx, cy - ry, cz])
        north = np.array([cx, cy + ry, cz])
        for i in range(segments):
            i2 = (i + 1) % segments
            col = jitter(color, color_jitter, rng) if color_jitter > 0 and rng else color
            self.add_triangle(south, grid[1][i], grid[1][i2], col, shade=shade,
                              outward_from=(cx, cy, cz))
        for j in range(1, rings - 1):
            for i in range(segments):
                i2 = (i + 1) % segments
                col = jitter(color, color_jitter, rng) if color_jitter > 0 and rng else color
                self.add_quad(grid[j][i], grid[j][i2], grid[j + 1][i2],
                              grid[j + 1][i], col, shade=shade,
                              outward_from=(cx, cy, cz))
        for i in range(segments):
            i2 = (i + 1) % segments
            col = jitter(color, color_jitter, rng) if color_jitter > 0 and rng else color
            self.add_triangle(north, grid[rings - 1][i2], grid[rings - 1][i],
                              col, shade=shade, outward_from=(cx, cy, cz))

    def add_rock(self, center, radius: float, seed: int, color: Color,
                 *, detail: int = 1, scale=(1.0, 1.0, 1.0),
                 color_variation: float = 0.10) -> None:
        rng = np.random.default_rng(seed)
        verts, faces = _icosphere(detail)
        perturb = rng.uniform(0.72, 1.20, size=len(verts))
        # squash bottom so rocks sit naturally on the sand
        verts = verts * perturb[:, None] * np.asarray(scale, dtype=np.float64)[None, :]
        verts[:, 1] = np.where(verts[:, 1] < 0.0, verts[:, 1] * 0.65, verts[:, 1])
        verts = verts * radius + np.asarray(center, dtype=np.float64)
        yaw = rng.uniform(0.0, math.tau)
        rot = np.array([[math.cos(yaw), 0.0, math.sin(yaw)],
                        [0.0, 1.0, 0.0],
                        [-math.sin(yaw), 0.0, math.cos(yaw)]])
        verts = (verts - np.asarray(center)) @ rot.T + np.asarray(center)
        for tri in faces:
            p0, p1, p2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
            self.add_triangle(p0, p1, p2, jitter(color, color_variation, rng),
                              outward_from=(center[0], center[1], center[2]))

    def add_disc(self, center, radius: float, segments: int, color: Color,
                 *, shade: bool = False) -> None:
        cx, cy, cz = (float(v) for v in center)
        for i in range(segments):
            a0 = math.tau * i / segments
            a1 = math.tau * (i + 1) / segments
            p0 = np.array([cx + radius * math.cos(a0), cy, cz + radius * math.sin(a0)])
            p1 = np.array([cx + radius * math.cos(a1), cy, cz + radius * math.sin(a1)])
            self.add_triangle(np.array([cx, cy, cz]), p0, p1, color,
                              shade=shade, normal_hint=(0.0, 1.0, 0.0))

    def add_line(self, p0, p1, radius: float, color: Color, segments: int = 4) -> None:
        self.add_cylinder(p0, p1, radius, radius, segments, color, caps=False)

    def build(self) -> MeshData:
        if not self._verts:
            return MeshData(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32),
                            np.zeros((0, 4), np.uint8))
        return MeshData(
            np.asarray(self._verts, dtype=np.float32),
            np.asarray(self._normals, dtype=np.float32),
            np.asarray(self._colors, dtype=np.uint8),
        )


def _icosahedron() -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array([
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    return verts, faces


def _icosphere(detail: int) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    verts, faces = _icosahedron()
    vert_list = [v for v in verts]
    cache: dict[tuple[int, int], int] = {}

    def midpoint(i: int, j: int) -> int:
        key = (min(i, j), max(i, j))
        if key in cache:
            return cache[key]
        p = (vert_list[i] + vert_list[j]) * 0.5
        p /= np.linalg.norm(p)
        vert_list.append(p)
        idx = len(vert_list) - 1
        cache[key] = idx
        return idx

    for _ in range(max(0, detail)):
        new_faces = []
        for (a, b, c) in faces:
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces.extend(((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)))
        faces = new_faces
    return np.asarray(vert_list), faces
