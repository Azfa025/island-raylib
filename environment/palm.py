"""The single coconut palm: curved trunk, coconuts and spring-mass fronds.

The trunk is a procedural tapered tube following a leaning S-curve.  The
crown anchors a `PalmLeafSystem`; its fronds are simulated in
`modules/spring_mass.py` and their feathery ribbon geometry is rebuilt every
frame by `build_leaf_mesh`.
"""
from __future__ import annotations

import math

import numpy as np

from config import Palette, SpringConfig
from core.geometry import MeshBuilder, MeshData, jitter, shade_colors
from core.mathx import normalize
from core.terrain import palm_surface
from modules.spring_mass import PalmLeafSystem


class Palm:
    def __init__(self, spring_config: SpringConfig, seed: int = 61,
                 leaves: int = 13) -> None:
        base_x, base_y, base_z = palm_surface()
        self.base = np.array([base_x, base_y, base_z])
        self.height = 6.55
        self.lean = np.array([-1.05, 0.0, 0.28])
        self.crown = self._curve(1.0)
        self.leaf_system = PalmLeafSystem(self.crown, spring_config, count=leaves, seed=seed)
        self.trunk_mesh = self._build_trunk()
        self.leaf_phase = 0.0

    # ------------------------------------------------------------------ curves
    def _curve(self, t: float) -> np.ndarray:
        t = float(np.clip(t, 0.0, 1.0))
        x = self.base[0] + self.lean[0] * (t ** 1.7) + 0.10 * math.sin(math.pi * t)
        z = self.base[2] + self.lean[2] * (t ** 1.6) - 0.08 * math.sin(math.pi * t)
        y = self.base[1] + self.height * t
        return np.array([x, y, z])

    def _trunk_radius(self, t: float) -> float:
        flare = 0.20 * math.exp(-t * 9.0)
        return 0.155 + 0.115 * (1.0 - t) ** 1.4 + flare + 0.008 * math.sin(t * 25.0)

    # ------------------------------------------------------------------- trunk
    def _build_trunk(self) -> MeshData:
        builder = MeshBuilder()
        levels = 18
        points = np.stack([self._curve(i / levels) for i in range(levels + 1)])
        radii = np.array([self._trunk_radius(i / levels) for i in range(levels + 1)])
        rng = np.random.default_rng(44)
        for i in range(levels):
            c = Palette.TRUNK if (i // 2) % 2 == 0 else Palette.TRUNK_RING
            color = jitter(c, 0.05, rng)
            builder.add_cylinder(points[i], points[i + 1], radii[i], radii[i + 1],
                                 8, color, caps=False)
        # root flare and crown collar
        builder.add_ellipsoid((self.base[0], self.base[1] + 0.04, self.base[2]),
                              (0.46, 0.20, 0.46), Palette.TRUNK_DARK,
                              segments=9, rings=4, color_jitter=0.06, rng=rng)
        builder.add_ellipsoid(self.crown + np.array([0.0, -0.05, 0.0]),
                              (0.27, 0.26, 0.27), Palette.TRUNK_DARK,
                              segments=8, rings=5, color_jitter=0.05, rng=rng)

        # a few dried fronds hanging beneath the crown
        for k in range(2):
            ang = 3.9 + k * 1.3
            outward = np.array([math.cos(ang), 0.0, math.sin(ang)])
            prev = self.crown + outward * 0.18
            for step in range(4):
                t = (step + 1) / 4.0
                nxt = (self.crown + outward * (0.55 + step * 0.35)
                       + np.array([0.0, -0.55 * t - 0.30, 0.0]))
                side = normalize(np.cross(nxt - prev, np.array([0.0, 1.0, 0.0])),
                                 fallback=(1.0, 0.0, 0.0))
                w = 0.11 * (1.0 - 0.65 * t)
                color = Palette.WOOD_LIGHT if step % 2 else Palette.WOOD
                builder.add_quad(prev - side * w, prev + side * w,
                                 nxt + side * w * 0.5, nxt - side * w * 0.5,
                                 color)
                prev = nxt

        # coconuts clustered under the crown
        for k in range(7):
            ang = math.tau * k / 7.0 + 0.35
            radius = 0.22 + 0.04 * (k % 2)
            center = self.crown + np.array([
                math.cos(ang) * 0.24,
                -0.26 - 0.06 * (k % 3),
                math.sin(ang) * 0.24,
            ])
            builder.add_ellipsoid(center, (radius, radius * 0.92, radius),
                                  Palette.COCONUT if k % 2 else Palette.COCONUT_LIGHT,
                                  segments=8, rings=5, color_jitter=0.07, rng=rng,
                                  yaw=ang)
        return builder.build()

    # -------------------------------------------------------------------- draw
    def update(self, dt: float, wind_fn, time: float) -> None:
        self.leaf_phase = time
        self.leaf_system.update(dt, wind_fn, time)


def build_leaf_mesh(palm: Palm, time: float | None = None) -> MeshData:
    """Rebuild the feathery frond ribbon geometry from the spring-mass state.

    The whole crown is generated as batched arrays: six segments times eleven
    fronds become a handful of vectorised operations instead of hundreds of
    Python triangles.  Colours are shaded in one lambert pass.
    """
    if time is None:
        time = palm.leaf_phase
    positions = palm.leaf_system.positions                 # (L, N, 3)
    leaf_count, node_count = positions.shape[0], positions.shape[1]
    segments = node_count - 1
    up = np.array([0.0, 1.0, 0.0])

    p0 = positions[:, :-1, :]                              # (L, S, 3)
    p1 = positions[:, 1:, :]
    delta = p1 - p0
    seg_len = np.sqrt(np.einsum("lij,lij->li", delta, delta))
    direction = delta / np.maximum(seg_len[:, :, None], 1e-9)

    side = np.cross(direction, up)
    side_len = np.sqrt(np.einsum("lij,lij->li", side, side))
    fallback = np.cross(direction, np.array([1.0, 0.0, 0.0]))
    weak = side_len < 0.08
    if np.any(weak):
        side[weak] = fallback[weak]
        side_len = np.sqrt(np.einsum("lij,lij->li", side, side))
    side = side / np.maximum(side_len[:, :, None], 1e-9)

    t0 = np.arange(segments, dtype=np.float64) / segments
    t1 = (np.arange(segments, dtype=np.float64) + 1.0) / segments
    w0 = 0.075 * (1.0 - 0.45 * t0) + 0.010
    w1 = 0.075 * (1.0 - 0.45 * t1) + 0.010

    a = p0 - side * w0[None, :, None]
    b = p0 + side * w0[None, :, None]
    c = p1 + side * w1[None, :, None]
    d = p1 - side * w1[None, :, None]
    spine_a = np.stack((a, b, c), axis=2)                  # (L, S, 3 vertices, 3)
    spine_b = np.stack((a, c, d), axis=2)

    # narrow, numerous leaflets arranged along the rib: a feather, not a plate
    leaflet_tris = []
    leaflet_colors = []
    leaf_tint = [np.array(Palette.LEAF_LIGHT, float),
                 np.array(Palette.LEAF, float),
                 np.array(Palette.LEAF_DARK, float) * 1.08,
                 np.array(Palette.LEAF_LIGHT, float) * 0.92]
    for fi, frac in enumerate((0.18, 0.50, 0.82)):
        base = p0 + delta * frac
        base_w = w0 * (1.0 - frac) + w1 * frac
        length = (0.72 * np.sin(np.pi * np.minimum(1.0, t0 + frac * (1.0 / segments) + 0.06))
                  + 0.10)
        for sign in (-1.0, 1.0):
            inner = base + side * (base_w * sign)[None, :, None]
            outer = (base + direction * 0.075
                     + side * (base_w * sign)[None, :, None])
            tip = (base + side * ((base_w + length) * sign)[None, :, None]
                   - direction * 0.035 + np.array([0.0, -0.025, 0.0]))
            leaflet_tris.append(np.stack((inner, outer, tip), axis=2))
            leaflet_colors.append(np.broadcast_to(
                leaf_tint[(fi + (0 if sign > 0 else 1)) % 4][None, None, :],
                (leaf_count, segments, 3)).copy())
    tris = np.concatenate([spine_a, spine_b] + leaflet_tris, axis=2)
    tris = tris.reshape(-1, 3, 3)

    # pointed tip
    tip_p0 = positions[:, -2, :]
    tip_p1 = positions[:, -1, :]
    tip_dir = tip_p1 - tip_p0
    tip_dir /= np.maximum(np.linalg.norm(tip_dir, axis=1, keepdims=True), 1e-9)
    tip_side = np.cross(tip_dir, up)
    tip_side /= np.maximum(np.linalg.norm(tip_side, axis=1, keepdims=True), 1e-9)
    tip_side *= 0.045
    tip_tri = np.stack((tip_p0 - tip_side, tip_p0 + tip_side, tip_p1 + tip_dir * 0.16),
                       axis=1)
    tris = np.concatenate((tris, tip_tri), axis=0)

    dark = np.array(Palette.LEAF_DARK, dtype=np.float64)
    tip_color = np.array(Palette.LEAF_TIP, dtype=np.float64)

    color_blocks = [
        np.repeat(np.repeat((dark[None, :] * 1.02), segments, axis=0)[None, :, :],
                  leaf_count, axis=0),
        np.repeat(np.repeat((dark[None, :] * 0.90), segments, axis=0)[None, :, :],
                  leaf_count, axis=0),
    ]
    color_blocks.extend(leaflet_colors)
    base_colors = np.concatenate([c.reshape(-1, 3) for c in color_blocks], axis=0)
    base_colors = np.concatenate((base_colors, np.repeat(tip_color[None, :],
                                                         leaf_count, axis=0)), axis=0)
    variation = 0.92 + 0.12 * np.sin(np.arange(len(tris)) * 1.7 + time * 0.6)
    base_colors = np.clip(base_colors * variation[:, None], 0.0, 255.0)

    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(lengths, 1e-9)
    rgba = shade_colors(base_colors, normals, two_sided=True)
    # tropical foliage catches a lot of skylight; lift it slightly so the crown
    # stays vivid against the bright sky.
    rgba[:, :3] = np.clip(rgba[:, :3].astype(np.float32) * 1.35 + 14.0,
                          0.0, 255.0).astype(np.uint8)
    vertices = tris.reshape(-1, 3).astype(np.float32)
    vertex_normals = np.repeat(normals, 3, axis=0).astype(np.float32)
    vertex_colors = np.repeat(rgba, 3, axis=0)
    return MeshData(vertices, vertex_normals, vertex_colors)
