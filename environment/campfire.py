"""Purple campfire: stone ring, charred logs, flame core and smoke billboards.

The fire itself is a particle system (`modules/particles.py`).  This module owns
the static fire pit, the emissive low-poly flame core, and the conversion of the
2-D Eulerian density grid into soft volumetric puffs.  The puffs make the fluid
simulation visible without giving the smoke a rectangular quad silhouette.
"""
from __future__ import annotations

import math

import numpy as np

from config import Palette
from core.geometry import MeshBuilder, MeshData, displaced
from core.terrain import campfire_surface


class Campfire:
    def __init__(self, seed: int = 55) -> None:
        x, y, z = campfire_surface()
        self.position = np.array([x, y, z])
        self.emit_origin = self.position + np.array([0.0, 0.24, 0.0])
        self.glow_position = self.position + np.array([0.0, 0.42, 0.0])
        self.mesh = build_campfire_mesh(self.position, seed)
        self._flame_rest = build_flame_mesh()

    def flame_mesh_at(self, time: float, wind: np.ndarray) -> MeshData:
        """Flames lick upwards: a travelling wave that grows with height."""
        x, y, z = self._flame_rest.vertices.T
        bend = y ** 1.5
        offsets = np.zeros_like(self._flame_rest.vertices)
        offsets[:, 0] = bend * (0.10 * np.sin(5.0 * y - 9.0 * time + 4.0 * x) + 0.16 * wind[0])
        offsets[:, 1] = y * (0.12 * np.sin(8.0 * time + 9.0 * x) + 0.06 * np.sin(17.0 * time))
        offsets[:, 2] = bend * 0.10 * np.sin(4.0 * y - 7.5 * time + 5.0 * z + 1.0)
        return displaced(self._flame_rest, offsets)


def build_campfire_mesh(position: np.ndarray, seed: int = 55) -> MeshData:
    rng = np.random.default_rng(seed)
    builder = MeshBuilder()
    cx, cy, cz = (float(v) for v in position)

    # stone ring
    stones = 13
    for i in range(stones):
        ang = math.tau * i / stones + rng.uniform(-0.08, 0.08)
        radius = rng.uniform(0.46, 0.56)
        sx = cx + radius * math.cos(ang)
        sz = cz + radius * math.sin(ang)
        sy = cy + 0.055
        color = Palette.ROCK if i % 2 else Palette.ROCK_DARK
        if i % 3 == 0:
            color = (142, 122, 156)
        builder.add_rock((sx, sy, sz), rng.uniform(0.10, 0.16), seed + i * 7,
                         color, detail=0, scale=(1.25, 0.75, 1.0),
                         color_variation=0.10)

    # charred logs
    log_angles = (0.25, 1.45, 2.7, 4.0)
    for i, ang in enumerate(log_angles):
        direction = np.array([math.cos(ang), 0.0, math.sin(ang)])
        perpendicular = np.array([-direction[2], 0.0, direction[0]])
        start = np.array([cx, cy + 0.10 + 0.018 * i, cz]) - direction * 0.56
        end = np.array([cx, cy + 0.10 + 0.018 * i, cz]) + direction * 0.56
        end += perpendicular * 0.05
        builder.add_cylinder(start, end, 0.065, 0.050, 6, Palette.WOOD_DARK, caps=True)
        # glowing embers along the upper side of each log
        for t in (0.25, 0.55, 0.8):
            p = start * (1.0 - t) + end * t + np.array([0.0, 0.045, 0.0])
            builder.add_ellipsoid(p, (0.045, 0.020, 0.045),
                                  Palette.FIRE_MID if i % 2 else Palette.EMBER,
                                  segments=5, rings=3, shade=False)

    # coal bed
    for i in range(9):
        ang = rng.uniform(0, math.tau)
        radius = rng.uniform(0.0, 0.32)
        p = (cx + radius * math.cos(ang), cy + rng.uniform(0.05, 0.10),
             cz + radius * math.sin(ang))
        builder.add_ellipsoid(p, (rng.uniform(0.05, 0.10), 0.032,
                                  rng.uniform(0.05, 0.10)),
                              Palette.FIRE_OUTER if i % 2 else Palette.FIRE_DEEP,
                              segments=5, rings=3, shade=False)

    # a flat stone seat and a small wood stack nearby
    builder.add_rock((cx - 0.95, cy + 0.10, cz + 0.30), 0.30, 901,
                     Palette.ROCK_LIGHT, detail=1, scale=(1.5, 0.45, 0.9))
    for k in range(3):
        builder.add_cylinder(
            (cx + 0.85, cy + 0.06 + k * 0.075, cz - 0.65),
            (cx + 1.32, cy + 0.06 + k * 0.075, cz - 0.45),
            0.055, 0.045, 5, Palette.WOOD if k % 2 else Palette.WOOD_LIGHT, caps=True)
    return builder.build()


def build_flame_mesh() -> MeshData:
    """Emissive flame tongues in local space (base at y=0), alpha blended.

    The particle system supplies the licks, sparks and embers; this compact mesh
    guarantees a readable purple silhouette even at a distance.  Each tongue is
    a teardrop: a stack of cylinders whose radius follows `profile`.
    """
    builder = MeshBuilder()
    profile = (0.55, 0.95, 1.00, 0.84, 0.60, 0.36, 0.15, 0.0)
    # x, z, height, radius, colour at the bottom, colour at the top, alpha
    tongues = [
        (0.00, 0.00, 1.75, 0.36, Palette.FIRE_MID, Palette.FIRE_OUTER, 120),
        (0.22, 0.10, 1.20, 0.22, Palette.FIRE_MID, Palette.FIRE_OUTER, 130),
        (-0.22, 0.06, 1.30, 0.23, Palette.FIRE_MID, Palette.FIRE_OUTER, 130),
        (0.04, -0.22, 1.05, 0.20, Palette.FIRE_MID, Palette.FIRE_OUTER, 130),
        (0.00, 0.02, 1.15, 0.22, Palette.FIRE_CORE, Palette.FIRE_MID, 170),
        (0.00, 0.02, 0.70, 0.14, (255, 244, 255), Palette.FIRE_CORE, 220),
    ]
    steps = len(profile) - 1
    for x, z, height, radius, low, high, alpha in tongues:
        for i in range(steps):
            blend = i / steps
            rgb = np.array(low) * (1.0 - blend) + np.array(high) * blend
            builder.add_cylinder((x, height * i / steps, z), (x, height * (i + 1) / steps, z),
                                 radius * profile[i], radius * profile[i + 1], 9,
                                 (*rgb, alpha), caps=False, shade=False)
    return builder.build()


def build_smoke_puffs(fluid, fire_position, camera_position, time: float,
                      max_puffs: int = 140, threshold: float = 0.38):
    """Turn the fluid density grid into volumetric soft billboards.

    Every grid cell above the density threshold contributes one puff.  Using
    the actual Eulerian density (rather than a pre-authored sprite) means the
    plume rises, bends and disperses exactly as the simulation dictates, while
    the soft billboards avoid the rectangular silhouette of a single quad.
    """
    density = fluid.density
    ys, xs = np.nonzero(density > threshold)
    if ys.size == 0:
        empty = np.zeros((0, 3), np.float32)
        return empty, np.zeros(0, np.float32), np.zeros((0, 4), np.uint8)
    values = density[ys, xs]
    if values.size > max_puffs:
        keep = np.argpartition(values, -max_puffs)[-max_puffs:]
        ys, xs, values = ys[keep], xs[keep], values[keep]

    fire = np.asarray(fire_position, dtype=np.float64)
    wx = fluid.origin_x + xs * fluid.dx
    wy = fluid.origin_y + ys * fluid.dy
    # leave the flame zone clear so the purple fire remains the focal point
    high = wy > fire[1] + 0.90
    wx, wy, values = wx[high], wy[high], values[high]
    if wx.size == 0:
        empty = np.zeros((0, 3), np.float32)
        return empty, np.zeros(0, np.float32), np.zeros((0, 4), np.uint8)
    # two interleaved depth layers give the flat field a little volume
    layer = ((xs[high] * 7 + ys[high] * 3) % 5) / 4.0 - 0.5
    wz = fire[2] + 0.55 * np.sin(1.4 * wx + 1.1 * wy + time * 0.6) + layer * 0.85

    positions = np.column_stack((wx, wy, wz))
    d_norm = np.clip(values / 1.9, 0.0, 1.0)
    sizes = 0.40 + 0.50 * d_norm + 0.07 * ((xs[high] + ys[high]) % 3)
    alpha = np.clip(0.08 + 0.22 * d_norm, 0.0, 0.30)
    deep = np.array([100.0, 78.0, 120.0], dtype=np.float64)
    light = np.array([164, 138, 174], dtype=np.float64)
    rgb = deep[None, :] * (1.0 - 0.6 * d_norm[:, None]) + light[None, :] * (0.6 * d_norm[:, None])
    height = np.clip((wy - fire[1]) / 2.2, 0.0, 1.0)
    purple = np.array([62.0, 26.0, 86.0]) * (1.0 - height)[:, None] * 0.8
    rgb = np.clip(rgb + purple, 0.0, 255.0)
    rgba = np.column_stack((rgb, alpha * 255.0)).astype(np.uint8)

    # back-to-front for correct alpha compositing
    cam = np.asarray(camera_position, dtype=np.float64)
    order = np.argsort(-np.linalg.norm(positions - cam[None, :], axis=1))
    return positions[order].astype(np.float32), sizes[order].astype(np.float32), rgba[order]
