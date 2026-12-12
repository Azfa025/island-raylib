"""The single coconut palm: swaying trunk, coconuts and spring-mass fronds.

Three layers of motion are stacked, from slow to fast:

1. the trunk sways as one damped spring driven by the wind (`Palm.update`),
2. the fronds bend as spring-mass chains carried by the trunk
   (`modules/spring_mass.py`),
3. the leaflets flutter with a small travelling sine (`build_leaf_mesh`).
"""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np

from config import Palette, SpringConfig
from core.geometry import (SUN_DIR, MeshBuilder, MeshData, concat_meshes, displaced,
                           jitter, shade_colors)
from core.mathx import catmull_rom_point
from core.terrain import island_height, palm_surface
from modules.spring_mass import PalmLeafSystem

RIB_SAMPLES = 26        # points along each smooth frond rib
DRY_FRONDS = 2          # the oldest fronds are brown and hang down
SHADOW_COLOR = (58, 44, 62, 46)


class Palm:
    def __init__(self, spring_config: SpringConfig, seed: int = 61,
                 leaves: int = 19) -> None:
        self.config = spring_config
        self.base = np.array(palm_surface(), dtype=np.float64)
        self.height = 6.55
        self.lean = np.array([-1.05, 0.0, 0.28])
        self.crown = self._curve(1.0)
        self.leaf_system = PalmLeafSystem(self.crown, spring_config, count=leaves, seed=seed)
        self.leaf_phase = 0.0

        self._trunk_rest = self._build_trunk()
        # like a clamped beam: the base is fixed and the top moves the most
        level = (self._trunk_rest.vertices[:, 1:2] - self.base[1]) / self.height
        self._trunk_bend = np.clip(level, 0.0, 1.0) ** 2
        self.sway = np.zeros(3)             # horizontal offset of the crown (m)
        self.sway_velocity = np.zeros(3)

    # ------------------------------------------------------------------ motion
    def update(self, dt: float, wind_fn, time: float) -> None:
        self.leaf_phase = time
        p = self.config
        gust = 1.0 + 0.6 * math.sin(0.9 * time) + 0.4 * math.sin(2.1 * time + 1.0)
        wind = wind_fn(self.crown) * gust
        wind[1] = 0.0
        force = (p.trunk_wind_gain * wind - p.trunk_stiffness * self.sway
                 - p.trunk_damping * self.sway_velocity)
        self.sway_velocity += force * dt    # semi-implicit Euler, like the fronds
        self.sway += self.sway_velocity * dt
        self.leaf_system.update(dt, wind_fn, time, offset=self.sway)

    @property
    def trunk_mesh(self) -> MeshData:
        """Trunk, crown and coconuts bent by the current sway."""
        return displaced(self._trunk_rest, self._trunk_bend * self.sway)

    # ------------------------------------------------------------------- trunk
    def _curve(self, t: float) -> np.ndarray:
        t = float(np.clip(t, 0.0, 1.0))
        x = self.base[0] + self.lean[0] * (t ** 1.7) + 0.10 * math.sin(math.pi * t)
        z = self.base[2] + self.lean[2] * (t ** 1.6) - 0.08 * math.sin(math.pi * t)
        y = self.base[1] + self.height * t
        return np.array([x, y, z])

    def _trunk_radius(self, t: float) -> float:
        return 0.145 + 0.10 * (1.0 - t) ** 1.4 + 0.20 * math.exp(-t * 11.0)

    def _build_trunk(self) -> MeshData:
        builder = MeshBuilder()
        rng = np.random.default_rng(44)

        # ringed bark: every ring widens upwards and overlaps the next one
        rings = 30
        for i in range(rings):
            t0, t1 = i / rings, (i + 1) / rings
            blend = 0.45 + 0.55 * t0
            color = (np.array(Palette.TRUNK_DARK) * (1.0 - blend)
                     + np.array(Palette.TRUNK_RING) * blend)
            builder.add_cylinder(self._curve(t0), self._curve(t1),
                                 self._trunk_radius(t0) * 0.93, self._trunk_radius(t1) * 1.08,
                                 10, jitter(color, 0.07, rng), caps=False)
            lip = self._curve(t1)
            builder.add_cylinder(lip - (0.0, 0.025, 0.0), lip, self._trunk_radius(t1) * 1.09,
                                 self._trunk_radius(t1) * 0.92, 10, Palette.TRUNK_DARK,
                                 caps=False)

        # roots gripping the sand
        for k in range(11):
            ang = math.tau * k / 11 + rng.uniform(-0.2, 0.2)
            outward = np.array([math.cos(ang), 0.0, math.sin(ang)])
            start = self.base + outward * 0.22 + (0.0, 0.24, 0.0)
            end = self.base + outward * rng.uniform(0.50, 0.78)
            end[1] = island_height(end[0], end[2]) - 0.03
            builder.add_cylinder(start, end, 0.085, 0.03, 5,
                                 jitter(Palette.TRUNK_DARK, 0.12, rng), caps=False)

        # fibrous crown with the stubs of old frond stems
        builder.add_ellipsoid(self.crown, (0.24, 0.34, 0.24), Palette.TRUNK,
                              segments=9, rings=6, color_jitter=0.12, rng=rng)
        for k in range(12):
            ang = k * PalmLeafSystem.GOLDEN_ANGLE
            outward = np.array([math.cos(ang), 0.0, math.sin(ang)])
            foot = self.crown + outward * 0.13 + (0.0, -0.42 + 0.03 * k, 0.0)
            builder.add_cylinder(foot, foot + outward * 0.20 + (0.0, 0.20, 0.0), 0.06, 0.025,
                                 5, jitter(Palette.WOOD_LIGHT, 0.12, rng), caps=True)

        # two tiers of coconuts on short stalks: ripe brown below, young green above
        for k in range(9):
            ang = math.tau * k / 9 + rng.uniform(-0.12, 0.12)
            ripe = k % 2 == 0
            reach, drop = (0.33, -0.44) if ripe else (0.37, -0.22)
            center = self.crown + np.array([math.cos(ang) * reach, drop, math.sin(ang) * reach])
            size = rng.uniform(0.13, 0.16)
            builder.add_cylinder(self.crown - (0.0, 0.08, 0.0), center, 0.02, 0.02, 4,
                                 Palette.LEAF_RIB, caps=False)
            builder.add_ellipsoid(center, (size, size * 1.18, size),
                                  Palette.COCONUT_LIGHT if ripe else Palette.COCONUT_GREEN,
                                  segments=9, rings=6, color_jitter=0.06, rng=rng)
        return builder.build()


# --------------------------------------------------------------------------
# fronds
# --------------------------------------------------------------------------
@lru_cache
def _rib_weights(nodes: int, samples: int) -> np.ndarray:
    """Matrix W so that ``W @ node_positions`` is a smooth Catmull-Rom curve."""
    basis = np.eye(nodes)
    basis = np.vstack((basis[:1], basis, basis[-1:]))      # repeat the end points
    rows = []
    for s in np.linspace(0.0, nodes - 1.0, samples):
        i = min(int(s), nodes - 2)
        rows.append(catmull_rom_point(*basis[i:i + 4], s - i))
    return np.array(rows, dtype=np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _frond_tints(ages: np.ndarray) -> np.ndarray:
    """Young fronds are light green, mature ones dark, the oldest are dry."""
    age = ages[:, None]
    tint = np.array(Palette.LEAF_LIGHT) * (1.0 - age) + np.array(Palette.LEAF) * age
    tint[-DRY_FRONDS:] = Palette.LEAF_DRY
    return tint


def build_leaf_mesh(palm: Palm, time: float | None = None) -> MeshData:
    """Rebuild the crown from the spring-mass state.

    Arrays have the shape (fronds, samples, 3).  Each sample on a rib carries one
    leaflet per side, made of two triangles folded at the middle:

        root <| middle |> tip
    """
    time = palm.leaf_phase if time is None else time
    system = palm.leaf_system
    nodes = system.positions.astype(np.float32)            # plenty for drawing, and faster
    rib = _rib_weights(nodes.shape[1], RIB_SAMPLES) @ nodes
    t = np.linspace(0.0, 1.0, RIB_SAMPLES, dtype=np.float32)[None, :, None]  # 0 = stem, 1 = tip

    # local frame on every rib sample
    along = _unit(np.gradient(rib, axis=1))
    side = system.sides[:, None, :].astype(np.float32)
    side = _unit(side - np.sum(side * along, axis=2, keepdims=True) * along)
    above = np.cross(side, along)

    tint = np.broadcast_to(_frond_tints(system.ages)[:, None, :], rib.shape)
    triangles, colors = [], []

    def add(a, b, c, color_a, color_b, color_c) -> None:
        triangles.append(np.stack((a, b, c), axis=2))
        colors.append(np.stack((color_a, color_b, color_c), axis=2))

    # the rib: a thin ribbon that tapers towards the tip
    stem = np.broadcast_to(np.array(Palette.LEAF_RIB, float), rib.shape)
    half = side * (0.045 * (1.0 - t) + 0.006)
    left, right = rib - half, rib + half
    add(left[:, :-1], right[:, :-1], right[:, 1:], *[stem[:, 1:]] * 3)
    add(left[:, :-1], right[:, 1:], left[:, 1:], *[stem[:, 1:]] * 3)

    # leaflets: longest around the middle, sweeping forward near the tip
    length = 0.86 * np.sin(math.pi * (0.10 + 0.82 * t)) ** 0.8 * np.clip(t * 9.0 - 0.8, 0.0, 1.0)
    width = along * (0.070 - 0.032 * t)
    phase = system.phase[:, :1, None].astype(np.float32) + 7.0 * t
    for sign in (-1.0, 1.0):
        flutter = 0.07 * np.sin(5.5 * time + phase + sign) + 0.03 * np.sin(11.0 * time + 2.0 * phase)
        reach = _unit(side * sign + along * (0.35 + 0.9 * t) + above * 0.22) * length
        middle = rib + reach * 0.5 + above * flutter * length * 0.5
        tip = rib + reach + above * flutter * length * 2.0
        tip[..., 1] -= 0.34 * length[..., 0]               # leaflets hang at the end
        add(rib, middle - width, middle + width, tint * 0.62, tint, tint)
        add(middle - width, tip, middle + width, tint, tint * 1.22, tint)

    tris = np.concatenate([x.reshape(-1, 3, 3) for x in triangles])
    base = np.concatenate([x.reshape(-1, 3) for x in colors])
    normals = np.repeat(_unit(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])),
                        3, axis=0)
    # foliage lets sunlight through, so it is lit from both sides and lifted a bit
    rgba = shade_colors(np.clip(base * 1.22 + 8.0, 0.0, 255.0), normals, two_sided=True)
    return MeshData(tris.reshape(-1, 3).astype(np.float32), normals.astype(np.float32), rgba)


def build_palm_shadow(palm: Palm, leaves: MeshData) -> MeshData:
    """Project the moving palm onto the sand along the sun direction."""
    mesh = concat_meshes([palm.trunk_mesh, leaves])
    slope = (SUN_DIR / SUN_DIR[1]).astype(np.float32)
    points = mesh.vertices - slope * (mesh.vertices[:, 1:2] - float(palm.base[1]))
    ground = np.maximum(island_height(points[:, 0], points[:, 2]), 0.0)
    points[:, 1] = ground + 0.035
    colors = np.tile(np.array(SHADOW_COLOR, dtype=np.uint8), (len(points), 1))
    return MeshData(points, mesh.normals, colors)
