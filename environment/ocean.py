"""Turquoise ocean: an animated non-indexed triangle mesh.

The mesh is deliberately a triangle soup (not indexed) so that every corner is
independent and dynamic vertex positions/colours can be updated in place.  It
uses exactly the same analytic wave function as the ship's buoyancy, so the
water the ship rides is the water the player sees.

Colours are per vertex: shallow turquoise near the island, deep blue offshore,
animated foam in the surf and a bright rim where the miniature sea meets the
diorama edge.
"""
from __future__ import annotations

import math

import numpy as np

from config import OceanConfig, Palette, WORLD
from core.geometry import MeshData
from core.mathx import smoothstep_array


def _shore_radius_arr(theta: np.ndarray) -> np.ndarray:
    return (WORLD.island_radius
            + 0.40 * np.sin(3.0 * theta + 0.45)
            + 0.25 * np.sin(5.0 * theta + 1.75)
            + 0.13 * np.cos(7.0 * theta - 0.30))


def wave_heights(x: np.ndarray, z: np.ndarray, time: float) -> np.ndarray:
    """Vectorised twin of core.terrain.wave_height (same coefficients)."""
    r = np.hypot(x, z)
    shore_atten = 0.38 + 0.62 * smoothstep_array(4.9, 9.2, r)
    rim_atten = 1.0 - smoothstep_array(14.4, WORLD.ocean_radius, r)
    h = (0.055 * np.sin(0.82 * x + 0.54 * z - 1.55 * time)
         + 0.036 * np.sin(-1.08 * x + 0.91 * z - 2.15 * time + 1.7)
         + 0.022 * np.sin(0.38 * x - 1.42 * z - 2.85 * time + 3.1))
    return h * shore_atten * rim_atten


class Ocean:
    def __init__(self, config: OceanConfig) -> None:
        self.config = config
        self.angular = config.angular_segments
        self.radial = config.radial_segments
        theta = np.linspace(0.0, math.tau, self.angular + 1)
        radial_t = np.linspace(0.0, 1.0, self.radial + 1)
        radii = WORLD.ocean_radius * radial_t ** 1.08
        rr, tt = np.meshgrid(radii, theta, indexing="ij")
        grid_x = rr * np.cos(tt)
        grid_z = rr * np.sin(tt)

        ax = grid_x[:-1, :-1].ravel()
        bx = grid_x[1:, :-1].ravel()
        cx = grid_x[1:, 1:].ravel()
        dx = grid_x[:-1, 1:].ravel()
        az = grid_z[:-1, :-1].ravel()
        bz = grid_z[1:, :-1].ravel()
        cz = grid_z[1:, 1:].ravel()
        dz = grid_z[:-1, 1:].ravel()
        # two triangles per quad, stored as a non-indexed soup: (a,b,c) and (a,c,d)
        tri_x = np.stack((ax, bx, cx, ax, cx, dx), axis=1)
        tri_z = np.stack((az, bz, cz, az, cz, dz), axis=1)
        self.x = tri_x.ravel()
        self.z = tri_z.ravel()
        self.r = np.hypot(self.x, self.z)
        self.theta = np.arctan2(self.z, self.x)

        vertex_count = self.x.size
        self.vertices = np.zeros((vertex_count, 3), dtype=np.float32)
        self.vertices[:, 0] = self.x
        self.vertices[:, 2] = self.z
        self.normals = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32),
                               (vertex_count, 1))
        self.colors = np.zeros((vertex_count, 4), dtype=np.uint8)
        self.mesh = MeshData(self.vertices, self.normals, self.colors)
        self.time = 0.0
        self.update(0.0)

    def update(self, time: float) -> MeshData:
        self.time = time
        h = wave_heights(self.x, self.z, time)
        self.vertices[:, 1] = (h - 0.055).astype(np.float32)
        self.mesh.vertices = self.vertices
        self.mesh.colors = self.colors
        self._colour(h)
        return self.mesh

    def _colour(self, h: np.ndarray) -> None:
        r = self.r
        theta = self.theta
        shallow = np.array(Palette.SHALLOW_WATER, dtype=np.float64)
        mid = np.array(Palette.MID_WATER, dtype=np.float64)
        deep = np.array(Palette.DEEP_WATER, dtype=np.float64)
        foam = np.array(Palette.FOAM, dtype=np.float64)

        depth_t = smoothstep_array(6.4, 15.7, r)
        base = shallow[None, :] * (1.0 - depth_t[:, None]) + deep[None, :] * depth_t[:, None]
        mid_t = np.exp(-((r - 9.2) / 2.4) ** 2) * 0.35
        base = base * (1.0 - mid_t[:, None]) + mid[None, :] * mid_t[:, None]

        crest = np.clip((h - 0.025) / 0.09, 0.0, 1.0)[:, None]
        base = base * (1.0 - 0.18 * crest) + foam[None, :] * 0.18 * crest

        shore = _shore_radius_arr(theta) * 0.715
        band = np.exp(-((r - shore - 0.22) / 0.34) ** 2)
        ripple = 0.5 + 0.5 * np.sin(5.2 * r - 2.2 * self.time + 1.25 * theta)
        surf = band * (0.18 + 0.82 * ripple) * 0.52
        base = base * (1.0 - surf[:, None]) + foam[None, :] * surf[:, None]

        rim = smoothstep_array(14.9, 15.75, r)
        base = base * (1.0 - 0.22 * rim[:, None]) + foam[None, :] * 0.22 * rim[:, None]

        sparkle = np.clip(np.sin(2.9 * self.x + 2.1 * self.z - 2.4 * self.time) - 0.72,
                          0.0, 1.0)
        base += sparkle[:, None] * np.array([30.0, 36.0, 34.0])

        rgb = np.clip(base, 0.0, 255.0).astype(np.uint8)
        self.colors[:, :3] = rgb
        self.colors[:, 3] = 255
