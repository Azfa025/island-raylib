"""Grass tufts that bend with the simulated wind."""
from __future__ import annotations

import math

import numpy as np

from config import Palette, WorldConfig
from core.geometry import MeshBuilder, MeshData, displaced, jitter
from core.terrain import island_height


class Grass:
    def __init__(self, world: WorldConfig, seed: int = 37) -> None:
        self.rest = _build_tufts(world, np.random.default_rng(seed))
        x, y, z = self.rest.vertices.T
        self.height = np.maximum(y - island_height(x, z), 0.0)   # roots stay put
        self.phase = 0.9 * x + 0.7 * z

    def mesh_at(self, time: float, wind: np.ndarray) -> MeshData:
        """A gust wave travels over the island; taller vertices move more."""
        gust = 0.45 + 0.35 * np.sin(self.phase - 2.4 * time) + 0.12 * np.sin(6.0 * time + 5.0 * self.phase)
        direction = np.array([wind[0], 0.0, wind[2]])
        return displaced(self.rest, (self.height * gust)[:, None] * direction)


def _build_tufts(world: WorldConfig, rng: np.random.Generator) -> MeshData:
    builder = MeshBuilder()
    tufts = 0
    while tufts < 85:
        angle, r = rng.uniform(0.0, math.tau), rng.uniform(1.2, 4.35)
        x, z = r * math.cos(angle), r * math.sin(angle)
        y = island_height(x, z)
        near_palm = math.dist((x, z), world.palm_position) < 0.85
        near_fire = math.dist((x, z), world.campfire_position) < 1.0
        if y < 0.25 or near_palm or near_fire:
            continue
        tufts += 1
        size = rng.uniform(0.75, 1.35)
        for _ in range(int(rng.integers(7, 12))):
            heading = rng.uniform(0.0, math.tau)
            out = np.array([math.cos(heading), 0.0, math.sin(heading)])
            side = np.array([-out[2], 0.0, out[0]]) * 0.020
            height = rng.uniform(0.18, 0.40) * size
            root = np.array([x, y, z]) + out * 0.04
            knee = root + out * 0.06 * size + (0.0, height * 0.65, 0.0)
            tip = root + out * rng.uniform(0.14, 0.30) * size + (0.0, height, 0.0)
            color = jitter(Palette.GRASS_LIGHT if rng.random() < 0.55 else Palette.GRASS, 0.12, rng)
            builder.add_quad(root - side, root + side, knee + side * 0.8, knee - side * 0.8,
                             np.array(color) * 0.82, normal=(0.0, 1.0, 0.0))
            builder.add_triangle(knee - side * 0.8, knee + side * 0.8, tip, color,
                                 normal=(0.0, 1.0, 0.0))
    return builder.build()
