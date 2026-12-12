"""Analytic world shape: island profile and ocean wave height.

Both are pure functions of position, which means the terrain mesh, the ocean
mesh, ship bobbing and obstacle placement all agree on the same world.
"""
from __future__ import annotations

import math

import numpy as np

from config import WORLD
from core.mathx import smoothstep, smoothstep_array


def shore_radius(theta):
    """Radius of the coastline for a given angle (stylised, low-frequency)."""
    base = WORLD.island_radius
    return (
        base
        + 0.40 * np.sin(3.0 * theta + 0.45)
        + 0.25 * np.sin(5.0 * theta + 1.75)
        + 0.13 * np.cos(7.0 * theta - 0.30)
    )


def island_height(x, z):
    """Sand height for scalars or arrays.  Negative values are under water."""
    r = np.hypot(x, z)
    s = 1.0 - np.clip(r / shore_radius(np.arctan2(z, x)), 0.0, 1.0)

    height = -0.95 + 1.95 * smoothstep_array(0.0, 0.55, s)

    # Gentle dunes and a soft central mound; faded out below the waterline.
    above = smoothstep_array(0.18, 0.55, s)
    height = height + 0.085 * np.sin(1.30 * x + 0.70) * np.sin(1.05 * z - 0.40) * above
    height = height + 0.10 * np.sin(0.55 * x - 1.15 * z + 2.10) * above
    height = height + 0.16 * np.exp(-(r * r) / 9.0)
    return height


def island_gradient(x: float, z: float, eps: float = 0.06) -> tuple[float, float]:
    hx = (island_height(x + eps, z) - island_height(x - eps, z)) / (2.0 * eps)
    hz = (island_height(x, z + eps) - island_height(x, z - eps)) / (2.0 * eps)
    return hx, hz


def water_depth(x: float, z: float) -> float:
    """Positive depth below the mean sea level."""
    return -island_height(x, z)


def wave_height(x: float, z: float, time: float) -> float:
    """Sum of three directional sine waves, damped near shore and at the rim."""
    r = math.hypot(x, z)
    shore_atten = 0.38 + 0.62 * smoothstep(4.9, 9.2, r)
    rim_atten = 1.0 - smoothstep(14.4, WORLD.ocean_radius, r)
    h = (
        0.055 * math.sin(0.82 * x + 0.54 * z - 1.55 * time)
        + 0.036 * math.sin(-1.08 * x + 0.91 * z - 2.15 * time + 1.7)
        + 0.022 * math.sin(0.38 * x - 1.42 * z - 2.85 * time + 3.1)
    )
    return h * shore_atten * rim_atten


def wave_normal(x: float, z: float, time: float, eps: float = 0.10) -> np.ndarray:
    """Approximate upward normal for a water point (used for colour only)."""
    hx = (wave_height(x + eps, z, time) - wave_height(x - eps, z, time)) / (2.0 * eps)
    hz = (wave_height(x, z + eps, time) - wave_height(x, z - eps, time)) / (2.0 * eps)
    n = np.array([-hx, 1.0, -hz], dtype=np.float64)
    return n / np.linalg.norm(n)


def campfire_surface() -> tuple[float, float, float]:
    x, z = WORLD.campfire_position
    return x, island_height(x, z), z


def palm_surface() -> tuple[float, float, float]:
    x, z = WORLD.palm_position
    return x, island_height(x, z), z
