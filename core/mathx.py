"""Small, dependency-free vector / interpolation helpers.

These functions are deliberately pure Python + NumPy: they are used by the
simulation modules and unit tests, never by the renderer directly.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

Vec3 = np.ndarray


def clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    """Classic Hermite smoothstep with a zero derivative at both edges."""
    if edge1 == edge0:
        return 0.0 if x < edge0 else 1.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smoothstep_array(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """Vectorised smoothstep used by per-frame mesh colouring."""
    if edge1 == edge0:
        return (np.asarray(x) >= edge0).astype(np.float64)
    t = np.clip((np.asarray(x, dtype=np.float64) - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def normalize(v: Sequence[float], fallback: Sequence[float] = (0.0, 1.0, 0.0)) -> np.ndarray:
    vec = np.asarray(v, dtype=np.float64)
    length = float(np.linalg.norm(vec))
    if length < 1e-12:
        return np.asarray(fallback, dtype=np.float64).copy()
    return vec / length


def rotation_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def forward_from_angles(yaw: float, pitch: float) -> np.ndarray:
    """Unit forward vector for a yaw-around-Y / pitch-around-X camera.

    yaw = 0 looks toward +Z.  Positive pitch looks up.  The vertical component
    is *not* discarded -- this is the vector used by the free-fly camera.
    """
    cp = math.cos(pitch)
    return np.array([
        math.sin(yaw) * cp,
        math.sin(pitch),
        math.cos(yaw) * cp,
    ])


def right_from_angles(yaw: float, pitch: float) -> np.ndarray:
    """Screen-right unit vector; horizontal by construction (pitch cancels).

    With forward = (sin(yaw)cp, sin(pitch), cos(yaw)cp) and world up +Y,
    cross(forward, up) = (-cos(yaw), 0, sin(yaw)).  At yaw=0 the camera looks
    toward +Z, so screen-right is -X (right-handed convention).
    """
    return np.array([-math.cos(yaw), 0.0, math.sin(yaw)])


def catmull_rom_point(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray,
                      p3: np.ndarray, t: float) -> np.ndarray:
    """Centripetal-uniform Catmull-Rom basis (uniform parameterisation).

    P(t) = 0.5 * ((2P1) + (-P0 + P2)t
                  + (2P0 - 5P1 + 4P2 - P3)t^2
                  + (-P0 + 3P1 - 3P2 + P3)t^3)
    """
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def catmull_rom_tangent(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray,
                        p3: np.ndarray, t: float) -> np.ndarray:
    """Analytic first derivative of the Catmull-Rom segment above."""
    t2 = t * t
    return 0.5 * (
        (-p0 + p2)
        + 2.0 * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t
        + 3.0 * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t2
    )


def bilinear_sample(field: np.ndarray, x: np.ndarray | float,
                    y: np.ndarray | float) -> np.ndarray:
    """Bilinear sample of a 2-D array with clamped edge coordinates.

    ``x`` indexes the last axis (columns), ``y`` the first axis (rows).
    """
    height, width = field.shape
    x_arr = np.clip(np.asarray(x, dtype=np.float64), 0.0, width - 1.0)
    y_arr = np.clip(np.asarray(y, dtype=np.float64), 0.0, height - 1.0)
    x0 = np.floor(x_arr).astype(np.int32)
    y0 = np.floor(y_arr).astype(np.int32)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = x_arr - x0
    fy = y_arr - y0
    c00 = field[y0, x0]
    c10 = field[y0, x1]
    c01 = field[y1, x0]
    c11 = field[y1, x1]
    top = c00 * (1.0 - fx) + c10 * fx
    bottom = c01 * (1.0 - fx) + c11 * fx
    return top * (1.0 - fy) + bottom * fy


def exponential_smooth(current: np.ndarray, target: np.ndarray, rate: float,
                       dt: float) -> np.ndarray:
    """Frame-rate independent exponential approach."""
    blend = 1.0 - math.exp(-max(rate, 0.0) * max(dt, 0.0))
    return current + (target - current) * blend
