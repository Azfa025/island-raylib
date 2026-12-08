"""Low-poly bird rendering for the Reynolds flock.

All 26 birds are built as one batched triangle soup: forward/right/up bases,
wing planes and flap phases are evaluated with NumPy broadcasting.  The result
is shaded in a single lambert pass, so the whole flock costs well under a
millisecond to submit.
"""
from __future__ import annotations

import numpy as np

from config import Palette
from core.geometry import MeshData, shade_colors


def build_bird_mesh(flock, time: float) -> MeshData:
    n = flock.count
    pos = np.asarray(flock.positions, dtype=np.float64)
    vel = np.asarray(flock.velocities, dtype=np.float64)
    speed = np.linalg.norm(vel, axis=1)
    forward = vel / np.maximum(speed[:, None], 1e-9)
    up_world = np.array([0.0, 1.0, 0.0])

    right = np.cross(up_world, forward)
    right_len = np.linalg.norm(right, axis=1)
    weak = right_len < 0.15
    if np.any(weak):
        right[weak] = np.cross(np.array([1.0, 0.0, 0.0]), forward[weak])
        right_len = np.linalg.norm(right, axis=1)
    right = right / np.maximum(right_len[:, None], 1e-9)
    up = np.cross(forward, right)
    up = up / np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)

    flap = np.sin(time * 8.5 + np.asarray(flock.phases) + speed * 0.4)
    s = 0.46

    nose = pos + forward * (0.30 * s) + up * (0.01 * s)
    tail = pos - forward * (0.46 * s)
    top = pos + up * (0.075 * s)
    bottom = pos - up * (0.065 * s)
    left = pos - right * (0.105 * s)
    right_p = pos + right * (0.105 * s)
    head = pos + forward * (0.30 * s) + up * (0.085 * s)

    body = np.array(Palette.BIRD_BODY, dtype=np.float64)
    wing = np.array(Palette.BIRD_WING, dtype=np.float64)
    wing_tip = np.array(Palette.BIRD_TIP, dtype=np.float64)
    beak = np.array(Palette.BIRD_BEAK, dtype=np.float64)

    triangles: list[np.ndarray] = []
    colors: list[np.ndarray] = []

    def add(tri, color):
        triangles.append(np.stack(tri, axis=1))          # (n, 3, 3)
        colors.append(np.broadcast_to(np.asarray(color, dtype=np.float64), (n, 3)).copy())

    add((nose, left, top), body)
    add((nose, top, right_p), body)
    add((nose, right_p, bottom), body * 0.88)
    add((nose, bottom, left), body * 0.88)
    add((tail, top, left), body * 0.86)
    add((tail, right_p, top), body * 0.86)
    add((tail, bottom, right_p), body * 0.78)
    add((tail, left, bottom), body * 0.78)

    for sign in (-1.0, 1.0):
        shoulder = pos + right * (0.08 * s * sign) + up * (0.03 * s)
        mid = (pos + right * (0.48 * s * sign)
               + up * ((0.10 + 0.18 * flap) * s)[:, None]
               - forward * (0.06 * s))
        tip = (pos + right * (0.98 * s * sign)
               + up * ((0.04 + 0.48 * flap) * s)[:, None]
               - forward * (0.14 * s))
        add((shoulder, mid, tip), wing)
        add((mid, tip, pos - forward * (0.18 * s)), wing_tip if sign > 0 else wing * 1.08)

    add((nose, head, left), body)
    add((nose, right_p, head), body)
    half = (head + nose) * 0.5
    add((half, head + forward * (0.17 * s), half + up * (0.03 * s)), beak)
    tail_l = tail + right * (0.10 * s) - forward * (0.10 * s)
    tail_r = tail - right * (0.10 * s) - forward * (0.10 * s)
    add((tail, tail_l, top), wing)
    add((tail, top, tail_r), wing)

    tri_array = np.stack(triangles, axis=1)               # (n, T, 3, 3)
    base_colors = np.stack(colors, axis=1)                # (n, T, 3)
    tri_array = tri_array.reshape(-1, 3, 3)
    base_colors = base_colors.reshape(-1, 3)

    normals = np.cross(tri_array[:, 1] - tri_array[:, 0],
                       tri_array[:, 2] - tri_array[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    degenerate = lengths[:, 0] < 1e-10
    normals = normals / np.maximum(lengths, 1e-9)
    if np.any(degenerate):
        normals[degenerate] = up_world
    rgba = shade_colors(base_colors, normals, two_sided=True)
    vertices = tri_array.reshape(-1, 3).astype(np.float32)
    vertex_normals = np.repeat(normals, 3, axis=0).astype(np.float32)
    vertex_colors = np.repeat(rgba, 3, axis=0)
    return MeshData(vertices, vertex_normals, vertex_colors)
