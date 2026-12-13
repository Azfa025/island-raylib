"""The sailing ship: procedural wooden hull, rigging, sails, spline motion.

The ship follows a closed Catmull-Rom loop using an arc-length lookup table
(constant speed), orients itself along the curve tangent and samples the ocean
wave function at bow/stern/port/starboard to derive pitch and roll.
"""
from __future__ import annotations

import math

import numpy as np

from config import Palette, SplineConfig
from core.geometry import SUN_DIR, MeshBuilder, MeshData, concat_meshes, jitter
from core.terrain import wave_height
from modules.spline import CatmullRomPath

TRIM = (205, 166, 92)
SAIL_Z = 0.30     # plane of the mainsail
FLAG_Z = 0.24     # the mast, where the flag is attached


def _ship_route() -> np.ndarray:
    points = []
    count = 14
    for i in range(count):
        theta = math.tau * i / count + 0.18
        radius = 9.65 + 0.36 * math.sin(2.0 * theta + 0.65) + 0.18 * math.cos(3.0 * theta + 1.2)
        points.append([radius * math.cos(theta), 0.0, radius * math.sin(theta)])
    return np.asarray(points, dtype=np.float64)


class Ship:
    def __init__(self, config: SplineConfig, seed: int = 71) -> None:
        self.config = config
        self.path = CatmullRomPath(_ship_route(), closed=True, samples_per_segment=56)
        self.distance = self.path.length * 0.78
        self.progress = 0.0
        self.speed = config.speed
        self.position = np.zeros(3)
        self.velocity = np.zeros(3)
        self.yaw = 0.0
        self.pitch = 0.0
        self.roll = 0.0
        self.wake: list[np.ndarray] = []
        self.time = 0.0
        self.mesh = build_ship_mesh(seed=seed)
        self._sail, self._jib, self._flag = _build_cloth()
        self._last_wake = None
        self._last_progress = 0.0
        self.update(0.0)

    def update(self, dt: float) -> None:
        self.time += max(dt, 0.0)
        self.distance = (self.distance + self.speed * dt) % self.path.length
        position, tangent, progress = self.path.evaluate_distance(self.distance)
        if progress < self._last_progress - 0.5:
            self.wake.clear()
            self._last_wake = None
        self._last_progress = progress
        self.progress = progress
        self.yaw = math.atan2(float(tangent[0]), float(tangent[2]))
        forward = np.array([math.sin(self.yaw), 0.0, math.cos(self.yaw)])
        right = np.array([math.cos(self.yaw), 0.0, -math.sin(self.yaw)])

        wave = wave_height(float(position[0]), float(position[2]), self.time)
        bow = wave_height(float(position[0] + forward[0] * 1.2),
                          float(position[2] + forward[2] * 1.2), self.time)
        stern = wave_height(float(position[0] - forward[0] * 1.2),
                            float(position[2] - forward[2] * 1.2), self.time)
        starboard = wave_height(float(position[0] + right[0] * 0.6),
                                float(position[2] + right[2] * 0.6), self.time)
        port = wave_height(float(position[0] - right[0] * 0.6),
                           float(position[2] - right[2] * 0.6), self.time)

        bob = self.config.bob_amplitude * math.sin(self.time * self.config.bob_frequency)
        self.position = np.array([
            position[0],
            wave + 0.075 + bob,
            position[2],
        ])
        self.pitch = float(np.clip(-math.atan2(bow - stern, 2.4) * 0.85
                                   + 0.012 * math.sin(self.time * 1.27), -0.18, 0.18))
        self.roll = float(np.clip(math.atan2(starboard - port, 1.2) * 0.65
                                  + 0.020 * math.sin(self.time * 0.93 + 1.1), -0.20, 0.20))
        self.velocity = forward * self.speed

        wake_point = self.position - forward * 1.55
        wake_point = np.array([wake_point[0], wave + 0.025, wake_point[2]])
        if self._last_wake is None or np.linalg.norm(wake_point - self._last_wake) > 0.28:
            self.wake.append(wake_point)
            self._last_wake = wake_point
            if len(self.wake) > 52:
                self.wake.pop(0)

    @property
    def cloth_mesh(self) -> MeshData:
        """Sails breathe by scaling their billow; the flag carries a travelling wave."""
        t = self.time
        breathe = 1.0 + 0.16 * math.sin(1.6 * t) + 0.06 * math.sin(4.3 * t)
        cloth = concat_meshes([self._sail, self._jib, self._flag])
        x, z = cloth.vertices[:, 0], cloth.vertices[:, 2]
        sail_end = self._sail.vertex_count
        flag_start = sail_end + self._jib.vertex_count
        z[:sail_end] = SAIL_Z + (z[:sail_end] - SAIL_Z) * breathe
        x[sail_end:flag_start] *= breathe
        reach = z[flag_start:] - FLAG_Z
        x[flag_start:] = 0.22 * reach * np.sin(11.0 * reach - 9.0 * t)
        return cloth

    @property
    def speed_value(self) -> float:
        return float(self.speed)


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
_STATIONS = [
    # z, half beam at deck, keel y, deck y
    (-1.62, 0.30, -0.10, 0.30),
    (-1.28, 0.46, -0.26, 0.29),
    (-0.62, 0.57, -0.43, 0.28),
    (0.22, 0.55, -0.43, 0.28),
    (0.92, 0.43, -0.34, 0.30),
    (1.58, 0.24, -0.18, 0.35),
    (2.02, 0.045, 0.06, 0.40),
]


def _build_hull(builder: MeshBuilder, rng: np.random.Generator) -> None:
    for i in range(len(_STATIONS) - 1):
        z0, w0, k0, d0 = _STATIONS[i]
        z1, w1, k1, d1 = _STATIONS[i + 1]
        for sign in (-1.0, 1.0):
            deck0 = np.array([sign * w0, d0, z0])
            deck1 = np.array([sign * w1, d1, z1])
            bilge0 = np.array([sign * w0 * 0.88, -0.06, z0])
            bilge1 = np.array([sign * w1 * 0.88, -0.06, z1])
            keel0 = np.array([sign * 0.055, k0, z0])
            keel1 = np.array([sign * 0.055, k1, z1])
            top_color = jitter(Palette.WOOD, 0.055, rng) if i % 2 else jitter(Palette.WOOD_LIGHT, 0.055, rng)
            builder.add_quad(deck0, bilge0, bilge1, deck1, top_color,
                             normal_hint=(sign, 0.1, 0.0))
            builder.add_quad(bilge0, keel0, keel1, bilge1,
                             jitter(Palette.WOOD_DARK, 0.045, rng),
                             normal_hint=(sign, -0.5, 0.0))
            # gold sheer stripe
            a0 = deck0 + np.array([0.012 * sign, -0.055, 0.0])
            a1 = deck1 + np.array([0.012 * sign, -0.055, 0.0])
            builder.add_quad(a0, deck0, deck1, a1, TRIM, normal_hint=(sign, 0.2, 0.0))

    # transom
    z, w, k, d = _STATIONS[0]
    tl = np.array([-w, d, z])
    tr = np.array([w, d, z])
    bl = np.array([-w * 0.86, -0.06, z])
    br = np.array([w * 0.86, -0.06, z])
    kb = np.array([0.0, k, z])
    builder.add_quad(tl, bl, br, tr, Palette.WOOD_DARK, normal_hint=(0, 0.2, -1))
    builder.add_triangle(bl, kb, br, Palette.WOOD_DARK, normal_hint=(0, -0.4, -1))
    # stern windows
    for wx in (-0.16, 0.16):
        builder.add_box((wx, d - 0.12, z - 0.012), (0.11, 0.10, 0.02),
                        (42, 58, 72), shade=False)

    # deck planks
    for i in range(len(_STATIONS) - 1):
        z0, w0, _, d0 = _STATIONS[i]
        z1, w1, _, d1 = _STATIONS[i + 1]
        cols = 4
        for c in range(cols):
            x0a = (-0.84 + 1.68 * c / cols) * w0
            x0b = (-0.84 + 1.68 * (c + 1) / cols) * w0
            x1a = (-0.84 + 1.68 * c / cols) * w1
            x1b = (-0.84 + 1.68 * (c + 1) / cols) * w1
            color = Palette.DECK if c % 2 == 0 else Palette.WOOD_LIGHT
            builder.add_quad((x0a, d0 - 0.035, z0), (x0b, d0 - 0.035, z0),
                             (x1b, d1 - 0.035, z1), (x1a, d1 - 0.035, z1),
                             color, normal_hint=(0, 1, 0))

    # keel strip
    for i in range(len(_STATIONS) - 1):
        z0, _, k0, _ = _STATIONS[i]
        z1, _, k1, _ = _STATIONS[i + 1]
        builder.add_cylinder((0, k0 - 0.01, z0), (0, k1 - 0.01, z1), 0.055, 0.035,
                             4, Palette.WOOD_DARK, caps=False)

    # railings and posts
    for sign in (-1.0, 1.0):
        prev = None
        for i, (z, w, _, d) in enumerate(_STATIONS):
            top = np.array([sign * w * 0.98, d + 0.19, z])
            if prev is not None:
                builder.add_cylinder(prev, top, 0.016, 0.016, 4, TRIM, caps=False)
            builder.add_cylinder((sign * w * 0.98, d - 0.02, z), top, 0.014, 0.012,
                                 4, Palette.WOOD_LIGHT, caps=False)
            prev = top
        # stanchions midway
        for i in range(len(_STATIONS) - 1):
            z0, w0, _, d0 = _STATIONS[i]
            z1, w1, _, d1 = _STATIONS[i + 1]
            p0 = np.array([sign * w0 * 0.98, d0 + 0.19, z0])
            p1 = np.array([sign * w1 * 0.98, d1 + 0.19, z1])
            builder.add_cylinder(p0, p1, 0.018, 0.018, 4, TRIM, caps=False)


def _build_superstructure(builder: MeshBuilder, rng: np.random.Generator) -> None:
    deck_y = 0.28
    # aft cabin
    builder.add_box((0.0, deck_y + 0.16, -1.03), (0.76, 0.32, 0.58), Palette.WOOD)
    builder.add_box((0.0, deck_y + 0.345, -1.03), (0.86, 0.07, 0.68), Palette.WOOD_DARK)
    for sx in (-0.385, 0.385):
        builder.add_box((sx, deck_y + 0.18, -1.03), (0.02, 0.10, 0.16), (52, 70, 84),
                        shade=False)
    builder.add_box((0.0, deck_y + 0.12, -1.325), (0.24, 0.24, 0.02), Palette.WOOD_DARK)
    builder.add_box((0.0, deck_y + 0.19, -1.31), (0.05, 0.05, 0.02), Palette.LANTERN,
                    shade=False)
    # lantern hanging at the stern
    builder.add_cylinder((0.0, deck_y + 0.66, -1.35), (0.0, deck_y + 0.56, -1.35),
                         0.008, 0.008, 4, Palette.ROPE, caps=False)
    builder.add_ellipsoid((0.0, deck_y + 0.50, -1.35), (0.055, 0.075, 0.055),
                          Palette.LANTERN, segments=7, rings=4, shade=False)

    # cargo
    for (x, z, r, h) in ((0.30, -0.42, 0.105, 0.20), (0.14, -0.30, 0.09, 0.17),
                         (-0.34, -0.72, 0.08, 0.15)):
        builder.add_cylinder((x, deck_y - 0.035, z), (x, deck_y - 0.035 + h, z),
                             r, r * 0.92, 7, Palette.WOOD_LIGHT, caps=True)
        builder.add_cylinder((x, deck_y + 0.02, z), (x, deck_y + 0.055, z),
                             r * 1.03, r * 1.03, 7, Palette.WOOD_DARK, caps=False)
    builder.add_box((0.27, deck_y + 0.10, 0.18), (0.22, 0.20, 0.22), Palette.WOOD_LIGHT)

    # mast, yard and boom
    builder.add_cylinder((0.0, deck_y, 0.24), (0.0, 2.55, 0.24), 0.075, 0.058,
                         8, Palette.WOOD_LIGHT)
    builder.add_cylinder((0.0, 2.55, 0.24), (0.0, 3.18, 0.24), 0.048, 0.028,
                         8, Palette.WOOD_LIGHT)
    builder.add_cylinder((-0.82, 2.52, 0.24), (0.82, 2.52, 0.24), 0.028, 0.028,
                         5, Palette.WOOD_DARK, caps=True)
    builder.add_cylinder((-0.70, 1.30, 0.24), (0.70, 1.30, 0.24), 0.024, 0.024,
                         5, Palette.WOOD_DARK, caps=True)
    # crow's nest
    builder.add_cylinder((0.0, 2.90, 0.24), (0.0, 2.98, 0.24), 0.17, 0.20,
                         8, Palette.WOOD_DARK, caps=True)
    builder.add_cylinder((0.0, 3.02, 0.24), (0.0, 3.20, 0.24), 0.012, 0.008,
                         4, Palette.ROPE, caps=False)

    # bowsprit
    builder.add_cylinder((0.0, 0.38, 1.72), (0.0, 1.00, 2.80), 0.055, 0.028,
                         6, Palette.WOOD, caps=True)
    # bow figurehead
    builder.add_ellipsoid((0.0, 0.60, 1.98), (0.09, 0.16, 0.10), TRIM,
                          segments=6, rings=4)

    # rigging
    rope_targets = [
        (np.array([0.0, 3.12, 0.24]), np.array([0.0, 1.0, 2.76])),
        (np.array([0.0, 3.12, 0.24]), np.array([0.0, 0.42, -1.55])),
        (np.array([0.0, 2.55, 0.24]), np.array([-0.52, 0.46, -0.70])),
        (np.array([0.0, 2.55, 0.24]), np.array([0.52, 0.46, -0.70])),
        (np.array([0.0, 2.55, 0.24]), np.array([-0.52, 0.50, 1.20])),
        (np.array([0.0, 2.55, 0.24]), np.array([0.52, 0.50, 1.20])),
    ]
    for a, b in rope_targets:
        builder.add_cylinder(a, b, 0.006, 0.006, 3, Palette.ROPE, caps=False)

    # cannon ports along the hull
    for z in (-0.55, -0.05, 0.45):
        for sign in (-1.0, 1.0):
            builder.add_box((sign * 0.54, -0.01, z), (0.03, 0.075, 0.11),
                            (36, 31, 28), shade=False)


def build_ship_mesh(seed: int = 71) -> MeshData:
    rng = np.random.default_rng(seed)
    builder = MeshBuilder()
    _build_hull(builder, rng)
    _build_superstructure(builder, rng)
    return builder.build()


def _build_cloth() -> tuple[MeshData, MeshData, MeshData]:
    """Mainsail, jib and flag.  They are separate so that `cloth_mesh` can move them."""
    sail, jib, flag = MeshBuilder(), MeshBuilder(), MeshBuilder()

    # square mainsail, billowing towards +z
    cols, rows = 8, 8

    def sail_point(u: float, v: float) -> np.ndarray:
        billow = 0.30 * math.sin(math.pi * u) * math.sin(math.pi * (v * 0.9 + 0.05))
        return np.array([(u - 0.5) * (1.52 - 0.18 * v), 2.46 - 1.10 * v, SAIL_Z + billow])

    for r in range(rows):
        for c in range(cols):
            u0, u1, v0, v1 = c / cols, (c + 1) / cols, r / rows, (r + 1) / rows
            color = Palette.SAIL_SHADE if c % 3 == 2 else Palette.SAIL
            if r in (3, 4):
                color = Palette.SAIL_STRIPE
            sail.add_quad(sail_point(u0, v0), sail_point(u1, v0), sail_point(u1, v1),
                          sail_point(u0, v1), color, normal_hint=SUN_DIR)

    # triangular jib between the mast top and the bowsprit, billowing towards +x
    top, tack, clew = (np.array(p) for p in ((0.0, 2.95, 0.34), (0.0, 0.98, 2.72),
                                             (0.0, 0.62, 0.95)))

    def jib_point(u: float, v: float) -> np.ndarray:
        point = top + ((tack - top) * (1.0 - u) + (clew - top) * u) * v
        point[0] = 0.24 * math.sin(math.pi * u) * math.sin(math.pi * v * 0.85)
        return point

    for r in range(rows):
        for c in range(4):
            u0, u1, v0, v1 = c / 4, (c + 1) / 4, r / rows, (r + 1) / rows
            jib.add_quad(jib_point(u0, v0), jib_point(u1, v0), jib_point(u1, v1),
                         jib_point(u0, v1), Palette.SAIL_STRIPE if r == rows - 2 else Palette.SAIL,
                         normal_hint=SUN_DIR)

    # tapering pennant, flat at rest
    strips = 8
    for i in range(strips):
        z0, z1 = FLAG_Z + 0.62 * i / strips, FLAG_Z + 0.62 * (i + 1) / strips
        h0, h1 = 0.13 * (1.0 - i / strips), 0.13 * (1.0 - (i + 1) / strips)
        flag.add_quad((0.0, 3.07 + h0, z0), (0.0, 3.07 - h0, z0), (0.0, 3.07 - h1, z1),
                      (0.0, 3.07 + h1, z1), Palette.FLAG, shade=False)
    return sail.build(), jib.build(), flag.build()


def build_wake_mesh(ship: Ship) -> MeshData:
    """A fading foam ribbon behind the stern, rebuilt from the wake trail."""
    if len(ship.wake) < 3:
        return MeshData(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32),
                        np.zeros((0, 4), np.uint8))
    trail = ship.wake
    triangles = []
    colors = []
    for i in range(len(trail) - 1):
        p0 = trail[i]
        p1 = trail[i + 1]
        direction = p1 - p0
        if np.linalg.norm(direction) < 1e-6:
            continue
        direction /= np.linalg.norm(direction)
        side = np.array([-direction[2], 0.0, direction[0]])
        age0 = i / max(len(trail) - 1, 1)
        age1 = (i + 1) / max(len(trail) - 1, 1)
        w0 = 0.10 + 0.35 * age0
        w1 = 0.10 + 0.35 * age1
        y0 = wave_height(float(p0[0]), float(p0[2]), ship.time) + 0.035
        y1 = wave_height(float(p1[0]), float(p1[2]), ship.time) + 0.035
        a0 = p0 + side * w0
        b0 = p0 - side * w0
        a1 = p1 + side * w1
        b1 = p1 - side * w1
        a0[1] = y0
        b0[1] = y0
        a1[1] = y1
        b1[1] = y1
        alpha0 = int(62 * (1.0 - age0) ** 1.4)
        alpha1 = int(62 * (1.0 - age1) ** 1.4)
        triangles.append(np.stack((a0, b0, b1)))
        triangles.append(np.stack((a0, b1, a1)))
        colors.extend((Palette.FOAM + (alpha0,), Palette.FOAM + (alpha1,)))
    if not triangles:
        return MeshData(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32),
                        np.zeros((0, 4), np.uint8))
    tri_array = np.asarray(triangles, dtype=np.float32)
    rgba = np.asarray(colors, dtype=np.uint8)
    vertex_colors = np.repeat(rgba[:, None, :], 3, axis=1).reshape(-1, 4)
    return MeshData(tri_array.reshape(-1, 3), np.tile(np.array([0, 1, 0], np.float32),
                                                      (tri_array.shape[0] * 3, 1)),
                    vertex_colors)
