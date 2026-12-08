"""Sandy island, tide-line vegetation, rocks and the diorama pedestal.

All geometry is procedural and flat-shaded, which gives the miniature a
hand-painted low-poly feel.  Terrain colours are chosen from height (wet sand,
dry sand, dune highlights) with a little deterministic variation per face.
"""
from __future__ import annotations

import math

import numpy as np

from config import Palette, WorldConfig
from core.geometry import MeshBuilder, MeshData, jitter
from core.mathx import smoothstep
from core.terrain import island_height


def _terrain_color(h: float, r: float, rng: np.random.Generator) -> tuple[int, int, int]:
    if h < -0.05:
        base = np.array(Palette.SAND_WET, dtype=np.float64) * 0.82
    elif h < 0.16:
        base = np.array(Palette.SAND_WET, dtype=np.float64)
    elif h < 0.72:
        base = np.array(Palette.SAND, dtype=np.float64)
    else:
        base = np.array(Palette.SAND_LIGHT, dtype=np.float64)
    # faint green wash in the sheltered centre of the island
    green = smoothstep(2.6, 0.6, r) * 0.12
    if green > 0.0:
        base = base * (1.0 - green) + np.array(Palette.GRASS, dtype=np.float64) * green
    base *= 1.0 + rng.uniform(-0.045, 0.045)
    return tuple(int(min(max(c, 0), 255)) for c in base)


def build_beach_mesh(world: WorldConfig, seed: int = 31) -> MeshData:
    rng = np.random.default_rng(seed)
    builder = MeshBuilder()
    angular = 96
    radial = 30
    theta = np.linspace(0.0, math.tau, angular + 1)
    radii = np.linspace(0.0, 9.6, radial + 1)
    palm_x, palm_z = world.palm_position
    fire_x, fire_z = world.campfire_position

    points = []
    for ri, r in enumerate(radii):
        row = []
        for t in theta:
            x = r * math.cos(t)
            z = r * math.sin(t)
            y = island_height(x, z)
            row.append((x, y, z))
        points.append(row)

    for ri in range(radial):
        for ti in range(angular):
            a = points[ri][ti]
            b = points[ri + 1][ti]
            c = points[ri + 1][ti + 1]
            d = points[ri][ti + 1]
            if ri == 0:
                tris = [(a, b, c)]
            else:
                tris = [(a, b, c), (a, c, d)]
            for tri in tris:
                cx = (tri[0][0] + tri[1][0] + tri[2][0]) / 3.0
                cz = (tri[0][2] + tri[1][2] + tri[2][2]) / 3.0
                h = (tri[0][1] + tri[1][1] + tri[2][1]) / 3.0
                r = math.hypot(cx, cz)
                color = _terrain_color(h, r, rng)

                # fake contact shading around the palm and the fire pit
                palm_d = math.hypot(cx - palm_x, cz - palm_z)
                fire_d = math.hypot(cx - fire_x, cz - fire_z)
                shade = 1.0
                if palm_d < 1.5:
                    shade *= 0.80 + 0.20 * smoothstep(0.45, 1.5, palm_d)
                if fire_d < 1.0:
                    shade *= 0.86 + 0.14 * smoothstep(0.35, 1.0, fire_d)
                if shade < 1.0:
                    color = tuple(int(c * shade) for c in color)
                if fire_d < 1.35:
                    glow = (1.0 - fire_d / 1.35) ** 2 * 0.30
                    purple = (122, 84, 152)
                    color = tuple(int(c * (1.0 - glow) + p * glow)
                                  for c, p in zip(color, purple))
                builder.add_triangle(*tri, color, normal_hint=(0.0, 1.0, 0.0))

    # ------------------------------------------------------------------ rocks
    rock_specs = [
        ((4.55, -2.05), 0.62, (1.20, 0.72, 1.00), 11),
        ((3.85, -2.75), 0.34, (1.00, 0.80, 1.10), 12),
        ((5.10, 2.35), 0.48, (1.10, 0.66, 0.95), 13),
        ((-4.85, -1.55), 0.55, (1.15, 0.75, 1.00), 14),
        ((-3.60, -3.55), 0.32, (0.95, 0.70, 1.20), 15),
        ((1.90, -4.35), 0.44, (1.05, 0.72, 1.00), 16),
        ((5.55, 0.75), 0.28, (1.00, 0.90, 0.90), 17),
        ((-5.25, 2.60), 0.36, (1.20, 0.68, 0.95), 18),
        ((0.55, 4.90), 0.26, (1.00, 0.80, 1.00), 19),
    ]
    for (x, z), radius, scale, rock_seed in rock_specs:
        ground = island_height(x, z)
        y = ground + radius * 0.28
        color = Palette.ROCK if rng.random() < 0.55 else Palette.ROCK_LIGHT
        builder.add_rock((x, y, z), radius, rock_seed, color, detail=1,
                         scale=scale, color_variation=0.12)

    # pebbles around the rocks and tide line
    for _ in range(26):
        angle = rng.uniform(0, math.tau)
        r = rng.uniform(2.4, 5.2)
        x, z = r * math.cos(angle), r * math.sin(angle)
        y = island_height(x, z)
        if y < 0.06:
            continue
        builder.add_rock((x, y + 0.03, z), rng.uniform(0.045, 0.10),
                         int(rng.integers(0, 9999)),
                         Palette.ROCK_LIGHT if rng.random() < 0.5 else Palette.ROCK_DARK,
                         detail=0, color_variation=0.10)

    # ------------------------------------------------------------- vegetation
    grass_positions = []
    attempts = 0
    while len(grass_positions) < 64 and attempts < 800:
        attempts += 1
        angle = rng.uniform(0, math.tau)
        r = rng.uniform(1.4, 4.35)
        x, z = r * math.cos(angle), r * math.sin(angle)
        h = island_height(x, z)
        if h < 0.25:
            continue
        if math.hypot(x - palm_x, z - palm_z) < 0.65:
            continue
        if math.hypot(x - fire_x, z - fire_z) < 0.95:
            continue
        grass_positions.append((x, h, z))

    for x, y, z in grass_positions:
        blades = int(rng.integers(6, 11))
        for _ in range(blades):
            angle = rng.uniform(0, math.tau)
            lean = rng.uniform(0.08, 0.26)
            height = rng.uniform(0.16, 0.40)
            dx, dz = math.cos(angle), math.sin(angle)
            base = np.array([x + rng.uniform(-0.05, 0.05), y,
                             z + rng.uniform(-0.05, 0.05)])
            side = np.array([-dz, 0.0, dx]) * 0.022
            tip = base + np.array([dx * lean, height, dz * lean])
            color = Palette.GRASS_LIGHT if rng.random() < 0.55 else Palette.GRASS
            builder.add_triangle(base - side, base + side, tip, jitter(color, 0.10, rng),
                                 normal_hint=(dx * 0.2, 1.0, dz * 0.2))

    bush_positions = [(2.1, 0.9, 3.0), (-1.6, 0.0, 3.6), (-4.35, 0.0, 0.1),
                      (0.4, 0.0, -3.9), (3.4, 0.0, -1.0)]
    for bx, by, bz in bush_positions:
        ground = island_height(bx, bz)
        for k in range(4):
            ox = rng.uniform(-0.22, 0.22)
            oz = rng.uniform(-0.22, 0.22)
            builder.add_ellipsoid(
                (bx + ox, ground + 0.14 + rng.uniform(0.0, 0.16), bz + oz),
                (rng.uniform(0.16, 0.26), rng.uniform(0.13, 0.20), rng.uniform(0.16, 0.26)),
                Palette.BUSH, segments=7, rings=4, color_jitter=0.10, rng=rng)
        for _ in range(6):
            fx = bx + rng.uniform(-0.30, 0.30)
            fz = bz + rng.uniform(-0.30, 0.30)
            fy = ground + rng.uniform(0.18, 0.36)
            c = Palette.FLOWER if rng.random() < 0.6 else Palette.SAIL
            builder.add_quad((fx - 0.035, fy, fz), (fx, fy + 0.05, fz + 0.02),
                             (fx + 0.035, fy, fz), (fx, fy - 0.01, fz - 0.02),
                             c, shade=False)

    # ------------------------------------------------------ shell / starfish
    for sx, sz, rot in ((4.2, -1.2, 0.4), (-2.2, 3.45, 2.1), (3.1, 2.8, 1.2)):
        sy = island_height(sx, sz)
        if sy < 0.05:
            continue
        for arm in range(5):
            ang = rot + arm * math.tau / 5.0
            tip = np.array([sx + math.cos(ang) * 0.19, sy + 0.015,
                            sz + math.sin(ang) * 0.19])
            left = np.array([sx + math.cos(ang + 0.5) * 0.06, sy + 0.012,
                             sz + math.sin(ang + 0.5) * 0.06])
            right = np.array([sx + math.cos(ang - 0.5) * 0.06, sy + 0.012,
                              sz + math.sin(ang - 0.5) * 0.06])
            builder.add_triangle(left, tip, right, Palette.STARFISH,
                                 normal_hint=(0, 1, 0))

    builder.add_ellipsoid((4.55, island_height(4.55, -0.4) + 0.05, -0.4),
                          (0.10, 0.08, 0.07), Palette.SHELL, segments=7, rings=4)

    # fallen coconuts and a piece of driftwood near the fire
    for ox, oz in ((0.35, -0.35), (0.55, 0.15), (-0.25, 0.42)):
        x, z = palm_x + ox, palm_z + oz
        y = island_height(x, z) + 0.10
        builder.add_ellipsoid((x, y, z), (0.13, 0.12, 0.13), Palette.COCONUT,
                              segments=7, rings=4, color_jitter=0.08, rng=rng)
    drift_x, drift_z = 1.25, 2.65
    drift_y = island_height(drift_x, drift_z)
    builder.add_cylinder((drift_x - 0.55, drift_y + 0.08, drift_z - 0.15),
                         (drift_x + 0.55, drift_y + 0.13, drift_z + 0.25),
                         0.075, 0.055, 6, Palette.WOOD_DARK, caps=True)
    return builder.build()


def build_diorama_base(world: WorldConfig) -> MeshData:
    """Layered rock pedestal that makes the scene read as a miniature diorama."""
    builder = MeshBuilder()
    segments = 96
    levels = [
        (-0.50, 16.18, Palette.ROCK_DARK),
        (-0.95, 15.95, Palette.ROCK),
        (-1.55, 15.35, Palette.BASE_STRATA),
        (-2.10, 14.10, Palette.BASE_ROCK),
        (-2.65, 12.55, Palette.BASE_ROCK_LIGHT),
        (-3.15, 10.30, Palette.BASE_DEEP),
    ]
    rings = []
    for li, (y, radius, color) in enumerate(levels):
        ring = []
        for i in range(segments):
            ang = math.tau * i / segments
            jag = 1.0 + 0.012 * math.sin(5.0 * ang + li * 0.8) + 0.006 * math.sin(11.0 * ang)
            ring.append(np.array([radius * jag * math.cos(ang), y,
                                  radius * jag * math.sin(ang)]))
        rings.append((ring, color))
    for li in range(len(rings) - 1):
        lower = rings[li]
        upper = rings[li + 1]
        for i in range(segments):
            j = (i + 1) % segments
            c = jitter(lower[1], 0.075, np.random.default_rng(800 + li * 31 + i))
            builder.add_quad(lower[0][i], upper[0][i], upper[0][j], lower[0][j],
                             c, normal_hint=lower[0][i] + lower[0][j])
    # bottom cap
    bottom_ring, bottom_color = rings[-1]
    center = np.array([0.0, levels[-1][0], 0.0])
    for i in range(segments):
        j = (i + 1) % segments
        builder.add_triangle(center, bottom_ring[j], bottom_ring[i],
                             jitter(Palette.BASE_DEEP, 0.05, np.random.default_rng(900 + i)),
                             normal_hint=(0, -1, 0))

    # rim: outer cliff, flat top and a sandy lip
    rim_top = 0.35
    rim_inner = 15.78
    rim_outer = 16.30
    rng = np.random.default_rng(77)
    for i in range(segments):
        j = (i + 1) % segments
        a0 = math.tau * i / segments
        a1 = math.tau * j / segments
        outer0 = np.array([rim_outer * math.cos(a0), -0.5, rim_outer * math.sin(a0)])
        outer1 = np.array([rim_outer * math.cos(a1), -0.5, rim_outer * math.sin(a1)])
        top0 = np.array([rim_outer * math.cos(a0), rim_top, rim_outer * math.sin(a0)])
        top1 = np.array([rim_outer * math.cos(a1), rim_top, rim_outer * math.sin(a1)])
        inner0 = np.array([rim_inner * math.cos(a0), rim_top, rim_inner * math.sin(a0)])
        inner1 = np.array([rim_inner * math.cos(a1), rim_top, rim_inner * math.sin(a1)])
        lower0 = np.array([(rim_inner + 0.08) * math.cos(a0), -0.5, (rim_inner + 0.08) * math.sin(a0)])
        lower1 = np.array([(rim_inner + 0.08) * math.cos(a1), -0.5, (rim_inner + 0.08) * math.sin(a1)])
        builder.add_quad(outer0, top0, top1, outer1,
                         jitter(Palette.ROCK, 0.08, rng), normal_hint=outer0)
        builder.add_quad(top0, inner0, inner1, top1,
                         jitter(Palette.SAND, 0.06, rng), normal_hint=(0, 1, 0))
        builder.add_quad(inner0, lower0, lower1, inner1,
                         jitter(Palette.SAND_WET, 0.05, rng), normal_hint=inner0)

    # a few boulders breaking the rim silhouette
    for k, ang in enumerate((0.35, 1.45, 2.4, 3.55, 4.6, 5.55)):
        x = 15.85 * math.cos(ang)
        z = 15.85 * math.sin(ang)
        builder.add_rock((x, rim_top - 0.05, z), 0.42 + 0.16 * (k % 3), 420 + k,
                         Palette.ROCK_LIGHT if k % 2 else Palette.ROCK,
                         detail=1, scale=(1.3, 0.85, 1.1))
    return builder.build()
