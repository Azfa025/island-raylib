"""Api unggun ungu: cincin batu, kayu bakar, lidah api prosedural, dan gumpalan asap.

Modul ini menangani bagian visual/environment dari api unggun (terpisah dari
sistem partikel di `modules/particles.py`):
1. `build_campfire_mesh` : objek statis (cincin batu, kayu bakar, bara, tempat duduk).
2. `build_flame_mesh` & `Campfire.flame_mesh_at` : mesh 3D lidah api bergradasi
   yang digerakkan setiap frame memakai gelombang berjalan (travelling sine wave)
   + dorongan angin dari simulasi fluida.
3. `build_smoke_puffs` : mengubah grid densitas fluida 2D (`FluidGrid`) menjadi
   billboard asap 3D yang diurutkan back-to-front untuk alpha blending.
"""
from __future__ import annotations

import math

import numpy as np

from config import Palette
from core.geometry import MeshBuilder, MeshData, displaced
from core.terrain import campfire_surface

# ---------------------------------------------------------------------------
# Konstanta bentuk & animasi lidah api prosedural
# ---------------------------------------------------------------------------
# Profil radius lidah api dari pangkal (y=0) sampai ujung lancip (y=height).
# Nilai membesar dulu (0.55 -> 1.00) lalu meruncing ke 0.0 membentuk teardrop.
FLAME_RADIUS_PROFILE = (0.55, 0.95, 1.00, 0.84, 0.60, 0.36, 0.15, 0.0)

# Daftar 6 lidah api berlapis:
# (offset_x, offset_z, tinggi, radius, warna_bawah, warna_atas, alpha)
# Lapisan luar paling transparan (alpha 120-130), inti paling terang & pekat (alpha 220).
FLAME_TONGUES = [
    (0.00, 0.00, 1.75, 0.36, Palette.FIRE_MID, Palette.FIRE_OUTER, 120),   # lidah luar utama
    (0.22, 0.10, 1.20, 0.22, Palette.FIRE_MID, Palette.FIRE_OUTER, 130),   # lidah luar kanan
    (-0.22, 0.06, 1.30, 0.23, Palette.FIRE_MID, Palette.FIRE_OUTER, 130),  # lidah luar kiri
    (0.04, -0.22, 1.05, 0.20, Palette.FIRE_MID, Palette.FIRE_OUTER, 130),  # lidah luar belakang
    (0.00, 0.02, 1.15, 0.22, Palette.FIRE_CORE, Palette.FIRE_MID, 170),    # lidah tengah
    (0.00, 0.02, 0.70, 0.14, (255, 244, 255), Palette.FIRE_CORE, 220),     # lidah inti putih
]

# Parameter animasi goyangan lidah api (vertex displacement):
# - Naikkan FLAME_BEND_POWER -> pangkal makin diam, ujung makin melengkung.
# - Naikkan FLAME_SWAY_AMP   -> goyangan kanan-kiri / depan-belakang makin lebar.
# - Naikkan FLAME_WIND_BEND  -> ujung api makin miring mengikuti angin fluida.
FLAME_BEND_POWER = 1.5
FLAME_SWAY_AMP = 0.10
FLAME_WIND_BEND = 0.16


class Campfire:
    def __init__(self, seed: int = 55) -> None:
        x, y, z = campfire_surface()
        self.position = np.array([x, y, z])
        # Titik lahir partikel (dipakai ParticleSystem di core/simulation.py)
        self.emit_origin = self.position + np.array([0.0, 0.24, 0.0])
        # Titik cahaya glow additive (dipakai Renderer di core/renderer.py)
        self.glow_position = self.position + np.array([0.0, 0.42, 0.0])
        self.mesh = build_campfire_mesh(self.position, seed)
        self._flame_rest = build_flame_mesh()

    def flame_mesh_at(self, time: float, wind: np.ndarray) -> MeshData:
        """Geser vertex lidah api tiap frame memakai gelombang berjalan + angin fluida.

        Faktor `bend = y ** 1.5` memastikan pangkal api (y=0) tetap menempel di kayu,
        sedangkan puncaknya meliuk paling lebar dan condong mengikuti `wind[0]`.
        """
        x, y, z = self._flame_rest.vertices.T
        bend = y ** FLAME_BEND_POWER
        offsets = np.zeros_like(self._flame_rest.vertices)

        # Sumbu X (kanan-kiri): gelombang berjalan ke atas (5y - 9t) + dorongan angin
        offsets[:, 0] = bend * (
            FLAME_SWAY_AMP * np.sin(5.0 * y - 9.0 * time + 4.0 * x)
            + FLAME_WIND_BEND * wind[0]
        )
        # Sumbu Y (naik-turun): campuran 2 frekuensi agar tinggi api berkedip organik
        offsets[:, 1] = y * (
            0.12 * np.sin(8.0 * time + 9.0 * x) + 0.06 * np.sin(17.0 * time)
        )
        # Sumbu Z (depan-belakang): gelombang berjalan 3D dengan frekuensi berbeda
        offsets[:, 2] = bend * FLAME_SWAY_AMP * np.sin(
            4.0 * y - 7.5 * time + 5.0 * z + 1.0
        )
        return displaced(self._flame_rest, offsets)


# ---------------------------------------------------------------------------
# Bagian 1: Mesh statis api unggun (batu, kayu bakar, bara, properti sekitar)
# ---------------------------------------------------------------------------
def _add_stone_ring(builder: MeshBuilder, cx: float, cy: float, cz: float,
                    rng: np.random.Generator, seed: int) -> None:
    """Susun 13 batu melingkar sebagai pembatas api unggun."""
    stones = 13
    for i in range(stones):
        ang = math.tau * i / stones + rng.uniform(-0.08, 0.08)
        radius = rng.uniform(0.46, 0.56)
        sx = cx + radius * math.cos(ang)
        sz = cz + radius * math.sin(ang)
        sy = cy + 0.055
        color = Palette.ROCK if i % 2 else Palette.ROCK_DARK
        if i % 3 == 0:
            color = (142, 122, 156)  # sedikit pantulan ungu pada sebagian batu
        builder.add_rock(
            (sx, sy, sz), rng.uniform(0.10, 0.16), seed + i * 7,
            color, detail=0, scale=(1.25, 0.75, 1.0), color_variation=0.10,
        )


def _add_charred_logs(builder: MeshBuilder, cx: float, cy: float, cz: float) -> None:
    """Buat 4 batang kayu bakar bersilang dengan titik bara menyala di atasnya."""
    log_angles = (0.25, 1.45, 2.7, 4.0)
    for i, ang in enumerate(log_angles):
        direction = np.array([math.cos(ang), 0.0, math.sin(ang)])
        perpendicular = np.array([-direction[2], 0.0, direction[0]])
        center = np.array([cx, cy + 0.10 + 0.018 * i, cz])
        start = center - direction * 0.56
        end = center + direction * 0.56 + perpendicular * 0.05
        builder.add_cylinder(start, end, 0.065, 0.050, 6, Palette.WOOD_DARK, caps=True)

        # Titik bara kecil di permukaan atas tiap batang kayu (shade=False agar menyala)
        for t in (0.25, 0.55, 0.8):
            p = start * (1.0 - t) + end * t + np.array([0.0, 0.045, 0.0])
            builder.add_ellipsoid(
                p, (0.045, 0.020, 0.045),
                Palette.FIRE_MID if i % 2 else Palette.EMBER,
                segments=5, rings=3, shade=False,
            )


def _add_coal_bed(builder: MeshBuilder, cx: float, cy: float, cz: float,
                  rng: np.random.Generator) -> None:
    """Tambahkan 9 bongkahan bara api menyala di dasar tungku."""
    for i in range(9):
        ang = rng.uniform(0, math.tau)
        radius = rng.uniform(0.0, 0.32)
        p = (
            cx + radius * math.cos(ang),
            cy + rng.uniform(0.05, 0.10),
            cz + radius * math.sin(ang),
        )
        builder.add_ellipsoid(
            p, (rng.uniform(0.05, 0.10), 0.032, rng.uniform(0.05, 0.10)),
            Palette.FIRE_OUTER if i % 2 else Palette.FIRE_DEEP,
            segments=5, rings=3, shade=False,
        )


def _add_nearby_props(builder: MeshBuilder, cx: float, cy: float, cz: float) -> None:
    """Tambahkan batu tempat duduk dan tumpukan kayu cadangan di dekat api unggun."""
    builder.add_rock(
        (cx - 0.95, cy + 0.10, cz + 0.30), 0.30, 901,
        Palette.ROCK_LIGHT, detail=1, scale=(1.5, 0.45, 0.9),
    )
    for k in range(3):
        builder.add_cylinder(
            (cx + 0.85, cy + 0.06 + k * 0.075, cz - 0.65),
            (cx + 1.32, cy + 0.06 + k * 0.075, cz - 0.45),
            0.055, 0.045, 5, Palette.WOOD if k % 2 else Palette.WOOD_LIGHT, caps=True,
        )


def build_campfire_mesh(position: np.ndarray, seed: int = 55) -> MeshData:
    """Bangun keseluruhan mesh statis api unggun di posisi `position`."""
    rng = np.random.default_rng(seed)
    builder = MeshBuilder()
    cx, cy, cz = (float(v) for v in position)

    _add_stone_ring(builder, cx, cy, cz, rng, seed)
    _add_charred_logs(builder, cx, cy, cz)
    _add_coal_bed(builder, cx, cy, cz, rng)
    _add_nearby_props(builder, cx, cy, cz)
    return builder.build()


# ---------------------------------------------------------------------------
# Bagian 2: Mesh lidah api bergradasi (rest pose)
# ---------------------------------------------------------------------------
def build_flame_mesh() -> MeshData:
    """Bangun 6 lidah api berbentuk teardrop dalam ruang lokal (pangkal di y=0).

    Tiap lidah tersusun dari 7 segmen silinder yang radiusnya mengikuti
    `FLAME_RADIUS_PROFILE` dan warnanya diinterpolasi linear dari bawah ke atas.
    `shade=False` membuat lidah api bersifat emissive (bercahaya sendiri).
    """
    builder = MeshBuilder()
    steps = len(FLAME_RADIUS_PROFILE) - 1

    for x, z, height, radius, low, high, alpha in FLAME_TONGUES:
        for i in range(steps):
            blend = i / steps
            rgb = np.array(low) * (1.0 - blend) + np.array(high) * blend
            y0 = height * i / steps
            y1 = height * (i + 1) / steps
            r0 = radius * FLAME_RADIUS_PROFILE[i]
            r1 = radius * FLAME_RADIUS_PROFILE[i + 1]
            builder.add_cylinder(
                (x, y0, z), (x, y1, z), r0, r1, 9,
                (*rgb, alpha), caps=False, shade=False,
            )
    return builder.build()


# ---------------------------------------------------------------------------
# Bagian 3: Konversi grid densitas fluida -> billboard asap 3D
# ---------------------------------------------------------------------------
def build_smoke_puffs(fluid, fire_position, camera_position, time: float,
                      max_puffs: int = 140, threshold: float = 0.38):
    """Ubah sel grid fluida (`fluid.density`) menjadi billboard asap 3D lembut.

    Tahapan:
    1. Pilih sel dengan densitas > `threshold` (maksimal `max_puffs` sel terpadat).
    2. Petakan koordinat grid 2D (x, y) ke ruang dunia 3D dan beri variasi kedalaman Z.
    3. Hitung ukuran, transparansi (alpha), dan warna (ungu dekat api, abu di atas).
    4. Urutkan dari paling jauh ke paling dekat kamera (back-to-front) untuk alpha blending.
    """
    density = fluid.density
    ys, xs = np.nonzero(density > threshold)
    if ys.size == 0:
        empty = np.zeros((0, 3), np.float32)
        return empty, np.zeros(0, np.float32), np.zeros((0, 4), np.uint8)

    # 1. Batasi jumlah puff agar render tetap ringan (ambil yang paling pekat)
    values = density[ys, xs]
    if values.size > max_puffs:
        keep = np.argpartition(values, -max_puffs)[-max_puffs:]
        ys, xs, values = ys[keep], xs[keep], values[keep]

    # 2. Konversi koordinat grid ke dunia 3D; sisakan zona bawah (0.9 m) khusus lidah api
    fire = np.asarray(fire_position, dtype=np.float64)
    wx = fluid.origin_x + xs * fluid.dx
    wy = fluid.origin_y + ys * fluid.dy
    high = wy > fire[1] + 0.90
    wx, wy, values = wx[high], wy[high], values[high]
    if wx.size == 0:
        empty = np.zeros((0, 3), np.float32)
        return empty, np.zeros(0, np.float32), np.zeros((0, 4), np.uint8)

    # Beri ketebalan di sumbu Z agar asap 2D tampak bervolume di ruang 3D
    layer = ((xs[high] * 7 + ys[high] * 3) % 5) / 4.0 - 0.5
    wz = fire[2] + 0.55 * np.sin(1.4 * wx + 1.1 * wy + time * 0.6) + layer * 0.85
    positions = np.column_stack((wx, wy, wz))

    # 3. Hitung ukuran, alpha, dan warna asap (termasuk pantulan cahaya ungu api di bawah)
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

    # 4. Urutkan back-to-front terhadap kamera agar alpha blending rapi
    cam = np.asarray(camera_position, dtype=np.float64)
    order = np.argsort(-np.linalg.norm(positions - cam[None, :], axis=1))
    return positions[order].astype(np.float32), sizes[order].astype(np.float32), rgba[order]
