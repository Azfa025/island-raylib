"""Pembuatan mesh 3D low-poly untuk seluruh kawanan burung (Reynolds Flock).

===========================================================================
1. ENVIRONMENT YANG DIBUAT
===========================================================================
Modul ini membangun geometri visual 3D bagi seluruh kawanan burung laut
(default 26 ekor) yang terbang mengitari langit pulau diorama.
Setiap burung tersusun dari 19 segitiga low-poly:
- Badan utama (8 segitiga berbentuk oktahedron memanjang: moncong hingga ekor).
- Sepasang sayap 2 sendi (2 x 3 = 6 segitiga: bahu -> pergelangan -> ujung sayap).
- Kepala (2 segitiga), paruh oranye (1 segitiga), dan ekor bercabang (2 segitiga).
Seluruh burung digabung menjadi satu *batched triangle soup* memakai vektorisasi
NumPy agar pembuatan mesh tiap frame selesai di bawah 1 ms.

===========================================================================
2. INTERAKSI LINTAS MODUL & ENVIRONMENT
===========================================================================
Modul ini adalah lapisan *visual* dari kawanan burung; simulasi geraknya berasal
dari kolaborasi lintas modul di `core/simulation.py`:
1. Medan Angin Fluida (`modules/fluid.py` -> `FluidGrid.wind_at_many`):
   Angin dari simulasi asap/fluida mendorong & membelokkan kawanan burung.
2. Perilaku Boids (`modules/boids.py` -> `Flock`):
   Menghitung `flock.positions` dan `flock.velocities` dari aturan Separation,
   Alignment, Cohesion, dorongan angin fluida, serta penghindaran pulau, mahkota
   pohon palem (`Palm`), dan kapal yang bergerak (`Ship`).
3. Animasi & Mesh Burung (`environment/birds.py` -> `build_bird_mesh`):
   Membaca `flock.positions`, `flock.velocities`, dan `flock.phases` tiap frame:
   - Basis lokal `(forward, right, up)` dibentuk dari `flock.velocities` sehingga
     moncong burung otomatis menghadap arah terbangnya (ikut berbelok saat kena
     angin fluida atau menghindar dari kapal).
   - Laju terbang (`speed = |velocities|`) memengaruhi frekuensi kepakan lewat
     `WING_SPEED_FACTOR`: burung yang melesat lebih cepat otomatis mengepak lebih
     giat.
4. Renderer (`core/renderer.py`):
   Merender `MeshData` hasil modul ini setiap frame.

===========================================================================
3. KONSEP ANIMASI SAYAP
===========================================================================
- Sayap 2 sendi: pangkal sayap (`arm`) dan ujung sayap (`hand`) berayun sinusoidal
  dengan jeda fase (`HAND_PHASE_LAG = 0.9 rad`) agar sayap tampak melengkung
  fleksibel seperti burung asli.
- Siklus mengepak & meluncur (flapping vs gliding): `smoothstep_array` memodulasi
  amplitudo (`effort`) antara `GLIDE_MIN_EFFORT` (meluncur tenang) hingga `1.0`
  (mengepak penuh).

Catatan parameter terkait di `config.py` (`BoidConfig` & `FluidConfig`):
- Ubah `FluidConfig.ambient_wind` -> angin makin kencang mendorong jalur terbang
  kawanan dan membuat orientasi serta laju kepakan berubah.
- Ubah `BoidConfig.separation_weight` -> kerapatan jarak antar burung berubah.
- Ubah `BoidConfig.altitude_band` -> ketinggian terbang kawanan naik/turun.
"""
from __future__ import annotations

import numpy as np

from config import Palette
from core.geometry import MeshData, shade_colors
from core.mathx import smoothstep_array

# ---------------------------------------------------------------------------
# Konstanta ukuran, proporsi, & animasi sayap burung (beserta efek perubahan)
# ---------------------------------------------------------------------------
# 1. Kecepatan & siklus kepakan sayap:
# - Naikkan WING_BEAT_SPEED   -> kepakan sayap makin cepat (seperti burung kecil).
# - Naikkan WING_SPEED_FACTOR -> burung yang terbang cepat makin ngebut kepakannya
#                                (efek interaksi langsung dari `flock.velocities`).
# - Naikkan GLIDE_CYCLE_SPEED -> pergantian antara mengepak dan meluncur lebih sering.
# - Ubah GLIDE_MIN_EFFORT ke 0.0 -> sayap diam lurus total saat meluncur (gliding);
#   ubah ke 1.0                  -> burung mengepak terus tanpa pernah meluncur.
# - Ubah HAND_PHASE_LAG ke 0.0   -> sayap bergerak kaku seperti papan tanpa tekukan sendi;
#   naikkan (mis. 1.4)           -> ujung sayap makin lentur/tertinggal seperti cambuk.
WING_BEAT_SPEED = 8.5
WING_SPEED_FACTOR = 0.4
GLIDE_CYCLE_SPEED = 0.7
GLIDE_MIN_EFFORT = 0.25
HAND_PHASE_LAG = 0.9

# 2. Amplitudo ayunan sendi sayap (dalam satuan lokal sebelum dikali BIRD_SCALE):
# - Naikkan ARM_FLAP_AMP / HAND_FLAP_AMP -> ayunan sayap atas-bawah makin lebar.
# - Naikkan ARM_BASE_ANGLE -> posisi sayap cenderung membentuk huruf V ke atas (dihedral).
ARM_BASE_ANGLE = 0.08
ARM_FLAP_AMP = 0.26
HAND_BASE_ANGLE = -0.04
HAND_FLAP_AMP = 0.34

# 3. Ukuran & proporsi bentuk burung:
# - Naikkan BIRD_SCALE      -> seluruh ukuran burung membesar merata.
# - Naikkan WING_SPAN_OUTER -> bentang sayap makin panjang (gaya elang/albatros);
#   kecilkan                -> sayap makin pendek/mungil.
# - Naikkan BODY_LENGTH_*   -> badan burung tampak makin ramping/memanjang.
BIRD_SCALE = 0.46
WING_SPAN_INNER = 0.52
WING_SPAN_OUTER = 1.10
BODY_LENGTH_FRONT = 0.30
BODY_LENGTH_BACK = 0.46


def _compute_bird_frame(vel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bangun basis ortonormal lokal (forward, right, up) dari vektor kecepatan burung.

    - `forward` = arah kecepatan (satuan) -> menentukan arah hadap moncong burung.
    - `right`   = up_world x forward (dengan fallback sumbu X jika menukik vertikal).
    - `up`      = forward x right -> arah punggung burung.
    """
    speed = np.linalg.norm(vel, axis=1)
    forward = vel / np.maximum(speed[:, None], 1e-9)
    up_world = np.array([0.0, 1.0, 0.0])

    right = np.cross(up_world, forward)
    right_len = np.linalg.norm(right, axis=1)
    weak = right_len < 0.15  # guard jika burung terbang hampir lurus ke atas/bawah
    if np.any(weak):
        right[weak] = np.cross(np.array([1.0, 0.0, 0.0]), forward[weak])
        right_len = np.linalg.norm(right, axis=1)
    right = right / np.maximum(right_len[:, None], 1e-9)

    up = np.cross(forward, right)
    up = up / np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)
    return speed, forward, right, up


def _compute_wing_offsets(
    time: float, phases: np.ndarray, speed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Hitung offset vertikal sendi dalam (`arm`) dan sendi luar (`hand`) sayap."""
    # Fase kepakan tiap burung dibedakan oleh `phases` agar tidak mengepak serempak kaku
    beat = time * WING_BEAT_SPEED + phases + speed * WING_SPEED_FACTOR

    # `effort` bergerak mulus antara GLIDE_MIN_EFFORT (meluncur) dan 1.0 (mengepak penuh)
    effort = GLIDE_MIN_EFFORT + (1.0 - GLIDE_MIN_EFFORT) * smoothstep_array(
        -0.5, 0.3, np.sin(GLIDE_CYCLE_SPEED * time + 3.0 * phases)
    )
    arm = ARM_BASE_ANGLE + ARM_FLAP_AMP * effort * np.sin(beat)
    hand = HAND_BASE_ANGLE + HAND_FLAP_AMP * effort * np.sin(beat - HAND_PHASE_LAG)
    return arm, hand


def build_bird_mesh(flock, time: float) -> MeshData:
    """Bangun MeshData berisi badan, sayap 2 sendi, kepala, paruh, dan ekor untuk semua burung."""
    n = flock.count
    pos = np.asarray(flock.positions, dtype=np.float64)
    vel = np.asarray(flock.velocities, dtype=np.float64)
    up_world = np.array([0.0, 1.0, 0.0])

    # 1. Orientasi 3D (mengikuti kecepatan hasil Boids + angin fluida) & fase kepakan
    speed, forward, right, up = _compute_bird_frame(vel)
    phases = np.asarray(flock.phases)
    arm, hand = _compute_wing_offsets(time, phases, speed)
    s = BIRD_SCALE

    # 2. Titik-titik kunci kerangka badan burung dalam ruang dunia
    nose = pos + forward * (BODY_LENGTH_FRONT * s) + up * (0.01 * s)
    tail = pos - forward * (BODY_LENGTH_BACK * s)
    top = pos + up * (0.075 * s)
    bottom = pos - up * (0.065 * s)
    left = pos - right * (0.105 * s)
    right_p = pos + right * (0.105 * s)
    head = pos + forward * (BODY_LENGTH_FRONT * s) + up * (0.085 * s)

    body = np.array(Palette.BIRD_BODY, dtype=np.float64)
    wing = np.array(Palette.BIRD_WING, dtype=np.float64)
    wing_inner = np.array(Palette.BIRD_TIP, dtype=np.float64)
    beak = np.array(Palette.BIRD_BEAK, dtype=np.float64)

    triangles: list[np.ndarray] = []
    colors: list[np.ndarray] = []

    def add(tri, color):
        triangles.append(np.stack(tri, axis=1))  # shape: (n, 3, 3)
        colors.append(np.broadcast_to(np.asarray(color, dtype=np.float64), (n, 3)).copy())

    # 3. Badan utama (oktahedron memanjang: 4 sisi depan + 4 sisi belakang)
    add((nose, left, top), body)
    add((nose, top, right_p), body)
    add((nose, right_p, bottom), body * 0.88)
    add((nose, bottom, left), body * 0.88)
    add((tail, top, left), body * 0.86)
    add((tail, right_p, top), body * 0.86)
    add((tail, bottom, right_p), body * 0.78)
    add((tail, left, bottom), body * 0.78)

    # 4. Sayap kiri & kanan 2 sendi: bahu -> pergelangan (`arm`) -> ujung (`arm + hand`)
    for sign in (-1.0, 1.0):
        out = right * (s * sign)
        shoulder_f = pos + out * 0.07 + forward * (0.13 * s) + up * (0.04 * s)
        shoulder_b = pos + out * 0.07 - forward * (0.16 * s) + up * (0.03 * s)
        wrist = pos + out * WING_SPAN_INNER + up * (arm * s)[:, None]
        wrist_f = wrist + forward * (0.16 * s)
        wrist_b = wrist - forward * (0.10 * s)
        tip = (
            pos
            + out * WING_SPAN_OUTER
            + up * ((arm + hand) * s)[:, None]
            - forward * (0.16 * s)
        )
        add((shoulder_f, wrist_f, wrist_b), wing_inner)
        add((shoulder_f, wrist_b, shoulder_b), wing_inner * 0.92)
        add((wrist_f, tip, wrist_b), wing)

    # 5. Kepala, paruh, dan ekor bercabang
    add((nose, head, left), body)
    add((nose, right_p, head), body)
    half = (head + nose) * 0.5
    add((half, head + forward * (0.17 * s), half + up * (0.03 * s)), beak)
    tail_l = tail + right * (0.10 * s) - forward * (0.10 * s)
    tail_r = tail - right * (0.10 * s) - forward * (0.10 * s)
    add((tail, tail_l, top), wing)
    add((tail, top, tail_r), wing)

    # 6. Gabungkan semua segitiga, hitung normal permukaan, dan beri pencahayaan Lambert
    tri_array = np.stack(triangles, axis=1)      # (n, T, 3, 3)
    base_colors = np.stack(colors, axis=1)       # (n, T, 3)
    tri_array = tri_array.reshape(-1, 3, 3)
    base_colors = base_colors.reshape(-1, 3)

    normals = np.cross(
        tri_array[:, 1] - tri_array[:, 0],
        tri_array[:, 2] - tri_array[:, 0],
    )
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
