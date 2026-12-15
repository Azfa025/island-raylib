"""Sistem partikel api unggun ungu (P17: Emitter, Lifetime, SoA & Ring Buffer).

Semua state partikel disimpan dalam array NumPy pre-allocated (Structure of Arrays / SoA)
sehingga tidak ada pembuatan objek Python baru di dalam loop tiap frame.
Alokasi slot memakai *ring buffer* (object pool berkapasitas tetap).

Tiga keluarga partikel berbagi satu pool:
* FLAME (0) - lidah api ungu yang naik cepat karena gaya apung (buoyancy).
* SPARK (1) - percikan kecil yang melontar cepat lalu jatuh oleh gravitasi.
* EMBER (2) - bara lambat yang melayang mengikuti arah angin dari simulasi fluida.

Catatan interaksi lintas modul:
- Posisi sumber emisi (`origin`) berasal dari `Campfire.emit_origin`.
- Vektor angin (`wind`) berasal dari `FluidGrid.wind_at(...)` di `core/simulation.py`.
- Rendering warna, ukuran, dan additive blending terhadap umur relatif `t = age / life`
  dikerjakan di `core/renderer.py` (`_draw_fire_and_particles`).
"""
from __future__ import annotations

import math

import numpy as np

from config import Palette, ParticleConfig

# ID keluarga partikel (disimpan di array `self.kinds`)
FLAME, SPARK, EMBER = 0, 1, 2

# ---------------------------------------------------------------------------
# Konstanta fisika partikel (dikelompokkan agar efek perubahan nilai jelas)
# ---------------------------------------------------------------------------
# Gaya vertikal (m/s^2):
# - Naikkan FLAME_BUOYANCY -> lidah api lebih tinggi dan tajam ke atas.
# - Buat SPARK_GRAVITY lebih negatif (mis. -9.81) -> percikan lebih cepat jatuh.
FLAME_BUOYANCY = 3.1
FLAME_BUOYANCY_FLICKER = 0.9
SPARK_GRAVITY = -4.4
EMBER_BUOYANCY = 0.42
EMBER_BUOYANCY_FLICKER = 0.25

# Hambatan udara / koefisien drag terhadap angin fluida: a_drag = k * (wind - vel)
# - Naikkan drag -> partikel lebih cepat condong dan terbawa arah angin.
FLAME_DRAG = 0.9
SPARK_DRAG = 0.45
EMBER_DRAG = 1.35

# Redaman kecepatan eksponensial: vel *= exp(-damping * dt)
# - Naikkan damping -> kecepatan partikel lebih cepat melambat (api lebih pendek/padat).
FLAME_DAMPING = 1.55
SPARK_DAMPING = 0.25
EMBER_DAMPING = 0.95

# Amplitudo goyangan horizontal (turbulensi/flicker)
FLAME_SWAY_AMP = 1.35
SHIMMER_AMP = 0.55

# Batas maksimum dt agar simulasi tetap stabil jika frame sempat lag
MAX_DT = 1.0 / 20.0


class ParticleSystem:
    def __init__(self, config: ParticleConfig, seed: int = 11) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)

        # Total anggaran partikel (MAX_PARTICLES)
        self.capacity = (
            config.flame_capacity + config.spark_capacity + config.ember_capacity
        )
        n = self.capacity

        # --- Structure of Arrays (SoA): satu array per atribut ---
        self.positions = np.zeros((n, 3), dtype=np.float64)
        self.velocities = np.zeros((n, 3), dtype=np.float64)
        self.accelerations = np.zeros((n, 3), dtype=np.float64)
        self.ages = np.full(n, 1.0e9, dtype=np.float64)       # umur saat ini (detik)
        self.lifetimes = np.ones(n, dtype=np.float64)         # batas umur maksimum (detik)
        self.sizes = np.zeros(n, dtype=np.float64)            # ukuran dasar billboard
        self.colors = np.zeros((n, 3), dtype=np.float64)      # warna awal RGB (0..255)
        self.kinds = np.full(n, FLAME, dtype=np.int8)         # FLAME / SPARK / EMBER
        self.phases = self.rng.uniform(0.0, math.tau, size=n) # fase acak tiap partikel untuk sin/cos
        self.alive = np.zeros(n, dtype=bool)                  # status hidup/mati

        # --- State ring buffer & emitter ---
        self.cursor = 0  # penunjuk slot berikutnya di ring buffer
        self._emit_accum = {FLAME: 0.0, SPARK: 0.0, EMBER: 0.0}  # carry pecahan emisi
        self._last_dt = 1.0 / 60.0
        self.time = 0.0
        self._active_count = 0

    # ------------------------------------------------------------------ state
    @property
    def active_count(self) -> int:
        """Jumlah partikel yang sedang hidup saat ini."""
        return self._active_count

    def active_indices(self) -> np.ndarray:
        """Kembalikan indeks semua partikel yang masih hidup (dipakai renderer & test)."""
        return np.nonzero(self.alive)[0]

    def clear(self) -> None:
        """Matikan seluruh partikel di pool tanpa menghapus array."""
        self.ages.fill(1.0e9)
        self.alive.fill(False)
        self._active_count = 0

    def reset(self) -> None:
        """Kembalikan sistem partikel ke kondisi awal."""
        self.clear()
        self.time = 0.0
        self.cursor = 0
        self._emit_accum = {FLAME: 0.0, SPARK: 0.0, EMBER: 0.0}

    # --------------------------------------------------------- pool & spawning
    def _next_slots(self, count: int) -> np.ndarray:
        """Ambil `count` indeks slot secara melingkar (ring buffer / object pool)."""
        if count <= 0:
            return np.empty(0, dtype=np.int64)
        idx = (self.cursor + np.arange(count, dtype=np.int64)) % self.capacity
        self.cursor = int((self.cursor + count) % self.capacity)
        return idx

    def _spawn_flame(self, idx: np.ndarray, origin: np.ndarray, wind: np.ndarray) -> None:
        """Inisialisasi atribut partikel FLAME (lidah api utama)."""
        n = len(idx)
        rng = self.rng

        # Posisi lahir merata pada cakram radius 0.22 m (sqrt agar tidak menumpuk di pusat)
        radius = 0.22 * np.sqrt(rng.random(n))
        angle = rng.uniform(0.0, math.tau, n)
        self.positions[idx, 0] = origin[0] + radius * np.cos(angle)
        self.positions[idx, 1] = origin[1] + rng.uniform(0.0, 0.16, n)
        self.positions[idx, 2] = origin[2] + radius * np.sin(angle)

        # Kecepatan awal: naik cepat (vy = 1.45..2.90) + sedikit ikut angin horizontal
        self.velocities[idx, 0] = rng.uniform(-0.42, 0.42, n) + wind[0] * 0.20
        self.velocities[idx, 1] = rng.uniform(1.45, 2.90, n)
        self.velocities[idx, 2] = rng.uniform(-0.42, 0.42, n) + wind[2] * 0.20

        self.ages[idx] = 0.0
        self.lifetimes[idx] = rng.uniform(*self.config.flame_life, n)
        self.sizes[idx] = rng.uniform(0.30, 0.55, n)

        # Warna awal campuran antara inti terang (FIRE_CORE), tengah (FIRE_MID), dan luar (FIRE_OUTER)
        mix = rng.random((n, 1))
        core = np.asarray(Palette.FIRE_CORE, dtype=np.float64)
        mid = np.asarray(Palette.FIRE_MID, dtype=np.float64)
        outer = np.asarray(Palette.FIRE_OUTER, dtype=np.float64)
        self.colors[idx] = np.where(
            mix < 0.30,
            core * (1.0 - mix) + mid * mix,
            mid * (1.0 - mix) + outer * mix,
        )

    def _spawn_spark(self, idx: np.ndarray, origin: np.ndarray, wind: np.ndarray) -> None:
        """Inisialisasi atribut partikel SPARK (percikan kecil yang melontar cepat)."""
        n = len(idx)
        rng = self.rng

        # Posisi lahir pada cakram radius 0.20 m, sedikit lebih tinggi dari dasar api
        angle = rng.uniform(0.0, math.tau, n)
        radius = 0.20 * np.sqrt(rng.random(n))
        self.positions[idx, 0] = origin[0] + radius * np.cos(angle)
        self.positions[idx, 1] = origin[1] + rng.uniform(0.15, 0.45, n)
        self.positions[idx, 2] = origin[2] + radius * np.sin(angle)

        # Kecepatan awal: menyebar lebar (vx/vz = -1.15..1.15) dan melontar tinggi (vy = 1.7..3.4)
        self.velocities[idx, 0] = rng.uniform(-1.15, 1.15, n) + wind[0] * 0.45
        self.velocities[idx, 1] = rng.uniform(1.7, 3.4, n)
        self.velocities[idx, 2] = rng.uniform(-1.15, 1.15, n) + wind[2] * 0.45

        self.ages[idx] = 0.0
        self.lifetimes[idx] = rng.uniform(*self.config.spark_life, n)
        self.sizes[idx] = rng.uniform(0.035, 0.075, n)
        self.colors[idx] = (
            np.asarray(Palette.EMBER, dtype=np.float64)
            * rng.uniform(0.85, 1.0, (n, 1))
        )

    def _spawn_ember(self, idx: np.ndarray, origin: np.ndarray, wind: np.ndarray) -> None:
        """Inisialisasi atribut partikel EMBER (bara lembut yang melayang ikut angin)."""
        n = len(idx)
        rng = self.rng

        # Posisi lahir lebih lebar (radius 0.26 m) dan lebih tinggi di atas nyala api
        angle = rng.uniform(0.0, math.tau, n)
        radius = 0.26 * np.sqrt(rng.random(n))
        self.positions[idx, 0] = origin[0] + radius * np.cos(angle)
        self.positions[idx, 1] = origin[1] + rng.uniform(0.25, 0.8, n)
        self.positions[idx, 2] = origin[2] + radius * np.sin(angle)

        # Kecepatan awal pelan dan paling kuat dipengaruhi angin horizontal (0.55 * wind)
        self.velocities[idx, 0] = rng.uniform(-0.25, 0.25, n) + wind[0] * 0.55
        self.velocities[idx, 1] = rng.uniform(0.25, 0.85, n)
        self.velocities[idx, 2] = rng.uniform(-0.25, 0.25, n) + wind[2] * 0.55

        self.ages[idx] = 0.0
        self.lifetimes[idx] = rng.uniform(*self.config.ember_life, n)
        self.sizes[idx] = rng.uniform(0.045, 0.090, n)
        self.colors[idx] = np.clip(
            np.asarray(Palette.FIRE_MID, dtype=np.float64) * 1.05, 0.0, 255.0
        )

    def _spawn(self, kind: int, count: int, origin: np.ndarray,
               wind: np.ndarray) -> None:
        """Lahirkan `count` partikel baru untuk keluarga `kind` pada slot ring buffer."""
        if count <= 0:
            return
        idx = self._next_slots(count)

        if kind == FLAME:
            self._spawn_flame(idx, origin, wind)
        elif kind == SPARK:
            self._spawn_spark(idx, origin, wind)
        else:
            self._spawn_ember(idx, origin, wind)

        # Atribut umum yang berlaku untuk semua jenis partikel
        self.kinds[idx] = kind
        self.accelerations[idx] = 0.0
        self.phases[idx] = self.rng.uniform(0.0, math.tau, len(idx))
        self.alive[idx] = True

    def emit(self, origin, wind, rates: tuple[float, float, float] | None = None) -> None:
        """Tahap 1 (Lahir): hitung jumlah partikel baru tiap keluarga dengan carry pecahan."""
        c = self.config
        rate_flame, rate_spark, rate_ember = (
            rates if rates else (c.flame_rate, c.spark_rate, c.ember_rate)
        )
        origin_arr = np.asarray(origin, dtype=np.float64)
        wind_arr = np.asarray(wind, dtype=np.float64)

        for kind, rate in ((FLAME, rate_flame), (SPARK, rate_spark), (EMBER, rate_ember)):
            # Akumulasi (rate * dt) agar laju kecil (< 1 partikel/frame) tidak hilang terpotong
            self._emit_accum[kind] += max(rate, 0.0) * self._last_dt
            count = int(self._emit_accum[kind])
            if count > 0:
                self._emit_accum[kind] -= count
                self._spawn(kind, min(count, self.capacity), origin_arr, wind_arr)

    # --------------------------------------------------------- physics update
    def _compute_accelerations(
        self,
        vel: np.ndarray,
        kind: np.ndarray,
        phase: np.ndarray,
        wind_arr: np.ndarray,
        time: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Hitung percepatan total dari buoyancy, gravitasi, drag angin, dan turbulensi."""
        acc = np.zeros_like(vel)
        is_flame = kind == FLAME
        is_spark = kind == SPARK
        is_ember = kind == EMBER

        # 1. Gaya vertikal & gerakan khas tiap keluarga
        if np.any(is_flame):
            # Buoyancy ke atas + goyangan lidah api (flicker)
            acc[is_flame, 1] += FLAME_BUOYANCY + FLAME_BUOYANCY_FLICKER * np.sin(
                time * 7.0 + phase[is_flame]
            )
            acc[is_flame, 0] += FLAME_SWAY_AMP * np.sin(
                time * 5.1 + phase[is_flame] * 1.7
            )
            acc[is_flame, 2] += FLAME_SWAY_AMP * np.cos(
                time * 4.7 + phase[is_flame] * 1.3
            )

        if np.any(is_spark):
            # Percikan jatuh ke bawah karena gravitasi
            acc[is_spark, 1] += SPARK_GRAVITY

        if np.any(is_ember):
            # Bara memiliki daya apung lembut agar melayang perlahan
            acc[is_ember, 1] += EMBER_BUOYANCY + EMBER_BUOYANCY_FLICKER * np.sin(
                time * 1.9 + phase[is_ember]
            )

        # 2. Hambatan udara relatif terhadap angin fluida: a = k * (wind - vel)
        drag_strength = np.zeros(len(kind), dtype=np.float64)
        drag_strength[is_flame] = FLAME_DRAG
        drag_strength[is_spark] = SPARK_DRAG
        drag_strength[is_ember] = EMBER_DRAG
        acc += (wind_arr[None, :] - vel) * drag_strength[:, None]

        # 3. Turbulensi horizontal ringan (deterministik berdasarkan phase & seed)
        acc[:, 0] += SHIMMER_AMP * np.sin(time * 3.3 + phase * 2.1)
        acc[:, 2] += SHIMMER_AMP * np.cos(time * 2.9 + phase * 1.6)

        return acc, is_flame, is_spark, is_ember

    def update(self, dt: float, origin, wind, time: float,
               rates: tuple[float, float, float] | None = None) -> None:
        """Jalankan satu langkah simulasi partikel: emit -> gaya -> integrasi -> umur."""
        if dt <= 0.0:
            return

        # Clamp dt agar lonjakan frame tidak membuat partikel meledak jauh
        self._last_dt = min(dt, MAX_DT)
        dt = self._last_dt
        self.time += dt

        # Tahap 1: Lahirkan partikel baru sesuai laju emisi
        self.emit(origin, wind, rates=rates)

        # Jika tidak ada partikel hidup, selesai lebih awal
        if not np.any(self.alive):
            self._active_count = 0
            return

        # Tahap 2: Ambil subset partikel yang masih hidup
        idx = np.nonzero(self.alive)[0]
        pos = self.positions[idx]
        vel = self.velocities[idx]
        kind = self.kinds[idx]
        phase = self.phases[idx]
        wind_arr = np.asarray(wind, dtype=np.float64)

        # Tahap 3: Hitung percepatan dari seluruh gaya (buoyancy, gravitasi, angin, turbulensi)
        acc, is_flame, is_spark, _ = self._compute_accelerations(
            vel, kind, phase, wind_arr, time
        )
        self.accelerations[idx] = acc

        # Tahap 4: Integrasi Semi-Implicit Euler + redaman kecepatan eksponensial
        vel += acc * dt
        damping = np.where(is_flame, FLAME_DAMPING, np.where(is_spark, SPARK_DAMPING, EMBER_DAMPING))
        vel *= np.exp(-damping * dt)[:, None]
        pos += vel * dt

        self.positions[idx] = pos
        self.velocities[idx] = vel

        # Tahap 5: Perbarui umur dan matikan partikel yang melewati lifetime
        self.ages[idx] += dt
        self.alive[idx] = self.ages[idx] < self.lifetimes[idx]
        self._active_count = int(np.count_nonzero(self.alive))
