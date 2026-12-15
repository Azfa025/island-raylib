"""Kawanan burung berbasis Reynolds Boids (P18: Separation, Alignment, Cohesion).

Setiap burung (boid) tidak mengikuti jalur yang diprogram satu per satu, melainkan
mengambil keputusan secara lokal berdasarkan tetangga di dalam `neighbor_radius`.
Matriks jarak antar semua pasang burung dihitung sekaligus dengan NumPy (O(n^2),
sangat cepat untuk n = 26 burung).

Interaksi lintas modul & environment:
1. FluidGrid (`wind_fn`)      -> angin fluida mendorong/membelokkan lintasan kawanan.
2. Ship (`ship_position/vel`) -> kapal yang bergerak dihindari sebagai kapsul vertikal
                                 dengan prediksi 0.85 detik ke depan.
3. Palm (`palm_crown`)        -> mahkota pohon palem dihindari sebagai bola (sphere).
4. Island & World Bounds      -> batas cincin radius & pita ketinggian menjaga burung
                                 tetap mengitari pulau secara organik.
"""
from __future__ import annotations

import math

import numpy as np

from config import BoidConfig
from core.mathx import normalize

# ---------------------------------------------------------------------------
# Konstanta perilaku & penghindaran rintangan (dengan efek perubahan nilai)
# ---------------------------------------------------------------------------
MAX_DT = 0.05

# Separation inverse-square: f_sep = -sum(rel / (dist^2 + EPS))
# - Kecilkan SEPARATION_EPS -> tolakan sangat tajam saat burung terlalu mepet.
# - Naikkan SEPARATION_MAX_MAG -> dorongan pemisahan maksimum lebih kuat.
SEPARATION_EPS = 0.08
SEPARATION_MAX_MAG = 5.0

# Jarak prediksi waktu ke depan (detik) untuk menghindari rintangan:
# predicted = pos + vel * PREDICTION_HORIZON
# - Naikkan nilai ini -> burung mulai menghindar dari jarak yang lebih jauh.
PREDICTION_HORIZON = 0.85

# Parameter rintangan lingkungan:
PALM_AVOID_RADIUS = 2.15       # radius bola penghindaran mahkota palem (m)
PALM_AVOID_MULT = 2.2          # pengali kekuatan tolakan palem terhadap max_force
ISLAND_AVOID_MULT = 1.1        # pengali kekuatan tolakan pulau terhadap max_force
SHIP_MAST_HEIGHT = 3.4         # tinggi kapsul vertikal kapal dari dasar ke puncak tiang (m)
SHIP_AVOID_MULT = 2.6          # pengali kekuatan tolakan kapal terhadap max_force
SHIP_UPWARD_BIAS = 1.2         # dorongan naik agar burung terbang melewati layar/tiang
SHIP_SIDE_NUDGE = 1.4          # dorongan menyamping tegak lurus arah gerak kapal

# Kekuatan batas wilayah lunak (soft world bounds):
# - Naikkan gain -> burung lebih cepat dipaksa balik saat keluar cincin/ketinggian.
INNER_BOUND_GAIN = 6.0
OUTER_BOUND_GAIN = 5.0
ALT_LOW_GAIN = 6.0
ALT_HIGH_GAIN = 5.0

# Skala pengaruh angin fluida terhadap percepatan burung
WIND_DRAG_SCALE = 0.16


class Flock:
    def __init__(self, config: BoidConfig, count: int | None = None,
                 seed: int = 99, palm_crown=(0.0, 0.0, 0.0)) -> None:
        self.config = config
        self.count = int(count if count is not None else config.count)
        self.rng = np.random.default_rng(seed)
        n = self.count

        # Posisi awal: tersebar mengelilingi pulau pada radius 7.6..9.4 m, tinggi 5.6..7.2 m
        angles = 0.35 + self.rng.normal(0.0, 0.34, n)
        radii = self.rng.uniform(7.6, 9.4, n)
        heights = self.rng.uniform(5.6, 7.2, n)
        self.positions = np.column_stack((
            radii * np.cos(angles),
            heights,
            radii * np.sin(angles),
        ))

        # Kecepatan awal: tangensial mengitari pulau (4.2..5.2 m/s)
        tangent = np.column_stack((-np.sin(angles), np.zeros(n), np.cos(angles)))
        speed = self.rng.uniform(4.2, 5.2, n)
        self.velocities = tangent * speed[:, None]
        self.velocities[:, 1] = self.rng.uniform(-0.2, 0.2, n)
        self.phases = self.rng.uniform(0.0, math.tau, n)
        self.palm_crown = np.asarray(palm_crown, dtype=np.float64)
        self.time = 0.0

        # Metrik evaluasi kawanan (ditampilkan di HUD & dipakai unit test)
        self.average_velocity = np.zeros(3)
        self.average_speed = 0.0
        self.alignment = 0.0
        self.polarization = 0.0
        self.neighbour_count = 0.0
        self.last_acceleration = np.zeros((n, 3))

    # ---------------------------------------------------- obstacle avoidance
    def _avoid_sphere(self, acc: np.ndarray, predicted: np.ndarray,
                      center: np.ndarray, radius: float, strength: float) -> None:
        """Tolak burung menjauhi rintangan berbentuk bola (pulau / mahkota palem)."""
        delta = predicted - center
        dist = np.linalg.norm(delta, axis=1)
        inside = dist < radius
        if np.any(inside):
            direction = delta[inside] / np.maximum(dist[inside, None], 1e-6)
            # Makin dekat ke pusat rintangan, makin kuat gaya tolaknya
            push = (1.0 - dist[inside] / radius)[:, None] * strength
            acc[inside] += direction * push

    def _avoid_ship(self, acc: np.ndarray, predicted: np.ndarray,
                    ship_position, ship_velocity, radius: float) -> None:
        """Tolak burung menjauhi kapal yang dimodelkan sebagai kapsul vertikal.

        Kapal diwakili segmen vertikal dari `ship_position` setinggi `SHIP_MAST_HEIGHT`.
        Selain tolakan radial, burung diberi bias ke atas (melewati tiang layar) dan
        dorongan menyamping tegak lurus arah gerak kapal.
        """
        if ship_position is None:
            return
        base = np.asarray(ship_position, dtype=np.float64)
        axis = np.array([0.0, SHIP_MAST_HEIGHT, 0.0])
        denom = float(np.dot(axis, axis))
        rel = predicted - base

        # Cari titik terdekat pada sumbu vertikal kapsul kapal (t di [0, 1])
        t = np.clip((rel @ axis) / denom, 0.0, 1.0)
        closest = base + t[:, None] * axis
        delta = predicted - closest
        dist = np.linalg.norm(delta, axis=1)
        inside = dist < radius

        if np.any(inside):
            direction = delta[inside] / np.maximum(dist[inside, None], 1e-6)
            push = (1.0 - dist[inside] / radius) * self.config.max_force * SHIP_AVOID_MULT
            acc[inside] += direction * push[:, None]
            # Bias ke atas agar burung melewati tiang/layar kapal, bukan menabrak lambung
            acc[inside, 1] += SHIP_UPWARD_BIAS

        # Dorongan antisipatif ke samping jika kapal sedang bergerak
        if ship_velocity is not None and np.any(inside):
            sv = np.asarray(ship_velocity, dtype=np.float64)
            side = np.array([-sv[2], 0.0, sv[0]])  # vektor tegak lurus kecepatan kapal di bidang XZ
            length = float(np.linalg.norm(side))
            if length > 1e-6:
                side /= length
                acc[inside] += side[None, :] * SHIP_SIDE_NUDGE

    # --------------------------------------------------------- steering rules
    def _compute_reynolds_rules(
        self, pos: np.ndarray, vel: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Tahap 1: Hitung 3 aturan Reynolds (Separation, Alignment, Cohesion) + Global Cohesion."""
        cfg = self.config

        # Matriks vektor relatif antar semua pasang burung: rel[i, j] = pos[j] - pos[i]
        rel = pos[None, :, :] - pos[:, None, :]
        dist = np.linalg.norm(rel, axis=2)

        # Mask tetangga: berada dalam neighbor_radius dan bukan dirinya sendiri (dist > 1e-5)
        mask = (dist < cfg.neighbor_radius) & (dist > 1.0e-5)
        counts = np.count_nonzero(mask, axis=1).astype(np.float64)
        safe_counts = np.maximum(counts, 1.0)

        # Rata-rata posisi dan kecepatan tetangga di dalam radius pandang
        weighted_pos = (pos[None, :, :] * mask[..., None]).sum(axis=1) / safe_counts[:, None]
        weighted_vel = (vel[None, :, :] * mask[..., None]).sum(axis=1) / safe_counts[:, None]

        # 1. Separation (inverse-square): dorong menjauh dari tetangga yang terlalu dekat
        inv_dist2 = np.where(mask, 1.0 / (dist * dist + SEPARATION_EPS), 0.0)
        separation = -(inv_dist2[..., None] * rel).sum(axis=1)
        separation_mag = np.linalg.norm(separation, axis=1)
        sep_scale = np.minimum(1.0, SEPARATION_MAX_MAG / np.maximum(separation_mag, 1e-9))
        separation *= sep_scale[:, None]

        # 2. Alignment: samakan kecepatan dengan rata-rata kecepatan tetangga
        alignment = weighted_vel - vel

        # 3. Cohesion: tarik menuju pusat massa tetangga
        cohesion = weighted_pos - pos

        # Burung tanpa tetangga tidak boleh menganggap rata-rata nol sebagai target di origin (0,0,0)
        valid = counts > 0.0
        separation[~valid] = 0.0
        alignment[~valid] = 0.0
        cohesion[~valid] = 0.0

        # Gabungkan ketiga aturan sesuai bobot di BoidConfig
        acc = (
            cfg.separation_weight * separation
            + cfg.alignment_weight * alignment
            + cfg.cohesion_weight * cohesion
        )

        # Global cohesion sangat lemah agar burung yang terpisah tetap kembali ke kawanan
        centroid = pos.mean(axis=0)
        acc += (centroid - pos) * cfg.global_cohesion_weight
        return acc, counts

    def _apply_world_bounds(self, acc: np.ndarray, pos: np.ndarray) -> None:
        """Tahap 2: Batas wilayah lunak (cincin radius & pita ketinggian di sekitar pulau)."""
        cfg = self.config

        # Batas cincin horizontal [r_min, r_max] dari pusat pulau (0, 0)
        radius = np.hypot(pos[:, 0], pos[:, 2])
        r_min, r_max = cfg.bounds_radius
        outward = pos[:, [0, 2]] / np.maximum(radius[:, None], 1e-6)
        near_inner = radius < r_min
        near_outer = radius > r_max
        acc[near_inner, 0] += outward[near_inner, 0] * (r_min - radius[near_inner]) * INNER_BOUND_GAIN
        acc[near_inner, 2] += outward[near_inner, 1] * (r_min - radius[near_inner]) * INNER_BOUND_GAIN
        acc[near_outer, 0] -= outward[near_outer, 0] * (radius[near_outer] - r_max) * OUTER_BOUND_GAIN
        acc[near_outer, 2] -= outward[near_outer, 1] * (radius[near_outer] - r_max) * OUTER_BOUND_GAIN

        # Batas pita ketinggian vertikal [lo, hi]
        lo, hi = cfg.altitude_band
        below = pos[:, 1] < lo
        above = pos[:, 1] > hi
        acc[below, 1] += (lo - pos[below, 1]) * ALT_LOW_GAIN
        acc[above, 1] -= (pos[above, 1] - hi) * ALT_HIGH_GAIN

    def _apply_obstacle_avoidance(
        self,
        acc: np.ndarray,
        pos: np.ndarray,
        vel: np.ndarray,
        ship_position,
        ship_velocity,
    ) -> None:
        """Tahap 3: Hindari palem, pulau, dan kapal memakai prediksi posisi 0.85 detik ke depan."""
        cfg = self.config
        predicted = pos + vel * PREDICTION_HORIZON

        self._avoid_sphere(
            acc, predicted, self.palm_crown, PALM_AVOID_RADIUS, cfg.max_force * PALM_AVOID_MULT
        )
        self._avoid_sphere(
            acc, predicted, np.array([0.0, 1.2, 0.0]),
            cfg.island_avoid_radius, cfg.max_force * ISLAND_AVOID_MULT,
        )
        self._avoid_ship(acc, predicted, ship_position, ship_velocity, cfg.ship_avoid_radius)

    def _apply_wander_and_wind(
        self, acc: np.ndarray, pos: np.ndarray, vel: np.ndarray, wind_fn
    ) -> None:
        """Tahap 4: Tambahkan variasi jelajah (wander) & dorongan angin dari simulasi fluida."""
        cfg = self.config
        phase = self.phases

        # Wander sinusoidal agar lintasan kawanan tetap organik dan tidak monoton
        acc[:, 0] += cfg.wander_strength * np.sin(self.time * 1.15 + phase * 2.0)
        acc[:, 1] += 0.45 * cfg.wander_strength * np.cos(self.time * 0.9 + phase * 1.3)
        acc[:, 2] += cfg.wander_strength * np.cos(self.time * 1.27 + phase * 1.7)

        # Interaksi Fluid -> Boids: hambatan relatif terhadap medan angin fluida
        wind = np.asarray(wind_fn(pos[:, 0], pos[:, 1], pos[:, 2]), dtype=np.float64)
        if wind.ndim == 1:
            wind = np.broadcast_to(wind, (self.count, 3))
        acc += (wind - vel) * (cfg.wind_gain * WIND_DRAG_SCALE)

    def _integrate_and_clamp(
        self, pos: np.ndarray, vel: np.ndarray, acc: np.ndarray, dt: float
    ) -> None:
        """Tahap 5: Batasi max_force, integrasi Semi-Implicit Euler, dan batasi [min_speed, max_speed]."""
        cfg = self.config

        # Batasi percepatan maksimum agar belokan burung mulus (tidak patah seketika)
        acc_mag = np.linalg.norm(acc, axis=1)
        limit = np.minimum(1.0, cfg.max_force / np.maximum(acc_mag, 1e-9))
        acc *= limit[:, None]

        # Integrasi kecepatan lalu jaga dalam rentang [min_speed, max_speed]
        vel += acc * dt
        speeds = np.linalg.norm(vel, axis=1)
        slow = speeds < cfg.min_speed
        if np.any(slow):
            vel[slow] *= cfg.min_speed / np.maximum(speeds[slow, None], 1e-9)
        fast = speeds > cfg.max_speed
        if np.any(fast):
            vel[fast] *= cfg.max_speed / np.maximum(speeds[fast, None], 1e-9)

        # Integrasi posisi
        pos += vel * dt
        self.last_acceleration = acc

    def _update_metrics(self, vel: np.ndarray, counts: np.ndarray) -> None:
        """Tahap 6: Hitung metrik kekompakan kawanan (average velocity, polarization, alignment)."""
        self.average_velocity = vel.mean(axis=0)
        self.average_speed = float(np.linalg.norm(vel, axis=1).mean())

        unit = vel / np.maximum(np.linalg.norm(vel, axis=1, keepdims=True), 1e-9)
        # Polarization = ||rata-rata arah vektor satuan|| dalam [0, 1] (1 = semua searah)
        self.polarization = float(np.linalg.norm(unit.mean(axis=0)))

        if np.linalg.norm(self.average_velocity) > 1e-6:
            avg_dir = normalize(self.average_velocity)
            dots = unit @ avg_dir
            self.alignment = float(np.mean(dots))
        else:
            self.alignment = 0.0
        self.neighbour_count = float(counts.mean())

    # ----------------------------------------------------------------- update
    def update(self, dt: float, wind_fn, ship_position=None, ship_velocity=None,
               time: float | None = None) -> None:
        """Jalankan satu langkah simulasi kawanan burung."""
        if dt <= 0.0:
            return
        dt = min(dt, MAX_DT)
        self.time = self.time + dt if time is None else time
        pos = self.positions
        vel = self.velocities

        acc, counts = self._compute_reynolds_rules(pos, vel)
        self._apply_world_bounds(acc, pos)
        self._apply_obstacle_avoidance(acc, pos, vel, ship_position, ship_velocity)
        self._apply_wander_and_wind(acc, pos, vel, wind_fn)
        self._integrate_and_clamp(pos, vel, acc, dt)
        self._update_metrics(vel, counts)

    # ------------------------------------------------------------------ tests
    def nearest_neighbour_distance(self) -> float:
        """Jarak terdekat di antara seluruh pasangan burung (dipakai unit test)."""
        delta = self.positions[None, :, :] - self.positions[:, None, :]
        dist = np.linalg.norm(delta, axis=2)
        np.fill_diagonal(dist, np.inf)
        return float(dist.min())

    def reset(self) -> None:
        self.__init__(self.config, self.count, seed=99, palm_crown=self.palm_crown)
