"""Simulasi fluida grid 2D (Kelompok F, P22 — Stable Fluids, Jos Stam 1999):
asap api unggun & medan angin.

===========================================================================
1. ENVIRONMENT YANG DIBUAT
===========================================================================
Modul ini membentuk sebuah irisan grid Eulerian 2D vertikal (sumbu X =
horizontal kiri/kanan, sumbu Y = vertikal ke atas) berukuran `nx x ny` sel
(default 56 x 28) yang menutupi area dunia `width x height` (default 14 m x 7 m)
tepat di atas posisi api unggun (`fire_position`).

Di setiap sel grid disimpan:
- `u`, `v`   : kecepatan angin horizontal & vertikal dalam satuan dunia (m/s).
- `density`  : kepadatan asap api unggun (0.0 = udara bersih, hingga `MAX_DENSITY`).
- `pressure` : medan tekanan sementara untuk menjaga fluida tetap inkompresibel
               (bebas divergensi, sehingga asap bisa membentuk pusaran alami).

===========================================================================
2. PIPELINE STABLE FLUIDS (TIAP SUBSTEP)
===========================================================================
    _add_forces -> _advect(u,v) -> _diffuse(u,v) -> _project(tekanan)
                -> _advect(density) -> _diffuse(density) -> disipasi -> _inject

===========================================================================
3. INTERAKSI LINTAS MODUL & ENVIRONMENT
===========================================================================
Grid ini bukan sekadar efek visual, melainkan *sumber medan angin nyata* yang
menggerakkan objek lain di diorama (dikoordinasikan oleh `core/simulation.py`):
1. Asap 3D (`environment/campfire.py` -> `build_smoke_puffs`):
   Membaca `fluid.density` untuk mengubah sel asap pekat menjadi billboard 3D.
2. Pohon Palem (`environment/palm.py` + `modules/spring_mass.py`):
   Mensampling `fluid.wind_at_many(...)` di setiap ruas pelepah agar daun palem
   melengkung dan bergoyang mengikuti arah & kekuatan angin.
3. Kawanan Burung (`modules/boids.py` + `environment/birds.py`):
   Mensampling `fluid.wind_at_many(...)` sehingga arah terbang kawanan terdorong
   angin, dan kecepatan burung ikut mempercepat kepakan sayapnya di `birds.py`.
4. Api & Partikel (`modules/particles.py` + `environment/campfire.py`):
   Mensampling `fluid.wind_at(...)` di atas api unggun sehingga lidah api
   condong serta bara & percikan terbawa angin. Sebaliknya, ukuran api
   (`Simulation.flame_level`, tombol `5` / `6`) mengatur `fluid.source_strength`
   sehingga saat api padam (`x0`), sumber asap dan semburan panas ikut berhenti.
5. Kontrol Live (`core/simulation.py` -> `adjust_wind`):
   Mengubah `config.ambient_wind` secara langsung (-3.0 s.d. +3.0 m/s) dan
   efeknya langsung merambat ke asap, palem, burung, dan api.

===========================================================================
4. EFEK MENGUBAH PARAMETER UTAMA (`FluidConfig` di `config.py`)
===========================================================================
- `ambient_wind` (-1.05 m/s) : arah & laju angin dasar. Negatif = bertiup ke kiri
  (-X), positif = ke kanan (+X), 0 = asap naik tegak lurus ke atas.
- `gust` (0.35)              : amplitudo hembusan angin bergelombang. Naikkan ->
  asap & daun palem berayun lebih dramatis; 0 -> angin terasa konstan/datar.
- `buoyancy` (0.95)          : gaya apung asap panas. Naikkan -> asap melesat
  lebih cepat & tinggi ke langit; 0 -> asap tidak naik sendiri, hanya tertiup.
- `viscosity` (0.0006)       : kekentalan udara. Naikkan -> aliran angin jadi
  lebih halus/kental (pusaran kecil menghilang); kecilkan -> aliran lebih tajam.
- `density_diffusion` (0.0004): kecepatan asap membaur melebar. Naikkan -> asap
  cepat kabur & menyebar luas.
- `density_dissipation` (0.30): laju memudarnya asap (1/s). Naikkan -> asap cepat
  habis (kolom asap pendek); kecilkan -> asap bertahan lama dan memanjang jauh.
- `velocity_dissipation` (0.55): redaman energi gerak fluida. Naikkan -> pusaran
  cepat berhenti.
- `injection_rate` / `injection_radius`: ketebalan & lebar sumber asap di api.
- `pressure_iterations` (22) : akurasi solver tekanan. Naikkan -> divergensi makin
  kecil (pusaran lebih realistis) tapi CPU sedikit lebih berat; terlalu rendah ->
  fluida terasa terkompresi/kaku.
"""
from __future__ import annotations

import math
import time as _time

import numpy as np

from config import FluidConfig
from core.mathx import bilinear_sample

# ---------------------------------------------------------------------------
# Konstanta internal simulasi fluida (beserta efek jika nilainya diubah)
# ---------------------------------------------------------------------------
# Batas langkah waktu (detik):
# - MAX_DT menjaga simulasi tetap stabil walau FPS sempat turun drastis.
# - SUBSTEP_DT membagi langkah besar menjadi substep 60 Hz agar adveksi halus.
MAX_DT = 0.10
SUBSTEP_DT = 1.0 / 60.0

# Dinamika angin & pusaran di `_add_forces`:
# - Naikkan WIND_RELAX_RATE  -> kecepatan grid lebih cepat mengejar `ambient_wind`.
# - Naikkan GUST_TIME_FREQ   -> pergantian hembusan angin makin sering/cepat.
# - Naikkan GUST_HEIGHT_FREQ -> perbedaan arah hembusan antar ketinggian makin rapat.
# - Naikkan SWIRL_STRENGTH   -> kolom asap makin meliuk-liuk; 0 -> kolom lebih lurus.
WIND_RELAX_RATE = 1.15
GUST_TIME_FREQ = 0.73
GUST_HEIGHT_FREQ = 0.24
SWIRL_STRENGTH = 0.10
SWIRL_Y_FREQ = 1.4
SWIRL_TIME_FREQ = 1.9

# Profil sumber asap (Gaussian) di atas api unggun pada `_inject`:
# - Naikkan INJECT_HEIGHT_FRAC  -> titik muncul asap bergeser lebih tinggi dari dasar.
# - Naikkan INJECT_SY_METERS    -> sumber asap makin tebal secara vertikal.
# - Naikkan INJECT_UPWARD_BOOST -> semburan awal asap ke atas makin kencang.
# - Naikkan INJECT_DECAY_RATE   -> puncak densitas di sumber lebih cepat meluruh.
# - Naikkan INJECT_WIND_BLEND   -> asap di titik sumber langsung miring ikut angin.
INJECT_HEIGHT_FRAC = 0.045
INJECT_SY_METERS = 0.36
INJECT_DECAY_RATE = 0.15
INJECT_UPWARD_BOOST = 1.35
INJECT_WIND_BLEND = 0.35

# Batas keamanan (clamping) agar nilai grid tidak pernah meledak (NaN/Inf):
# - Naikkan MAX_VELOCITY -> mengizinkan angin/semburan lebih kencang dari 6 m/s.
# - Naikkan MAX_DENSITY  -> mengizinkan gumpalan asap lebih pekat.
MAX_VELOCITY = 6.0
MAX_DENSITY = 4.0

# Angin sintetis sumbu Z (`wz`) saat disampling oleh objek 3D (`wind_at` / `wind_at_many`):
# Karena solver fluida berjalan di irisan 2D (X, Y), komponen Z kecil ini ditambahkan
# agar daun palem dan burung tidak bergerak datar di satu bidang saja.
# - Ubah OUT_OF_PLANE_WIND_AMP ke 0.0 -> angin murni 2D (tidak ada dorongan depan-belakang).
# - Naikkan nilainya -> goyangan daun & burung pada sumbu Z makin terasa.
OUT_OF_PLANE_WIND_AMP = 0.16
OUT_OF_PLANE_X_FREQ = 1.3
OUT_OF_PLANE_Y_FREQ = 0.7
OUT_OF_PLANE_TIME_FREQ = 0.9


class FluidGrid:
    def __init__(self, config: FluidConfig, fire_position, seed: int = 5) -> None:
        self.config = config
        self.nx = int(config.nx)
        self.ny = int(config.ny)
        self.width = float(config.width)
        self.height = float(config.height)

        # Jarak fisik antar sel grid dalam satuan meter dunia
        self.dx = self.width / max(self.nx - 1, 1)
        self.dy = self.height / max(self.ny - 1, 1)

        # Posisi sudut kiri-bawah grid di ruang dunia:
        # Grid dipusatkan secara horizontal pada `fire_position[0]` dan dimulai
        # tepat dari ketinggian dasar api `fire_position[1]`.
        self.fire = np.asarray(fire_position, dtype=np.float64)
        self.origin_x = float(self.fire[0] - self.width * 0.5)
        self.origin_y = float(self.fire[1])
        # Kekuatan sumber asap (0.0 = api padam, 1.0 = normal, hingga ~1.25):
        # diperbarui otomatis oleh `Simulation` mengikuti `flame_level` (tombol 5 / 6).
        self.source_strength = 1.0
        self.rng = np.random.default_rng(seed)

        # Medan utama fluida (shape: ny x nx, baris 0 = bawah/api, baris -1 = atas/langit)
        self.u = np.full((self.ny, self.nx), config.ambient_wind, dtype=np.float64)
        self.v = np.zeros((self.ny, self.nx), dtype=np.float64)
        self.density = np.zeros((self.ny, self.nx), dtype=np.float64)
        self.pressure = np.zeros((self.ny, self.nx), dtype=np.float64)

        # Koordinat indeks grid yang sudah di-cache untuk adveksi & gaya berbasis vektor
        self._xs = np.arange(self.nx, dtype=np.float64)[None, :]
        self._ys = np.arange(self.ny, dtype=np.float64)[:, None]
        self._x_grid = np.broadcast_to(self._xs, (self.ny, self.nx)).astype(np.float64)
        self._y_grid = np.broadcast_to(self._ys, (self.ny, self.nx)).astype(np.float64)
        self._yy = np.arange(self.ny, dtype=np.float64)[:, None]

        # Metrik diagnostik (ditampilkan di HUD & diverifikasi oleh unit test)
        self.time = 0.0
        self.steps = 0
        self.last_step_ms = 0.0
        self.divergence_before = 0.0
        self.divergence_after = 0.0
        self.max_density = 0.0

    # ------------------------------------------------------------------ helpers
    @property
    def grid_label(self) -> str:
        return f"{self.nx} x {self.ny}"

    def _advect(self, field: np.ndarray, u: np.ndarray, v: np.ndarray,
                dt: float) -> np.ndarray:
        """Adveksi Semi-Lagrangian: memindahkan nilai `field` mengikuti aliran (u, v).

        Alih-alih mendorong sel maju ke depan (yang rawan tidak stabil), metode ini
        melacak mundur (backtrace) posisi asal partikel `dt` detik yang lalu lalu
        mengambil nilainya lewat interpolasi bilinear. Hasilnya selalu stabil
        (unconditionally stable) untuk nilai `dt` berapa pun.
        """
        x = self._x_grid - u * (dt / self.dx)
        y = self._y_grid - v * (dt / self.dy)
        return bilinear_sample(field, x, y)

    def _diffuse(self, field: np.ndarray, coefficient: float, dt: float,
                 iterations: int) -> np.ndarray:
        """Difusi implisit (viskositas kecepatan / pembauran densitas asap).

        Menyelesaikan sistem linear `(I - alpha * Laplacian) * result = field`
        menggunakan iterasi relaksasi. Jika `coefficient` dibesarkan, `alpha`
        membesar sehingga nilai tiap sel makin cepat merata dengan 4 tetangganya.
        """
        alpha = coefficient * dt / max(self.dx * self.dy, 1e-9)
        if alpha <= 1e-9:
            return field
        result = field.copy()
        denom = 1.0 + 4.0 * alpha
        for _ in range(iterations):
            result[1:-1, 1:-1] = (
                field[1:-1, 1:-1]
                + alpha * (result[2:, 1:-1] + result[:-2, 1:-1]
                           + result[1:-1, 2:] + result[1:-1, :-2])
            ) / denom
            # Kondisi batas Neumann (gradien nol di tepi grid)
            result[0, :] = result[1, :]
            result[-1, :] = result[-2, :]
            result[:, 0] = result[:, 1]
            result[:, -1] = result[:, -2]
        return result

    def _add_forces(self, dt: float) -> None:
        """Terapkan 3 gaya eksternal: angin ambien+gust, gaya apung (buoyancy), dan pusaran."""
        # 1. Angin ambien + hembusan (gust) sinusoidal yang bervariasi terhadap ketinggian
        target = self.config.ambient_wind + self.config.gust * np.sin(
            self.time * GUST_TIME_FREQ + self._yy * GUST_HEIGHT_FREQ
        )
        blend = 1.0 - math.exp(-WIND_RELAX_RATE * dt)
        self.u += (target - self.u) * blend

        # 2. Gaya apung (buoyancy): sel yang padat asap panas terdorong naik (+Y)
        self.v += self.density * self.config.buoyancy * dt

        # 3. Pusaran sinusoidal lembut agar kolom asap meliuk alami dan tidak simetris kaku
        self.u += (
            SWIRL_STRENGTH
            * np.sin(self._y_grid * SWIRL_Y_FREQ - self.time * SWIRL_TIME_FREQ)
            * dt
            * self.density
        )

    def _inject(self, dt: float) -> None:
        """Suntikkan asap baru & dorongan naik berbentuk Gaussian tepat di atas api unggun."""
        c = self.config
        cx = (self.nx - 1) * 0.5
        cy = INJECT_HEIGHT_FRAC * (self.ny - 1)
        sx = max(c.injection_radius / max(self.dx, 1e-6), 0.9)
        sy = max(INJECT_SY_METERS / max(self.dy, 1e-6), 0.9)
        g = np.exp(-((self._xs - cx) ** 2) / (2.0 * sx * sx)
                   - ((self._yy - cy) ** 2) / (2.0 * sy * sy))

        # `source_strength` (0..~1.25) mengikuti ukuran api dari `Simulation`:
        # saat api padam (x0), tidak ada asap baru maupun semburan panas ke atas.
        s = self.source_strength
        self.density += c.injection_rate * s * dt * g
        self.density *= (1.0 - INJECT_DECAY_RATE * dt)
        self.v += INJECT_UPWARD_BOOST * s * dt * g
        self.u += (c.ambient_wind - self.u) * INJECT_WIND_BLEND * dt * g
        self.density = np.clip(self.density, 0.0, MAX_DENSITY)

    # ------------------------------------------------------------------- step
    def _step(self, dt: float) -> None:
        """Jalankan satu substep penuh pipeline Stable Fluids."""
        # Tahap 1: Gaya eksternal -> adveksi & difusi medan kecepatan (u, v)
        u0 = self.u.copy()
        v0 = self.v.copy()
        self._add_forces(dt)

        self.u = self._advect(self.u, u0, v0, dt)
        self.v = self._advect(self.v, u0, v0, dt)
        self.u = self._diffuse(self.u, self.config.viscosity, dt,
                               self.config.diffusion_iterations)
        self.v = self._diffuse(self.v, self.config.viscosity, dt,
                               self.config.diffusion_iterations)

        # Tahap 2: Proyeksi tekanan agar medan kecepatan inkompresibel (div(u) -> 0)
        self.divergence_before = self._divergence()
        self._project()
        self.divergence_after = self._divergence()

        # Tahap 3: Bawa & baurkan densitas asap mengikuti medan kecepatan bebas-divergensi
        self.density = self._advect(self.density, self.u, self.v, dt)
        self.density = self._diffuse(self.density, self.config.density_diffusion,
                                     dt, self.config.diffusion_iterations)

        # Tahap 4: Disipasi eksponensial (asap memudar, kecepatan meluruh) + injeksi sumber
        self.density *= math.exp(-self.config.density_dissipation * dt)
        self.u *= math.exp(-self.config.velocity_dissipation * dt)
        self.v *= math.exp(-self.config.velocity_dissipation * dt)
        self._inject(dt)

        # Tahap 5: Pengaman numerik agar simulasi tetap terbatas walau terjadi lag panjang
        np.clip(self.u, -MAX_VELOCITY, MAX_VELOCITY, out=self.u)
        np.clip(self.v, -MAX_VELOCITY, MAX_VELOCITY, out=self.v)
        np.nan_to_num(self.u, copy=False)
        np.nan_to_num(self.v, copy=False)
        np.nan_to_num(self.density, copy=False)

        # Tahap 6: Kondisi batas terbuka (open boundaries)
        # Asap yang mencapai sisi kiri, kanan, atau atas langsung keluar domain (tidak menumpuk).
        self.density[:, 0] = 0.0
        self.density[:, -1] = 0.0
        self.density[-1, :] = 0.0
        self.u[:, 0] = self.u[:, 1]
        self.u[:, -1] = self.config.ambient_wind
        # Lantai bawah (tanah di sekitar api) tidak membiarkan aliran tembus ke bawah
        self.v[0, :] = np.maximum(self.v[0, :], 0.0)

    def _divergence(self) -> float:
        """Hitung rata-rata magnitudo divergensi `|du/dx + dv/dy|` di interior grid."""
        div = ((self.u[1:-1, 2:] - self.u[1:-1, :-2]) / (2.0 * self.dx)
               + (self.v[2:, 1:-1] - self.v[:-2, 1:-1]) / (2.0 * self.dy))
        return float(np.mean(np.abs(div)))

    def _project(self) -> None:
        """Proyeksi Helmholtz-Hodge: kurangi gradien tekanan agar medan kecepatan bebas divergensi.

        Menyelesaikan persamaan Poisson `Laplacian(p) = div(u)` secara iteratif,
        lalu mengurangkan `grad(p)` dari `(u, v)`. Ini yang membuat udara di atas api
        saling mendorong ke samping dan membentuk gulungan/pusaran asap.
        """
        p = self.pressure
        div = ((self.u[1:-1, 2:] - self.u[1:-1, :-2]) / (2.0 * self.dx)
               + (self.v[2:, 1:-1] - self.v[:-2, 1:-1]) / (2.0 * self.dy))
        denom = 2.0 / (self.dx * self.dx) + 2.0 / (self.dy * self.dy)
        for _ in range(self.config.pressure_iterations):
            p[1:-1, 1:-1] = (
                (p[1:-1, 2:] + p[1:-1, :-2]) / (self.dx * self.dx)
                + (p[2:, 1:-1] + p[:-2, 1:-1]) / (self.dy * self.dy)
                - div
            ) / denom
            p[0, 1:-1] = p[1, 1:-1]
            p[-1, 1:-1] = p[-2, 1:-1]
            p[1:-1, 0] = p[1:-1, 1]
            p[1:-1, -1] = p[1:-1, -2]
            # Sisi atas, kiri, dan kanan terbuka (p = 0) agar kepulan asap bebas keluar
            p[-1, :] = 0.0
            p[:, 0] = 0.0
            p[:, -1] = 0.0
            p[0, 0] = 0.5 * (p[0, 1] + p[1, 0])
            p[0, -1] = 0.5 * (p[0, -2] + p[1, -1])
            p[-1, 0] = 0.0
            p[-1, -1] = 0.0
        self.pressure = p
        self.u[1:-1, 1:-1] -= (p[1:-1, 2:] - p[1:-1, :-2]) / (2.0 * self.dx)
        self.v[1:-1, 1:-1] -= (p[2:, 1:-1] - p[:-2, 1:-1]) / (2.0 * self.dy)

    def step(self, dt: float) -> None:
        """Majukan simulasi fluida sebesar `dt` detik (otomatis dipecah jadi substep <= 1/60 s)."""
        dt = min(max(dt, 0.0), MAX_DT)
        if dt <= 0.0:
            return
        start = _time.perf_counter()
        substeps = max(1, int(math.ceil(dt / SUBSTEP_DT)))
        h = dt / substeps
        for _ in range(substeps):
            self.time += h
            self._step(h)
            self.steps += 1
        self.last_step_ms = (_time.perf_counter() - start) * 1000.0
        self.max_density = float(self.density.max())

    # ------------------------------------------------------------------ sample
    @staticmethod
    def _bilinear_scalar(field: np.ndarray, gx: float, gy: float) -> float:
        """Interpolasi bilinear cepat untuk satu titik koordinat grid `(gx, gy)`."""
        height, width = field.shape
        gx = 0.0 if gx < 0.0 else (width - 1.0 if gx > width - 1.0 else gx)
        gy = 0.0 if gy < 0.0 else (height - 1.0 if gy > height - 1.0 else gy)
        x0 = int(gx)
        y0 = int(gy)
        x1 = x0 + 1 if x0 + 1 < width else width - 1
        y1 = y0 + 1 if y0 + 1 < height else height - 1
        fx = gx - x0
        fy = gy - y0
        top = field[y0, x0] * (1.0 - fx) + field[y0, x1] * fx
        bottom = field[y1, x0] * (1.0 - fx) + field[y1, x1] * fx
        return float(top * (1.0 - fy) + bottom * fy)

    def velocity_at_uv(self, u_frac: float, v_frac: float) -> tuple[float, float]:
        """Ambil vektor kecepatan 2D `(u, v)` pada koordinat ternormalisasi `[0..1, 0..1]`."""
        gx = (0.0 if u_frac < 0.0 else (1.0 if u_frac > 1.0 else u_frac)) * (self.nx - 1)
        gy = (0.0 if v_frac < 0.0 else (1.0 if v_frac > 1.0 else v_frac)) * (self.ny - 1)
        return (self._bilinear_scalar(self.u, gx, gy),
                self._bilinear_scalar(self.v, gx, gy))

    def density_at_uv(self, u_frac: float, v_frac: float) -> float:
        """Ambil nilai densitas asap pada koordinat ternormalisasi `[0..1, 0..1]`."""
        gx = (0.0 if u_frac < 0.0 else (1.0 if u_frac > 1.0 else u_frac)) * (self.nx - 1)
        gy = (0.0 if v_frac < 0.0 else (1.0 if v_frac > 1.0 else v_frac)) * (self.ny - 1)
        return self._bilinear_scalar(self.density, gx, gy)

    def density_at_many_uv(self, u_frac, v_frac) -> np.ndarray:
        """Versi vektorisasi dari `density_at_uv` untuk banyak titik sekaligus."""
        u_arr = np.clip(np.asarray(u_frac, dtype=np.float64), 0.0, 1.0)
        v_arr = np.clip(np.asarray(v_frac, dtype=np.float64), 0.0, 1.0)
        return bilinear_sample(self.density, u_arr * (self.nx - 1),
                               v_arr * (self.ny - 1))

    def wind_at(self, world_x: float, world_y: float) -> np.ndarray:
        """Ambil vektor angin 3D `[vx, vy, wz]` (m/s) di satu titik dunia `(world_x, world_y)`.

        Dipakai oleh `core/simulation.py` untuk menggerakkan lidah api & partikel api unggun.
        """
        u_frac = (world_x - self.origin_x) / self.width
        v_frac = (world_y - self.origin_y) / self.height
        vx, vy = self.velocity_at_uv(u_frac, v_frac)
        wz = OUT_OF_PLANE_WIND_AMP * math.sin(
            OUT_OF_PLANE_X_FREQ * world_x
            + OUT_OF_PLANE_Y_FREQ * world_y
            - self.time * OUT_OF_PLANE_TIME_FREQ
        )
        return np.array([vx, vy, wz], dtype=np.float64)

    def wind_at_many(self, x, y, z=None) -> np.ndarray:
        """Ambil vektor angin 3D untuk banyak titik dunia sekaligus (vektorisasi NumPy).

        Dipakai oleh:
        - `Palm` (`environment/palm.py`) untuk gaya angin di tiap ruas daun palem.
        - `Flock` (`modules/boids.py`) untuk gaya dorong angin pada seluruh kawanan burung.
        """
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        u_frac = np.clip((x_arr - self.origin_x) / self.width, 0.0, 1.0)
        v_frac = np.clip((y_arr - self.origin_y) / self.height, 0.0, 1.0)
        gx = u_frac * (self.nx - 1)
        gy = v_frac * (self.ny - 1)
        vx = bilinear_sample(self.u, gx, gy)
        vy = bilinear_sample(self.v, gx, gy)
        wz = OUT_OF_PLANE_WIND_AMP * np.sin(
            OUT_OF_PLANE_X_FREQ * x_arr
            + OUT_OF_PLANE_Y_FREQ * y_arr
            - self.time * OUT_OF_PLANE_TIME_FREQ
        )
        return np.stack((vx, vy, wz), axis=-1)

    def reset(self) -> None:
        """Kembalikan seluruh medan kecepatan, tekanan, dan asap ke kondisi awal."""
        self.__init__(self.config, self.fire)
