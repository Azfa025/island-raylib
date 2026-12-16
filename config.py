"""Konfigurasi pusat untuk proyek Tropical Beach Diorama.

Semua pengaturan utama (ukuran layar, warna, tata letak pulau, hingga parameter
setiap modul animasi) dikumpulkan di file ini. Tujuannya agar kita bisa
mengubah tampilan atau perilaku simulasi dengan mudah tanpa harus membongkar
rumus matematika di file modul lainnya.

Setiap kelas pengaturan memakai `@dataclass(frozen=True)` yang artinya nilainya
bersifat tetap (tidak berubah secara tidak sengaja saat program berjalan) dan
dikirim ke modul-modul simulasi lewat konstruktornya.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Pengaturan Dasar Aplikasi
# --------------------------------------------------------------------------
WINDOW_WIDTH = 1280                                     # Lebar jendela aplikasi (piksel)
WINDOW_HEIGHT = 720                                     # Tinggi jendela aplikasi (piksel)
TARGET_FPS = 60                                         # Target kecepatan gambar (60 frame per detik agar mulus)
TITLE = "Tropical Beach Diorama - UAS Computer Animation"  # Judul yang tampil di bar atas jendela
MAX_FRAME_DT = 1.0 / 30.0                               # Batas jeda maksimum antar frame (mencegah fisika error saat lag)
SEED = 20240617                                         # Angka acak awal agar hasil acakan (rumput, batu, burung) selalu konsisten


# --------------------------------------------------------------------------
# Palet Warna
# Semua warna memakai format RGB (Merah, Hijau, Biru) dengan nilai 0 sampai 255.
# Efek terang-gelap (shading) akan dihitung otomatis oleh `core/geometry.py`.
# --------------------------------------------------------------------------
class Palette:
    # --- Langit & Matahari ---
    SKY_TOP = (44, 126, 184)         # Warna langit bagian paling atas (biru tua)
    SKY_MID = (118, 200, 226)        # Warna langit bagian tengah (biru cerah)
    SKY_HORIZON = (255, 226, 178)    # Warna kaki langit di cakrawala (kuning hangat)
    SUN = (255, 246, 214)            # Warna bulatan matahari

    # --- Air Laut & Ombak ---
    DEEP_WATER = (10, 82, 124)       # Laut dalam di bagian pinggir diorama
    MID_WATER = (20, 156, 172)       # Laut kedalaman sedang
    SHALLOW_WATER = (79, 224, 207)   # Laut dangkal berwarna biru toska dekat pantai
    FOAM = (239, 255, 247)           # Buih ombak putih di tepi pantai

    # --- Pasir Pantai ---
    SAND = (232, 201, 138)           # Warna pasir kering utama
    SAND_LIGHT = (245, 221, 168)     # Warna pasir lebih terang (terkena cahaya)
    SAND_WET = (196, 163, 104)       # Warna pasir basah di dekat air laut
    SAND_DARK = (205, 170, 112)      # Warna pasir lebih gelap / bayangan

    # --- Bebatuan Pulau ---
    ROCK = (116, 110, 101)           # Warna batu utama
    ROCK_LIGHT = (148, 140, 126)     # Bagian batu yang lebih terang
    ROCK_DARK = (79, 76, 72)         # Bagian batu yang lebih gelap

    # --- Batang & Buah Pohon Palem ---
    TRUNK = (137, 95, 60)            # Warna utama batang pohon palem
    TRUNK_DARK = (101, 68, 43)       # Warna sisi gelap batang pohon
    TRUNK_RING = (159, 116, 74)      # Warna garis cincin ruas pada batang
    COCONUT = (94, 68, 40)           # Warna kelapa tua (cokelat)
    COCONUT_LIGHT = (124, 94, 56)    # Warna pantulan terang pada kelapa
    COCONUT_GREEN = (112, 142, 62)   # Warna kelapa muda (hijau)

    # --- Daun / Pelepah Palem ---
    LEAF = (47, 150, 74)             # Hijau utama daun palem
    LEAF_LIGHT = (94, 191, 87)       # Hijau terang daun yang terkena sinar matahari
    LEAF_DARK = (28, 105, 57)        # Hijau tua untuk bagian bawah / teduh
    LEAF_TIP = (170, 214, 104)       # Hijau kekuningan di ujung daun
    LEAF_RIB = (158, 176, 92)        # Warna tulang tengah pelepah daun
    LEAF_DRY = (172, 128, 70)        # Warna daun kering / kecokelatan

    # --- Kapal Layar ---
    WOOD = (112, 69, 41)             # Warna kayu utama lambung kapal
    WOOD_DARK = (77, 46, 30)         # Warna kayu gelap (bayangan / lunas kapal)
    WOOD_LIGHT = (151, 99, 58)       # Warna kayu terang (aksen lambung)
    DECK = (176, 128, 79)            # Warna lantai dek kapal
    SAIL = (244, 230, 199)           # Warna kain layar utama (krem)
    SAIL_SHADE = (214, 194, 158)     # Warna bagian teduh pada kain layar
    SAIL_STRIPE = (189, 72, 63)      # Warna garis merah hiasan layar
    ROPE = (200, 172, 128)           # Warna tali-temali layar
    FLAG = (206, 66, 58)             # Warna bendera merah di puncak tiang
    LANTERN = (255, 206, 120)        # Warna cahaya hangat lentera kapal

    # --- Api Unggun, Bara & Asap (nuansa api ungu) ---
    FIRE_CORE = (238, 202, 255)      # Inti api paling terang di tengah
    FIRE_MID = (184, 104, 255)       # Warna bagian tengah lidah api
    FIRE_OUTER = (96, 38, 180)       # Warna pinggiran luar api
    FIRE_DEEP = (57, 18, 112)        # Warna api paling gelap / mendekati padam
    EMBER = (232, 164, 255)          # Warna bara / percikan api yang melayang
    SMOKE = (120, 101, 141)          # Warna asap yang membumbung dari api unggun

    # --- Kawanan Burung Laut ---
    BIRD_BODY = (248, 243, 230)      # Warna putih krem badan burung
    BIRD_WING = (57, 60, 74)         # Warna abu-abu gelap sayap burung
    BIRD_TIP = (208, 210, 218)       # Warna abu-abu terang ujung sayap
    BIRD_BEAK = (240, 148, 55)       # Warna oranye paruh burung

    # --- Alas / Potongan Diorama di Bawah Laut ---
    BASE_ROCK = (92, 84, 74)         # Warna batu dasar diorama
    BASE_ROCK_LIGHT = (124, 111, 93) # Warna bagian terang batu dasar
    BASE_STRATA = (148, 124, 95)     # Warna lapisan tanah / garis batuan
    BASE_DEEP = (60, 54, 49)         # Warna bagian paling bawah alas diorama
    BASE_SAND = (198, 164, 112)      # Warna lapisan pasir di tepi potongan alas

    # --- Tanaman & Dekorasi Pantai ---
    GRASS = (77, 145, 71)            # Warna rumput hijau utama
    GRASS_LIGHT = (124, 181, 83)     # Warna ujung rumput yang lebih cerah
    BUSH = (55, 122, 64)             # Warna semak-semak
    FLOWER = (244, 167, 170)         # Warna bunga merah muda
    STARFISH = (230, 124, 92)        # Warna bintang laut oranye kemerahan
    SHELL = (247, 224, 199)          # Warna kerang pantai

    # --- Bayangan ---
    SHADOW = (65, 54, 40)            # Warna bayangan objek di atas pasir


# --------------------------------------------------------------------------
# Tata Letak Dunia Diorama
# Mengatur ukuran pulau, luas laut, posisi objek penting, dan arah matahari.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class WorldConfig:
    ocean_radius: float = 15.85                               # Jari-jari total lingkaran laut diorama (meter)
    island_radius: float = 6.4                                # Jari-jari dasar pulau pasir di tengah laut (meter)
    base_bottom: float = -3.1                                 # Kedalaman bagian bawah alas diorama (negatif = di bawah air)
    base_lip_height: float = 0.16                             # Tinggi bibir/tepi pembatas di pinggir alas diorama
    water_level: float = 0.0                                  # Ketinggian patokan permukaan air laut (y = 0)
    palm_position: tuple[float, float] = (-3.25, 0.95)        # Posisi (x, z) pohon palem di atas pulau
    campfire_position: tuple[float, float] = (2.55, 1.95)     # Posisi (x, z) api unggun di atas pulau
    ship_path_radius: float = 11.6                            # Jari-jari lintasan kapal saat mengelilingi pulau
    ship_speed: float = 1.55                                  # Kecepatan dasar kapal berlayar (meter/detik)
    sun_direction: tuple[float, float, float] = (-0.45, 0.80, 0.40)  # Arah datang cahaya matahari (x, y, z) untuk shading


# Instance bawaan tata letak dunia yang langsung dipakai modul lain
WORLD = WorldConfig()


# --------------------------------------------------------------------------
# Parameter Modul-Modul Animasi
# --------------------------------------------------------------------------

# [Modul A - Spline] Mengatur jalur gerak halus dan ayunan kapal di atas ombak
@dataclass(frozen=True)
class SplineConfig:
    samples_per_segment: int = 48    # Jumlah titik halus di tiap ruas jalur (makin besar = belokan makin mulus)
    speed: float = 1.55              # Kecepatan kapal menyusuri jalur spline (meter/detik)
    bob_amplitude: float = 0.055     # Tinggi-rendahnya ayunan kapal terombang-ambing ombak (meter)
    bob_frequency: float = 1.55      # Seberapa cepat irama naik-turun ayunan kapal


# [Modul C - Spring-Mass] Mengatur kelenturan & goyangan pelepah serta batang pohon palem
@dataclass(frozen=True)
class SpringConfig:
    nodes: int = 5                   # Jumlah titik lentur (node) setelah pangkal pelepah yang menempel
    segments: int = 6                # Jumlah ruas pelepah yang dipakai pohon palem (makin banyak = makin lentur)
    segment_length: float = 0.42     # Panjang tiap ruas pelepah daun (meter)
    stiffness: float = 250.0         # Kekakuan pegas penjaga panjang daun (makin besar = makin kaku/tidak melar)
    bend_stiffness: float = 70.0     # Kekakuan lentur agar pelepah tidak mudah tertekuk patah
    root_stiffness: float = 260.0    # Kekakuan pangkal pelepah yang menempel kuat di puncak batang
    shape_stiffness: float = 16.0    # Gaya pemulih agar daun selalu kembali ke bentuk lengkungan aslinya
    damping: float = 1.45            # Redaman goyangan (makin besar = daun makin cepat berhenti bergoyang)
    mass: float = 0.28               # Berat tiap titik ruas daun (makin berat = makin lambat merespons angin)
    gravity: float = -1.9            # Tarikan gravitasi yang membuat daun melengkung ke bawah
    wind_gain: float = 5.5           # Seberapa peka daun saat tertiup angin dari simulasi fluida
    turbulence: float = 2.4          # Kekuatan getaran acak angin agar goyangan tiap daun tampak alami
    substeps: int = 3                # Berapa kali fisika dihitung ulang dalam 1 frame (menjaga pegas tetap stabil)
    max_velocity: float = 26.0       # Batas kecepatan maksimum gerak daun (pengaman agar simulasi tidak meledak)
    max_displacement: float = 6.0    # Batas jarak pergeseran terjauh daun dari posisi awalnya
    # Batang pohon memakai 1 pegas teredam sederhana: percepatan = -k*x - c*v + gain*angin
    trunk_stiffness: float = 5.0     # Kekakuan batang pohon saat kembali tegak
    trunk_damping: float = 0.7       # Redaman goyangan batang pohon
    trunk_wind_gain: float = 1.1     # Seberapa kuat angin ikut menggoyangkan batang pohon


# [Modul D - Particles] Mengatur jumlah, kecepatan muncul, dan umur partikel api unggun
@dataclass(frozen=True)
class ParticleConfig:
    flame_capacity: int = 360                         # Jumlah maksimal partikel lidah api yang aktif bersamaan
    spark_capacity: int = 140                         # Jumlah maksimal partikel percikan api yang aktif bersamaan
    ember_capacity: int = 120                         # Jumlah maksimal partikel bara melayang yang aktif bersamaan
    flame_rate: float = 80.0                          # Banyaknya partikel lidah api yang muncul per detik
    spark_rate: float = 12.0                          # Banyaknya partikel percikan api yang muncul per detik
    ember_rate: float = 5.5                           # Banyaknya partikel bara yang muncul per detik
    flame_life: tuple[float, float] = (0.55, 1.15)    # Rentang umur lidah api (tercepat, terlama) dalam detik
    spark_life: tuple[float, float] = (0.70, 1.60)    # Rentang umur percikan api (tercepat, terlama) dalam detik
    ember_life: tuple[float, float] = (1.80, 3.60)    # Rentang umur bara melayang (tercepat, terlama) dalam detik


# [Modul D - Boids] Mengatur perilaku terbang berkelompok kawanan burung laut
@dataclass(frozen=True)
class BoidConfig:
    count: int = 26                                   # Jumlah total burung di langit diorama
    neighbor_radius: float = 3.20                     # Jarak pandang burung untuk melihat teman di sekitarnya
    separation_radius: float = 1.15                   # Jarak aman agar burung tidak saling bertabrakan
    separation_weight: float = 3.6                    # Kekuatan dorongan menjauh saat terlalu dekat teman (Separation)
    alignment_weight: float = 2.4                     # Kekuatan menyamakan arah terbang dengan teman (Alignment)
    cohesion_weight: float = 1.45                     # Kekuatan mendekat ke pusat kelompok terdekat (Cohesion)
    global_cohesion_weight: float = 0.07              # Tarikan halus ke pusat seluruh kawanan agar tidak terpisah jauh
    max_force: float = 12.0                           # Batas kekuatan belok agar manuver burung tetap mulus & alami
    max_speed: float = 6.8                            # Kecepatan terbang maksimal burung (meter/detik)
    min_speed: float = 3.1                            # Kecepatan terbang minimal agar burung terus melaju di udara
    wind_gain: float = 1.9                            # Seberapa kuat angin fluida mendorong arah terbang burung
    wander_strength: float = 1.2                      # Kekuatan gerak acak ringan agar jalur terbang terasa hidup
    ship_avoid_radius: float = 4.0                    # Jarak aman bagi burung untuk menghindar dari kapal layar
    island_avoid_radius: float = 6.6                  # Jarak aman agar burung tidak menabrak area pulau
    bounds_radius: tuple[float, float] = (5.4, 10.6)  # Batas cincin jarak terbang (terdekat, terjauh) dari pusat pulau
    altitude_band: tuple[float, float] = (4.8, 7.6)   # Batas ketinggian terbang burung (terendah, tertinggi) di atas air


# [Modul F - Stable Fluids] Mengatur grid 2D asap api unggun dan medan angin
@dataclass(frozen=True)
class FluidConfig:
    nx: int = 56                         # Jumlah kotak (sel) grid fluida ke arah mendatar (horizontal)
    ny: int = 28                         # Jumlah kotak (sel) grid fluida ke arah tegak (vertikal)
    width: float = 14.0                  # Lebar area dunia nyata yang dicakup medan angin/asap (meter)
    height: float = 7.0                  # Tinggi area dunia nyata di atas api unggun (meter)
    pressure_iterations: int = 22        # Banyaknya ulangan hitung tekanan agar pusaran asap tampak alami
    diffusion_iterations: int = 3        # Banyaknya ulangan hitung penyebaran kekentalan udara & asap
    viscosity: float = 0.0006            # Kekentalan udara (makin besar = aliran angin makin halus/kental)
    density_diffusion: float = 0.0004    # Kecepatan asap membaur melebar ke area sekitarnya
    density_dissipation: float = 0.30    # Seberapa cepat asap memudar lalu menghilang (1/detik)
    velocity_dissipation: float = 0.55   # Seberapa cepat pusaran & kecepatan angin mereda (1/detik)
    buoyancy: float = 0.95               # Gaya apung panas yang membuat asap otomatis naik ke atas
    ambient_wind: float = -1.05          # Arah & laju angin dasar (m/s); negatif = ke kiri (-X), positif = ke kanan (+X)
    gust: float = 0.35                   # Kekuatan hembusan angin bergelombang agar angin tidak terasa kaku/datar
    injection_rate: float = 2.2          # Ketebalan / laju semburan asap yang dihasilkan dari api unggun
    injection_radius: float = 0.55       # Lebar area sumber asap di atas api (perbandingan terhadap tinggi grid)


# Pengaturan detail jaring (mesh) dan animasi permukaan air laut
@dataclass(frozen=True)
class OceanConfig:
    angular_segments: int = 48    # Jumlah potongan melingkar (makin besar = lingkaran laut makin halus)
    radial_segments: int = 24     # Jumlah lapisan cincin dari tengah pulau ke tepi laut
    wave_scale: float = 0.055     # Skala ketinggian dasar gelombang laut
    wave_speed: float = 1.1       # Faktor kecepatan gerakan ombak


# Gabungan seluruh konfigurasi di atas menjadi satu paket utama aplikasi
@dataclass(frozen=True)
class AppConfig:
    world: WorldConfig = field(default_factory=WorldConfig)             # Pengaturan tata letak dunia diorama
    spline: SplineConfig = field(default_factory=SplineConfig)          # Pengaturan jalur kapal (Spline)
    spring: SpringConfig = field(default_factory=SpringConfig)          # Pengaturan pohon palem (Spring-Mass)
    particles: ParticleConfig = field(default_factory=ParticleConfig)   # Pengaturan api unggun (Particles)
    boids: BoidConfig = field(default_factory=BoidConfig)               # Pengaturan kawanan burung (Boids)
    fluid: FluidConfig = field(default_factory=FluidConfig)             # Pengaturan asap & angin (Stable Fluids)
    ocean: OceanConfig = field(default_factory=OceanConfig)             # Pengaturan permukaan laut
    seed: int = SEED                                                    # Angka acak awal untuk seluruh simulasi


# Konfigurasi bawaan yang langsung dipakai saat program pertama kali dijalankan
DEFAULT_APP = AppConfig()
