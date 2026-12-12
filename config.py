"""Central configuration for the tropical beach diorama.

Every tunable lives here so the behaviour can be changed without touching the
mathematical modules.  The modules themselves are pure NumPy and receive these
dataclasses (or plain scalars) through their constructors.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
TARGET_FPS = 60
TITLE = "Tropical Beach Diorama - UAS Computer Animation"
MAX_FRAME_DT = 1.0 / 30.0  # clamp for tab stalls / breakpoints
SEED = 20240617


# --------------------------------------------------------------------------
# Palette.  Colours are RGB tuples in 0..255; shading is baked by geometry.py.
# --------------------------------------------------------------------------
class Palette:
    SKY_TOP = (44, 126, 184)
    SKY_MID = (118, 200, 226)
    SKY_HORIZON = (255, 226, 178)
    SUN = (255, 246, 214)

    DEEP_WATER = (10, 82, 124)
    MID_WATER = (20, 156, 172)
    SHALLOW_WATER = (79, 224, 207)
    FOAM = (239, 255, 247)

    SAND = (232, 201, 138)
    SAND_LIGHT = (245, 221, 168)
    SAND_WET = (196, 163, 104)
    SAND_DARK = (205, 170, 112)

    ROCK = (116, 110, 101)
    ROCK_LIGHT = (148, 140, 126)
    ROCK_DARK = (79, 76, 72)

    TRUNK = (137, 95, 60)
    TRUNK_DARK = (101, 68, 43)
    TRUNK_RING = (159, 116, 74)
    COCONUT = (94, 68, 40)
    COCONUT_LIGHT = (124, 94, 56)
    COCONUT_GREEN = (112, 142, 62)

    LEAF = (47, 150, 74)
    LEAF_LIGHT = (94, 191, 87)
    LEAF_DARK = (28, 105, 57)
    LEAF_TIP = (170, 214, 104)
    LEAF_RIB = (158, 176, 92)
    LEAF_DRY = (172, 128, 70)

    WOOD = (112, 69, 41)
    WOOD_DARK = (77, 46, 30)
    WOOD_LIGHT = (151, 99, 58)
    DECK = (176, 128, 79)
    SAIL = (244, 230, 199)
    SAIL_SHADE = (214, 194, 158)
    SAIL_STRIPE = (189, 72, 63)
    ROPE = (200, 172, 128)
    FLAG = (206, 66, 58)
    LANTERN = (255, 206, 120)

    FIRE_CORE = (238, 202, 255)
    FIRE_MID = (184, 104, 255)
    FIRE_OUTER = (96, 38, 180)
    FIRE_DEEP = (57, 18, 112)
    EMBER = (232, 164, 255)
    SMOKE = (120, 101, 141)

    BIRD_BODY = (248, 243, 230)
    BIRD_WING = (57, 60, 74)
    BIRD_TIP = (208, 210, 218)
    BIRD_BEAK = (240, 148, 55)

    BASE_ROCK = (92, 84, 74)
    BASE_ROCK_LIGHT = (124, 111, 93)
    BASE_STRATA = (148, 124, 95)
    BASE_DEEP = (60, 54, 49)
    BASE_SAND = (198, 164, 112)

    GRASS = (77, 145, 71)
    GRASS_LIGHT = (124, 181, 83)
    BUSH = (55, 122, 64)
    FLOWER = (244, 167, 170)
    STARFISH = (230, 124, 92)
    SHELL = (247, 224, 199)

    SHADOW = (65, 54, 40)


# --------------------------------------------------------------------------
# World layout
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class WorldConfig:
    ocean_radius: float = 15.85
    island_radius: float = 6.4
    base_bottom: float = -3.1
    base_lip_height: float = 0.16
    water_level: float = 0.0
    palm_position: tuple[float, float] = (-3.25, 0.95)
    campfire_position: tuple[float, float] = (2.55, 1.95)
    ship_path_radius: float = 11.6
    ship_speed: float = 1.55
    sun_direction: tuple[float, float, float] = (-0.45, 0.80, 0.40)


WORLD = WorldConfig()


# --------------------------------------------------------------------------
# Module parameters
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SplineConfig:
    samples_per_segment: int = 48
    speed: float = 1.55
    bob_amplitude: float = 0.055
    bob_frequency: float = 1.55


@dataclass(frozen=True)
class SpringConfig:
    nodes: int = 5               # flexible members after the fixed root
    segments: int = 6            # actually used by the palm; nodes = segments
    segment_length: float = 0.42
    stiffness: float = 250.0
    bend_stiffness: float = 70.0
    root_stiffness: float = 260.0
    shape_stiffness: float = 16.0   # pulls a frond back to its grown arch
    damping: float = 1.45
    mass: float = 0.28
    gravity: float = -1.9
    wind_gain: float = 5.5
    turbulence: float = 2.4
    substeps: int = 3
    max_velocity: float = 26.0
    max_displacement: float = 6.0
    # the trunk is one damped spring: x'' = -k x - c x' + gain * wind
    trunk_stiffness: float = 5.0
    trunk_damping: float = 0.7
    trunk_wind_gain: float = 1.1


@dataclass(frozen=True)
class ParticleConfig:
    flame_capacity: int = 360
    spark_capacity: int = 140
    ember_capacity: int = 120
    flame_rate: float = 80.0       # particles / second
    spark_rate: float = 12.0
    ember_rate: float = 5.5
    flame_life: tuple[float, float] = (0.55, 1.15)
    spark_life: tuple[float, float] = (0.70, 1.60)
    ember_life: tuple[float, float] = (1.80, 3.60)


@dataclass(frozen=True)
class BoidConfig:
    count: int = 26
    neighbor_radius: float = 3.20
    separation_radius: float = 1.15
    separation_weight: float = 3.6
    alignment_weight: float = 2.4
    cohesion_weight: float = 1.45
    global_cohesion_weight: float = 0.07
    max_force: float = 12.0
    max_speed: float = 6.8
    min_speed: float = 3.1
    wind_gain: float = 1.9
    wander_strength: float = 1.2
    ship_avoid_radius: float = 4.0
    island_avoid_radius: float = 6.6
    bounds_radius: tuple[float, float] = (5.4, 10.6)
    altitude_band: tuple[float, float] = (4.8, 7.6)


@dataclass(frozen=True)
class FluidConfig:
    nx: int = 56
    ny: int = 28
    width: float = 14.0          # horizontal world extent of the wind field
    height: float = 7.0          # vertical extent above the fire
    pressure_iterations: int = 22
    diffusion_iterations: int = 3
    viscosity: float = 0.0006
    density_diffusion: float = 0.0004
    density_dissipation: float = 0.30    # 1/s
    velocity_dissipation: float = 0.55   # 1/s
    buoyancy: float = 0.95
    ambient_wind: float = -1.05          # m/s, blows from +x toward -x
    gust: float = 0.35
    injection_rate: float = 2.2
    injection_radius: float = 0.55       # fraction of grid height


@dataclass(frozen=True)
class OceanConfig:
    angular_segments: int = 48
    radial_segments: int = 24
    wave_scale: float = 0.055
    wave_speed: float = 1.1


@dataclass(frozen=True)
class AppConfig:
    world: WorldConfig = field(default_factory=WorldConfig)
    spline: SplineConfig = field(default_factory=SplineConfig)
    spring: SpringConfig = field(default_factory=SpringConfig)
    particles: ParticleConfig = field(default_factory=ParticleConfig)
    boids: BoidConfig = field(default_factory=BoidConfig)
    fluid: FluidConfig = field(default_factory=FluidConfig)
    ocean: OceanConfig = field(default_factory=OceanConfig)
    seed: int = SEED


DEFAULT_APP = AppConfig()
