"""Simulation orchestrator: owns every animated module and the interactions.

The update order is important and is the heart of the project:

    1. fluid.step(dt)                     -> wind + smoke density
    2. ship.update(dt)                    -> moving obstacle on the spline
    3. palm.update(dt, fluid.wind_at)     -> fluid -> spring-mass
    4. flock.update(dt, fluid.wind..., ship) -> fluid + ship -> boids
    5. particles.update(dt, wind)         -> fire particles advected by wind

Every module receives the same dt supplied by the main loop.

Each module also has a live keyboard control (see ``main.py`` and the help
overlay).  The ``adjust_*`` methods below change real simulation state, so the
effect shows up in the HUD measurements, not only in the picture.
"""
from __future__ import annotations

from dataclasses import replace
import time as _time

import numpy as np

from config import AppConfig, DEFAULT_APP
from environment.campfire import Campfire
from environment.ocean import Ocean
from environment.palm import Palm
from environment.ship import Ship
from modules.boids import Flock
from modules.fluid import FluidGrid
from modules.particles import ParticleSystem


class Simulation:
    # Ranges of the live keyboard controls (one per module).
    SHIP_SPEED_RANGE = (0.25, 4.0)          # A: m/s
    SHIP_SPEED_STEP = 0.25
    SPRING_SCALES = (0.25, 0.5, 1.0, 1.5, 2.0)  # C: multiplies k of the fronds
    GUST_SPEED = 4.5                        # C: m/s kick at the frond tips
    FIRE_SCALES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)  # D: multiplies emission rates
    FLAME_RESPONSE = 2.5                    # D: 1/s, how fast the flame follows the emission
    FLAME_MAX = 1.25                        # D: visible flame size at high emission
    SEPARATION_RANGE = (0.0, 9.0)           # D: boid separation weight
    SEPARATION_STEP = 0.9
    WIND_RANGE = (-3.0, 3.0)                # F: ambient wind of the fluid, m/s
    WIND_STEP = 0.5

    def __init__(self, config: AppConfig = DEFAULT_APP, seed: int | None = None) -> None:
        self.config = config
        self.seed = int(config.seed if seed is None else seed)
        self.time = 0.0
        self.campfire = Campfire(seed=self.seed + 5)
        self.palm = Palm(config.spring, seed=self.seed + 11)
        self.ship = Ship(config.spline, seed=self.seed + 17)
        self.fluid = FluidGrid(config.fluid, self.campfire.position, seed=self.seed + 23)
        self.particles = ParticleSystem(config.particles, seed=self.seed + 29)
        self.flock = Flock(config.boids, seed=self.seed + 31,
                           palm_crown=self.palm.crown)
        self.ocean = Ocean(config.ocean)
        self.fire_wind = np.zeros(3)
        # Visible size of the fire (0 = out, 1 = default).  It follows the emission
        # scale smoothly, so x0 puts the fire out over about a second instead of
        # only stopping the particles; it also feeds the smoke source of the grid.
        self.flame_level = 1.0
        self.timings = {"fluid": 0.0, "ship": 0.0, "palm": 0.0,
                        "boids": 0.0, "particles": 0.0, "ocean": 0.0}
        self.total_ms = 0.0
        self._spring_index = self.SPRING_SCALES.index(1.0)
        self._fire_index = self.FIRE_SCALES.index(1.0)

    # ------------------------------------------------------------------ update
    def update(self, dt: float) -> None:
        dt = min(max(float(dt), 0.0), 1.0 / 20.0)
        if dt <= 0.0:
            return
        self.time += dt
        t_start = _time.perf_counter()

        self._update_flame(dt)

        start = _time.perf_counter()
        self.fluid.source_strength = self.flame_level
        self.fluid.step(dt)
        self.timings["fluid"] = (_time.perf_counter() - start) * 1000.0

        start = _time.perf_counter()
        self.ship.update(dt)
        self.timings["ship"] = (_time.perf_counter() - start) * 1000.0

        start = _time.perf_counter()
        self.palm.update(dt, self._palm_wind, self.time)
        self.timings["palm"] = (_time.perf_counter() - start) * 1000.0

        start = _time.perf_counter()
        self.flock.update(dt, self.fluid.wind_at_many,
                          ship_position=self.ship.position,
                          ship_velocity=self.ship.velocity,
                          time=self.time)
        self.timings["boids"] = (_time.perf_counter() - start) * 1000.0
        start = _time.perf_counter()
        self.fire_wind = self.fluid.wind_at(float(self.campfire.position[0]),
                                            float(self.campfire.position[1]) + 0.9)
        self.particles.update(dt, self.campfire.emit_origin, self.fire_wind, self.time,
                              rates=self._fire_rates())
        self.timings["particles"] = (_time.perf_counter() - start) * 1000.0

        start = _time.perf_counter()
        self.ocean.update(self.time)
        self.timings["ocean"] = (_time.perf_counter() - start) * 1000.0

        self.total_ms = (_time.perf_counter() - t_start) * 1000.0

    def warmup(self, seconds: float, fps: float = 60.0) -> None:
        steps = max(1, int(seconds * fps))
        for _ in range(steps):
            self.update(1.0 / fps)

    def _update_flame(self, dt: float) -> None:
        scale = self.fire_scale
        target = 0.0 if scale <= 0.0 else min(self.FLAME_MAX, float(np.sqrt(scale)))
        self.flame_level += (target - self.flame_level) * (1.0 - np.exp(-self.FLAME_RESPONSE * dt))
        if target == 0.0 and self.flame_level < 0.01:
            self.flame_level = 0.0

    def _palm_wind(self, positions) -> np.ndarray:
        """Adapter: the fluid field is 2-D (x, y); the palm supplies 3-D points."""
        return self.fluid.wind_at_many(positions[..., 0], positions[..., 1])

    def _fire_rates(self) -> tuple[float, float, float]:
        c = self.config.particles
        scale = self.FIRE_SCALES[self._fire_index]
        return (c.flame_rate * scale, c.spark_rate * scale, c.ember_rate * scale)

    # ------------------------------------------------------------ live controls
    # A - spline: travel speed along the arc-length table.
    def adjust_ship_speed(self, delta: float) -> float:
        lo, hi = self.SHIP_SPEED_RANGE
        self.ship.speed = round(float(np.clip(self.ship.speed + delta, lo, hi)), 3)
        return self.ship.speed

    # C - spring-mass: stiffness of every frond spring (structural, bending,
    # root and shape memory) scaled together.
    def adjust_spring_stiffness(self, step: int) -> float:
        self._spring_index = int(np.clip(self._spring_index + step, 0,
                                         len(self.SPRING_SCALES) - 1))
        self._apply_spring_scale()
        return self.spring_scale

    def _apply_spring_scale(self) -> None:
        base = self.config.spring
        scale = self.spring_scale
        self.palm.leaf_system.set_params(replace(
            base, stiffness=base.stiffness * scale,
            bend_stiffness=base.bend_stiffness * scale,
            root_stiffness=base.root_stiffness * scale,
            shape_stiffness=base.shape_stiffness * scale))

    @property
    def spring_scale(self) -> float:
        return self.SPRING_SCALES[self._spring_index]

    # C - spring-mass: a gust that kicks every frond along the wind direction.
    def gust_palm(self) -> None:
        wind = self.fluid.config.ambient_wind
        direction = -1.0 if wind < 0.0 else 1.0
        self.palm.leaf_system.apply_impulse(
            np.array([direction * self.GUST_SPEED, 0.35 * self.GUST_SPEED, 0.0]))

    # D - particles: emission rate of all three particle families.
    def adjust_fire(self, step: int) -> float:
        self._fire_index = int(np.clip(self._fire_index + step, 0,
                                       len(self.FIRE_SCALES) - 1))
        return self.fire_scale

    @property
    def fire_scale(self) -> float:
        return self.FIRE_SCALES[self._fire_index]

    # D - boids: weight of the separation rule.
    def adjust_separation(self, delta: float) -> float:
        lo, hi = self.SEPARATION_RANGE
        cfg = self.flock.config
        weight = round(float(np.clip(cfg.separation_weight + delta, lo, hi)), 3)
        self.flock.config = replace(cfg, separation_weight=weight)
        return weight

    # F - fluid: ambient wind blowing through the grid (and on to C and D).
    def adjust_wind(self, delta: float) -> float:
        lo, hi = self.WIND_RANGE
        cfg = self.fluid.config
        wind = round(float(np.clip(cfg.ambient_wind + delta, lo, hi)), 3)
        self.fluid.config = replace(cfg, ambient_wind=wind)
        return wind

    def reset_controls(self) -> None:
        """Every live control back to the value in config.py."""
        self.ship.speed = self.config.spline.speed
        self._spring_index = self.SPRING_SCALES.index(1.0)
        self._apply_spring_scale()
        self._fire_index = self.FIRE_SCALES.index(1.0)
        self.flock.config = self.config.boids
        self.fluid.config = self.config.fluid

    def controls(self) -> dict:
        """Current value of every live control, and whether it was changed."""
        leaf = self.palm.leaf_system.params
        values = {
            "ship_speed": self.ship.speed,
            "spring_scale": self.spring_scale,
            "spring_k": leaf.stiffness,
            "fire_scale": self.fire_scale,
            "separation": self.flock.config.separation_weight,
            "wind": self.fluid.config.ambient_wind,
        }
        defaults = {
            "ship_speed": self.config.spline.speed,
            "spring_scale": 1.0,
            "spring_k": self.config.spring.stiffness,
            "fire_scale": 1.0,
            "separation": self.config.boids.separation_weight,
            "wind": self.config.fluid.ambient_wind,
        }
        values["changed"] = {k: abs(values[k] - defaults[k]) > 1e-9 for k in defaults}
        return values

    # ----------------------------------------------------------------- metrics
    @property
    def max_leaf_displacement(self) -> float:
        return float(self.palm.leaf_system.max_displacement)

    @property
    def average_flock_velocity(self) -> np.ndarray:
        return self.flock.average_velocity

    def metrics(self) -> dict:
        return {
            "time": self.time,
            "ship_speed": self.ship.speed_value,
            "ship_progress": self.ship.progress,
            "particles": self.particles.active_count,
            "birds": self.flock.count,
            "flock_velocity": self.flock.average_velocity.copy(),
            "flock_speed": self.flock.average_speed,
            "fluid_grid": self.fluid.grid_label,
            "fluid_ms": self.fluid.last_step_ms,
            "leaf_displacement": self.max_leaf_displacement,
            "total_ms": self.total_ms,
            "fire_wind": self.fire_wind.copy(),
            "flame_level": self.flame_level,
            "nearest_bird": self.flock.nearest_neighbour_distance(),
        }
