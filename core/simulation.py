"""Simulation orchestrator: owns every animated module and the interactions.

The update order is important and is the heart of the project:

    1. fluid.step(dt)                     -> wind + smoke density
    2. ship.update(dt)                    -> moving obstacle on the spline
    3. palm.update(dt, fluid.wind_at)     -> fluid -> spring-mass
    4. flock.update(dt, fluid.wind..., ship) -> fluid + ship -> boids
    5. particles.update(dt, wind)         -> fire particles advected by wind

Every module receives the same dt supplied by the main loop.
"""
from __future__ import annotations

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
        self.timings = {"fluid": 0.0, "ship": 0.0, "palm": 0.0,
                        "boids": 0.0, "particles": 0.0, "ocean": 0.0}
        self.total_ms = 0.0

    # ------------------------------------------------------------------ update
    def update(self, dt: float) -> None:
        dt = min(max(float(dt), 0.0), 1.0 / 20.0)
        if dt <= 0.0:
            return
        self.time += dt
        t_start = _time.perf_counter()

        start = _time.perf_counter()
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
        self.particles.update(dt, self.campfire.emit_origin, self.fire_wind, self.time)
        self.timings["particles"] = (_time.perf_counter() - start) * 1000.0

        start = _time.perf_counter()
        self.ocean.update(self.time)
        self.timings["ocean"] = (_time.perf_counter() - start) * 1000.0

        self.total_ms = (_time.perf_counter() - t_start) * 1000.0

    def warmup(self, seconds: float, fps: float = 60.0) -> None:
        steps = max(1, int(seconds * fps))
        for _ in range(steps):
            self.update(1.0 / fps)

    def _palm_wind(self, positions) -> np.ndarray:
        """Adapter: the fluid field is 2-D (x, y); the palm supplies 3-D points."""
        return self.fluid.wind_at_many(positions[..., 0], positions[..., 1])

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
        }
