"""Custom GPU-friendly particle system for the purple campfire.

All particle state lives in pre-allocated NumPy arrays (positions, velocities,
accelerations, ages, lifetimes, sizes and colours).  Spawning uses a ring buffer
and update is fully vectorised, so no Python particle objects are allocated in
the hot loop.

Three families share the pool:

* flame  - buoyant violet licks that fade from white-lavender to deep purple,
* spark  - fast, small, gravity-driven embers,
* ember  - slow drifting glow that follows the wind.

The fire is the source of the fluid simulation's smoke, but the visible flames
are these particles (a separate, artistically controlled effect).
"""
from __future__ import annotations

import math

import numpy as np

from config import Palette, ParticleConfig

FLAME, SPARK, EMBER = 0, 1, 2


class ParticleSystem:
    def __init__(self, config: ParticleConfig, seed: int = 11) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.capacity = config.flame_capacity + config.spark_capacity + config.ember_capacity
        n = self.capacity
        self.positions = np.zeros((n, 3), dtype=np.float64)
        self.velocities = np.zeros((n, 3), dtype=np.float64)
        self.accelerations = np.zeros((n, 3), dtype=np.float64)
        self.ages = np.full(n, 1.0e9, dtype=np.float64)
        self.lifetimes = np.ones(n, dtype=np.float64)
        self.sizes = np.zeros(n, dtype=np.float64)
        self.colors = np.zeros((n, 3), dtype=np.float64)
        self.kinds = np.full(n, FLAME, dtype=np.int8)
        self.phases = self.rng.uniform(0.0, math.tau, size=n)
        self.alive = np.zeros(n, dtype=bool)
        self.cursor = 0
        self._emit_accum = {FLAME: 0.0, SPARK: 0.0, EMBER: 0.0}
        self._last_dt = 1.0 / 60.0
        self.time = 0.0
        self._active_count = 0

    # ------------------------------------------------------------------ spawn
    @property
    def active_count(self) -> int:
        return self._active_count

    def clear(self) -> None:
        self.ages.fill(1.0e9)
        self.alive.fill(False)
        self._active_count = 0

    def _next_slots(self, count: int) -> np.ndarray:
        if count <= 0:
            return np.empty(0, dtype=np.int64)
        idx = (self.cursor + np.arange(count, dtype=np.int64)) % self.capacity
        self.cursor = int((self.cursor + count) % self.capacity)
        return idx

    def _spawn(self, kind: int, count: int, origin: np.ndarray,
               wind: np.ndarray) -> None:
        if count <= 0:
            return
        idx = self._next_slots(count)
        c = self.config
        n = len(idx)
        rng = self.rng
        if kind == FLAME:
            radius = 0.22 * np.sqrt(rng.random(n))
            angle = rng.uniform(0.0, math.tau, n)
            self.positions[idx, 0] = origin[0] + radius * np.cos(angle)
            self.positions[idx, 1] = origin[1] + rng.uniform(0.0, 0.16, n)
            self.positions[idx, 2] = origin[2] + radius * np.sin(angle)
            self.velocities[idx, 0] = rng.uniform(-0.42, 0.42, n) + wind[0] * 0.20
            self.velocities[idx, 1] = rng.uniform(1.45, 2.90, n)
            self.velocities[idx, 2] = rng.uniform(-0.42, 0.42, n) + wind[2] * 0.20
            self.ages[idx] = 0.0
            self.lifetimes[idx] = rng.uniform(*c.flame_life, n)
            self.sizes[idx] = rng.uniform(0.30, 0.55, n)
            mix = rng.random((n, 1))
            core = np.asarray(Palette.FIRE_CORE, dtype=np.float64)
            mid = np.asarray(Palette.FIRE_MID, dtype=np.float64)
            outer = np.asarray(Palette.FIRE_OUTER, dtype=np.float64)
            self.colors[idx] = np.where(mix < 0.30,
                                        core * (1.0 - mix) + mid * mix,
                                        mid * (1.0 - mix) + outer * mix)
        elif kind == SPARK:
            angle = rng.uniform(0.0, math.tau, n)
            radius = 0.20 * np.sqrt(rng.random(n))
            self.positions[idx, 0] = origin[0] + radius * np.cos(angle)
            self.positions[idx, 1] = origin[1] + rng.uniform(0.15, 0.45, n)
            self.positions[idx, 2] = origin[2] + radius * np.sin(angle)
            self.velocities[idx, 0] = rng.uniform(-1.15, 1.15, n) + wind[0] * 0.45
            self.velocities[idx, 1] = rng.uniform(1.7, 3.4, n)
            self.velocities[idx, 2] = rng.uniform(-1.15, 1.15, n) + wind[2] * 0.45
            self.ages[idx] = 0.0
            self.lifetimes[idx] = rng.uniform(*c.spark_life, n)
            self.sizes[idx] = rng.uniform(0.035, 0.075, n)
            self.colors[idx] = np.asarray(Palette.EMBER, dtype=np.float64) * rng.uniform(0.85, 1.0, (n, 1))
        else:
            angle = rng.uniform(0.0, math.tau, n)
            radius = 0.26 * np.sqrt(rng.random(n))
            self.positions[idx, 0] = origin[0] + radius * np.cos(angle)
            self.positions[idx, 1] = origin[1] + rng.uniform(0.25, 0.8, n)
            self.positions[idx, 2] = origin[2] + radius * np.sin(angle)
            self.velocities[idx, 0] = rng.uniform(-0.25, 0.25, n) + wind[0] * 0.55
            self.velocities[idx, 1] = rng.uniform(0.25, 0.85, n)
            self.velocities[idx, 2] = rng.uniform(-0.25, 0.25, n) + wind[2] * 0.55
            self.ages[idx] = 0.0
            self.lifetimes[idx] = rng.uniform(*c.ember_life, n)
            self.sizes[idx] = rng.uniform(0.045, 0.090, n)
            self.colors[idx] = np.clip(
                np.asarray(Palette.FIRE_MID, dtype=np.float64) * 1.05, 0.0, 255.0)
        self.kinds[idx] = kind
        self.accelerations[idx] = 0.0
        self.phases[idx] = rng.uniform(0.0, math.tau, n)
        self.alive[idx] = True

    def emit(self, origin, wind, rates: tuple[float, float, float] | None = None) -> None:
        """Emit according to particles/second rates scaled by the current dt."""
        c = self.config
        rate_flame, rate_spark, rate_ember = rates if rates else (
            c.flame_rate, c.spark_rate, c.ember_rate)
        origin_arr = np.asarray(origin, dtype=np.float64)
        wind_arr = np.asarray(wind, dtype=np.float64)
        for kind, rate in ((FLAME, rate_flame), (SPARK, rate_spark), (EMBER, rate_ember)):
            self._emit_accum[kind] += max(rate, 0.0) * self._last_dt
            count = int(self._emit_accum[kind])
            if count > 0:
                self._emit_accum[kind] -= count
                self._spawn(kind, min(count, self.capacity), origin_arr, wind_arr)

    # ----------------------------------------------------------------- update
    def update(self, dt: float, origin, wind, time: float,
               rates: tuple[float, float, float] | None = None) -> None:
        if dt <= 0.0:
            return
        self._last_dt = min(dt, 1.0 / 20.0)
        dt = self._last_dt
        self.time += dt
        self.emit(origin, wind, rates=rates)
        alive = self.alive
        if not np.any(alive):
            self._active_count = 0
            return

        idx = np.nonzero(alive)[0]
        pos = self.positions[idx]
        vel = self.velocities[idx]
        acc = np.zeros_like(pos)
        kind = self.kinds[idx]
        phase = self.phases[idx]
        t = self.ages[idx]

        flame = kind == FLAME
        spark = kind == SPARK
        ember = kind == EMBER

        # buoyancy + flicker for flames
        if np.any(flame):
            acc[flame, 1] += 3.1 + 0.9 * np.sin(time * 7.0 + phase[flame])
            acc[flame, 0] += 1.35 * np.sin(time * 5.1 + phase[flame] * 1.7)
            acc[flame, 2] += 1.35 * np.cos(time * 4.7 + phase[flame] * 1.3)

        if np.any(spark):
            acc[spark, 1] += -4.4
        if np.any(ember):
            acc[ember, 1] += 0.42 + 0.25 * np.sin(time * 1.9 + phase[ember])

        # wind drag: relative velocity toward the fluid's wind
        wind_arr = np.asarray(wind, dtype=np.float64)
        drag_strength = np.zeros(len(idx), dtype=np.float64)
        drag_strength[flame] = 0.9
        drag_strength[spark] = 0.45
        drag_strength[ember] = 1.35
        acc += (wind_arr[None, :] - vel) * drag_strength[:, None]

        # stochastic side-to-side shimmer (deterministic given the seed)
        acc[:, 0] += 0.55 * np.sin(time * 3.3 + phase * 2.1)
        acc[:, 2] += 0.55 * np.cos(time * 2.9 + phase * 1.6)

        self.accelerations[idx] = acc
        vel += acc * dt
        damping = np.where(flame, 1.55, np.where(spark, 0.25, 0.95))
        vel *= np.exp(-damping * dt)[:, None]
        pos += vel * dt
        self.positions[idx] = pos
        self.velocities[idx] = vel
        self.ages[idx] += dt
        self.alive[idx] = self.ages[idx] < self.lifetimes[idx]
        self._active_count = int(np.count_nonzero(self.alive))

    def active_indices(self) -> np.ndarray:
        return np.nonzero(self.alive)[0]

    def reset(self) -> None:
        self.clear()
        self.time = 0.0
        self.cursor = 0
        self._emit_accum = {FLAME: 0.0, SPARK: 0.0, EMBER: 0.0}
