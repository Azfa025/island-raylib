"""2-D Eulerian fluid on a regular grid: campfire smoke and the wind field.

Implements the classic Stable Fluids pipeline (Stam, 1999):

    add forces -> advect velocity -> diffuse velocity -> pressure projection
              -> advect density -> diffuse density -> dissipate -> inject

The grid is a vertical slice through the campfire (x = horizontal, y = upward).
It is both *rendered* as the smoke plume and *sampled* as a wind field by the
palm spring-mass system and the boids, so the interaction is a real change in
simulation state rather than a visual trick.

Velocity is stored in world units (m/s); the grid spacing is used when tracing
characteristics, which makes the field directly usable by other modules.
"""
from __future__ import annotations

import math
import time as _time

import numpy as np

from config import FluidConfig
from core.mathx import bilinear_sample


class FluidGrid:
    def __init__(self, config: FluidConfig, fire_position, seed: int = 5) -> None:
        self.config = config
        self.nx = int(config.nx)
        self.ny = int(config.ny)
        self.width = float(config.width)
        self.height = float(config.height)
        self.dx = self.width / max(self.nx - 1, 1)
        self.dy = self.height / max(self.ny - 1, 1)
        self.fire = np.asarray(fire_position, dtype=np.float64)
        self.origin_x = float(self.fire[0] - self.width * 0.5)
        self.origin_y = float(self.fire[1])
        self.source_strength = 1.0   # set by the simulation from the size of the fire
        self.rng = np.random.default_rng(seed)

        self.u = np.full((self.ny, self.nx), config.ambient_wind, dtype=np.float64)
        self.v = np.zeros((self.ny, self.nx), dtype=np.float64)
        self.density = np.zeros((self.ny, self.nx), dtype=np.float64)
        self.pressure = np.zeros((self.ny, self.nx), dtype=np.float64)

        self._xs = np.arange(self.nx, dtype=np.float64)[None, :]
        self._ys = np.arange(self.ny, dtype=np.float64)[:, None]
        self._x_grid = np.broadcast_to(self._xs, (self.ny, self.nx)).astype(np.float64)
        self._y_grid = np.broadcast_to(self._ys, (self.ny, self.nx)).astype(np.float64)
        self._yy = np.arange(self.ny, dtype=np.float64)[:, None]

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
        x = self._x_grid - u * (dt / self.dx)
        y = self._y_grid - v * (dt / self.dy)
        return bilinear_sample(field, x, y)

    def _diffuse(self, field: np.ndarray, coefficient: float, dt: float,
                 iterations: int) -> np.ndarray:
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
            result[0, :] = result[1, :]
            result[-1, :] = result[-2, :]
            result[:, 0] = result[:, 1]
            result[:, -1] = result[:, -2]
        return result

    def _add_forces(self, dt: float) -> None:
        target = self.config.ambient_wind + self.config.gust * np.sin(
            self.time * 0.73 + self._yy * 0.24)
        blend = 1.0 - math.exp(-1.15 * dt)
        self.u += (target - self.u) * blend
        # hot smoke is buoyant
        self.v += self.density * self.config.buoyancy * dt
        # a gentle sinusoidal swirl keeps the plume from being perfectly symmetric
        self.u += 0.10 * np.sin(self._y_grid * 1.4 - self.time * 1.9) * dt * self.density

    def _inject(self, dt: float) -> None:
        c = self.config
        cx = (self.nx - 1) * 0.5
        cy = 0.045 * (self.ny - 1)
        sx = max(c.injection_radius / max(self.dx, 1e-6), 0.9)
        sy = max(0.36 / max(self.dy, 1e-6), 0.9)
        g = np.exp(-((self._xs - cx) ** 2) / (2.0 * sx * sx)
                   - ((self._yy - cy) ** 2) / (2.0 * sy * sy))
        # source_strength (0..~1.25) is the size of the fire: no fire, no new smoke
        s = self.source_strength
        self.density += c.injection_rate * s * dt * g
        self.density *= (1.0 - 0.15 * dt)
        self.v += 1.35 * s * dt * g
        self.u += (c.ambient_wind - self.u) * 0.35 * dt * g
        self.density = np.clip(self.density, 0.0, 4.0)

    # ------------------------------------------------------------------- step
    def _step(self, dt: float) -> None:
        u0 = self.u.copy()
        v0 = self.v.copy()
        self._add_forces(dt)

        self.u = self._advect(self.u, u0, v0, dt)
        self.v = self._advect(self.v, u0, v0, dt)
        self.u = self._diffuse(self.u, self.config.viscosity, dt,
                               self.config.diffusion_iterations)
        self.v = self._diffuse(self.v, self.config.viscosity, dt,
                               self.config.diffusion_iterations)

        self.divergence_before = self._divergence()
        self._project()
        self.divergence_after = self._divergence()

        self.density = self._advect(self.density, self.u, self.v, dt)
        self.density = self._diffuse(self.density, self.config.density_diffusion,
                                     dt, self.config.diffusion_iterations)
        self.density *= math.exp(-self.config.density_dissipation * dt)
        self.u *= math.exp(-self.config.velocity_dissipation * dt)
        self.v *= math.exp(-self.config.velocity_dissipation * dt)
        self._inject(dt)

        # keep the simulation bounded even after a long stall
        np.clip(self.u, -6.0, 6.0, out=self.u)
        np.clip(self.v, -6.0, 6.0, out=self.v)
        np.nan_to_num(self.u, copy=False)
        np.nan_to_num(self.v, copy=False)
        np.nan_to_num(self.density, copy=False)

        # open density boundaries: smoke leaves the domain instead of piling up
        self.density[:, 0] = 0.0
        self.density[:, -1] = 0.0
        self.density[-1, :] = 0.0
        self.u[:, 0] = self.u[:, 1]
        self.u[:, -1] = self.config.ambient_wind
        self.v[0, :] = np.maximum(self.v[0, :], 0.0)

    def _divergence(self) -> float:
        div = ((self.u[1:-1, 2:] - self.u[1:-1, :-2]) / (2.0 * self.dx)
               + (self.v[2:, 1:-1] - self.v[:-2, 1:-1]) / (2.0 * self.dy))
        return float(np.mean(np.abs(div)))

    def _project(self) -> None:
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
            # open top / sides: pressure is free to radiate the plume outward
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
        dt = min(max(dt, 0.0), 0.10)
        if dt <= 0.0:
            return
        start = _time.perf_counter()
        substeps = max(1, int(math.ceil(dt / (1.0 / 60.0))))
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
        gx = (0.0 if u_frac < 0.0 else (1.0 if u_frac > 1.0 else u_frac)) * (self.nx - 1)
        gy = (0.0 if v_frac < 0.0 else (1.0 if v_frac > 1.0 else v_frac)) * (self.ny - 1)
        return (self._bilinear_scalar(self.u, gx, gy),
                self._bilinear_scalar(self.v, gx, gy))

    def density_at_uv(self, u_frac: float, v_frac: float) -> float:
        gx = (0.0 if u_frac < 0.0 else (1.0 if u_frac > 1.0 else u_frac)) * (self.nx - 1)
        gy = (0.0 if v_frac < 0.0 else (1.0 if v_frac > 1.0 else v_frac)) * (self.ny - 1)
        return self._bilinear_scalar(self.density, gx, gy)

    def density_at_many_uv(self, u_frac, v_frac) -> np.ndarray:
        u_arr = np.clip(np.asarray(u_frac, dtype=np.float64), 0.0, 1.0)
        v_arr = np.clip(np.asarray(v_frac, dtype=np.float64), 0.0, 1.0)
        return bilinear_sample(self.density, u_arr * (self.nx - 1),
                               v_arr * (self.ny - 1))

    def wind_at(self, world_x: float, world_y: float) -> np.ndarray:
        """3-D wind vector (m/s) sampled from the 2-D vertical fluid slice."""
        u_frac = (world_x - self.origin_x) / self.width
        v_frac = (world_y - self.origin_y) / self.height
        vx, vy = self.velocity_at_uv(u_frac, v_frac)
        # small out-of-plane breeze, phased with the plume; not part of the 2-D
        # solve, but keeps the 3-D leaves and birds from moving in a plane.
        wz = 0.16 * math.sin(1.3 * world_x + 0.7 * world_y - self.time * 0.9)
        return np.array([vx, vy, wz], dtype=np.float64)

    def wind_at_many(self, x, y, z=None) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        u_frac = np.clip((x_arr - self.origin_x) / self.width, 0.0, 1.0)
        v_frac = np.clip((y_arr - self.origin_y) / self.height, 0.0, 1.0)
        gx = u_frac * (self.nx - 1)
        gy = v_frac * (self.ny - 1)
        vx = bilinear_sample(self.u, gx, gy)
        vy = bilinear_sample(self.v, gx, gy)
        wz = 0.16 * np.sin(1.3 * x_arr + 0.7 * y_arr - self.time * 0.9)
        return np.stack((vx, vy, wz), axis=-1)

    def reset(self) -> None:
        self.__init__(self.config, self.fire)
