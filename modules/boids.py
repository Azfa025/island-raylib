"""Reynolds boids: separation, alignment, cohesion and obstacle avoidance.

Neighbour queries use an O(n^2) pairwise difference matrix (n is small, 26),
which is faster in NumPy than Python neighbourhood loops and keeps the steering
maths transparent.  Steering accelerations are clamped to a maximum force and
the resulting velocity is clamped to [min_speed, max_speed].

External influences:
* a wind callback (usually the fluid velocity field),
* a moving ship capsule obstacle,
* a static palm-crown sphere,
* soft radial / altitude bounds that keep the flock around the island.
"""
from __future__ import annotations

import math

import numpy as np

from config import BoidConfig
from core.mathx import normalize


class Flock:
    def __init__(self, config: BoidConfig, count: int | None = None,
                 seed: int = 99, palm_crown=(0.0, 0.0, 0.0)) -> None:
        self.config = config
        self.count = int(count if count is not None else config.count)
        self.rng = np.random.default_rng(seed)
        n = self.count
        angles = 0.35 + self.rng.normal(0.0, 0.34, n)
        radii = self.rng.uniform(7.6, 9.4, n)
        heights = self.rng.uniform(5.6, 7.2, n)
        self.positions = np.column_stack((
            radii * np.cos(angles),
            heights,
            radii * np.sin(angles),
        ))
        tangent = np.column_stack((-np.sin(angles), np.zeros(n), np.cos(angles)))
        speed = self.rng.uniform(4.2, 5.2, n)
        self.velocities = tangent * speed[:, None]
        self.velocities[:, 1] = self.rng.uniform(-0.2, 0.2, n)
        self.phases = self.rng.uniform(0.0, math.tau, n)
        self.palm_crown = np.asarray(palm_crown, dtype=np.float64)
        self.time = 0.0

        self.average_velocity = np.zeros(3)
        self.average_speed = 0.0
        self.alignment = 0.0
        self.polarization = 0.0
        self.neighbour_count = 0.0
        self.last_acceleration = np.zeros((n, 3))

    # ------------------------------------------------------------------ helpers
    def _avoid_sphere(self, acc: np.ndarray, predicted: np.ndarray,
                      center: np.ndarray, radius: float, strength: float) -> None:
        delta = predicted - center
        dist = np.linalg.norm(delta, axis=1)
        inside = dist < radius
        if np.any(inside):
            direction = delta[inside] / np.maximum(dist[inside, None], 1e-6)
            push = (1.0 - dist[inside] / radius)[:, None] * strength
            acc[inside] += direction * push

    def _avoid_ship(self, acc: np.ndarray, predicted: np.ndarray,
                    ship_position, ship_velocity, radius: float) -> None:
        if ship_position is None:
            return
        base = np.asarray(ship_position, dtype=np.float64)
        axis = np.array([0.0, 3.4, 0.0])
        denom = float(np.dot(axis, axis))
        rel = predicted - base
        t = np.clip((rel @ axis) / denom, 0.0, 1.0)
        closest = base + t[:, None] * axis
        delta = predicted - closest
        dist = np.linalg.norm(delta, axis=1)
        inside = dist < radius
        if np.any(inside):
            direction = delta[inside] / np.maximum(dist[inside, None], 1e-6)
            push = (1.0 - dist[inside] / radius) * self.config.max_force * 2.6
            acc[inside] += direction * push[:, None]
            # bias upward so birds clear the rigging instead of hitting the hull
            acc[inside, 1] += 1.2
        # an anticipatory sideways nudge when the ship is on a collision course
        if ship_velocity is not None and np.any(inside):
            sv = np.asarray(ship_velocity, dtype=np.float64)
            side = np.array([-sv[2], 0.0, sv[0]])
            length = float(np.linalg.norm(side))
            if length > 1e-6:
                side /= length
                acc[inside] += side[None, :] * 1.4

    # ------------------------------------------------------------------- update
    def update(self, dt: float, wind_fn, ship_position=None, ship_velocity=None,
               time: float | None = None) -> None:
        if dt <= 0.0:
            return
        dt = min(dt, 0.05)
        self.time = self.time + dt if time is None else time
        cfg = self.config
        pos = self.positions
        vel = self.velocities
        n = self.count

        rel = pos[None, :, :] - pos[:, None, :]          # neighbour relative to i
        dist = np.linalg.norm(rel, axis=2)
        mask = (dist < cfg.neighbor_radius) & (dist > 1.0e-5)
        counts = np.count_nonzero(mask, axis=1).astype(np.float64)
        safe_counts = np.maximum(counts, 1.0)

        weighted_pos = (pos[None, :, :] * mask[..., None]).sum(axis=1) / safe_counts[:, None]
        weighted_vel = (vel[None, :, :] * mask[..., None]).sum(axis=1) / safe_counts[:, None]

        inv_dist2 = np.where(mask, 1.0 / (dist * dist + 0.08), 0.0)
        separation = -(inv_dist2[..., None] * rel).sum(axis=1)
        separation_mag = np.linalg.norm(separation, axis=1)
        sep_scale = np.minimum(1.0, 5.0 / np.maximum(separation_mag, 1e-9))
        separation *= sep_scale[:, None]

        alignment = weighted_vel - vel
        cohesion = weighted_pos - pos

        # A bird with no neighbours must not interpret the zero-filled averages
        # as a target at the world origin.
        valid = counts > 0.0
        separation[~valid] = 0.0
        alignment[~valid] = 0.0
        cohesion[~valid] = 0.0

        acc = (cfg.separation_weight * separation
               + cfg.alignment_weight * alignment
               + cfg.cohesion_weight * cohesion)

        # a very weak pull toward the flock centroid guarantees that a bird
        # which loses all neighbours eventually rejoins the group
        centroid = pos.mean(axis=0)
        acc += (centroid - pos) * cfg.global_cohesion_weight

        # ------------------------------------------------------ soft world bounds
        radius = np.hypot(pos[:, 0], pos[:, 2])
        r_min, r_max = cfg.bounds_radius
        outward = pos[:, [0, 2]] / np.maximum(radius[:, None], 1e-6)
        near_inner = radius < r_min
        near_outer = radius > r_max
        acc[near_inner, 0] += outward[near_inner, 0] * (r_min - radius[near_inner]) * 6.0
        acc[near_inner, 2] += outward[near_inner, 1] * (r_min - radius[near_inner]) * 6.0
        acc[near_outer, 0] -= outward[near_outer, 0] * (radius[near_outer] - r_max) * 5.0
        acc[near_outer, 2] -= outward[near_outer, 1] * (radius[near_outer] - r_max) * 5.0

        lo, hi = cfg.altitude_band
        below = pos[:, 1] < lo
        above = pos[:, 1] > hi
        acc[below, 1] += (lo - pos[below, 1]) * 6.0
        acc[above, 1] -= (pos[above, 1] - hi) * 5.0

        predicted = pos + vel * 0.85

        # ----------------------------------------------------------- obstacles
        ship_radius = cfg.ship_avoid_radius
        self._avoid_sphere(acc, predicted, self.palm_crown, 2.15, cfg.max_force * 2.2)
        self._avoid_sphere(acc, predicted, np.array([0.0, 1.2, 0.0]),
                           cfg.island_avoid_radius, cfg.max_force * 1.1)
        self._avoid_ship(acc, predicted, ship_position, ship_velocity, ship_radius)

        # ------------------------------------------------------------- wander
        phase = self.phases
        acc[:, 0] += cfg.wander_strength * np.sin(self.time * 1.15 + phase * 2.0)
        acc[:, 1] += 0.45 * cfg.wander_strength * np.cos(self.time * 0.9 + phase * 1.3)
        acc[:, 2] += cfg.wander_strength * np.cos(self.time * 1.27 + phase * 1.7)

        # --------------------------------------------------------------- wind
        wind = np.asarray(wind_fn(pos[:, 0], pos[:, 1], pos[:, 2]), dtype=np.float64)
        if wind.ndim == 1:
            wind = np.broadcast_to(wind, (n, 3))
        acc += (wind - vel) * (cfg.wind_gain * 0.16)

        # ----------------------------------------------------------- integrate
        acc_mag = np.linalg.norm(acc, axis=1)
        limit = np.minimum(1.0, cfg.max_force / np.maximum(acc_mag, 1e-9))
        acc *= limit[:, None]
        vel += acc * dt

        speeds = np.linalg.norm(vel, axis=1)
        slow = speeds < cfg.min_speed
        if np.any(slow):
            vel[slow] *= (cfg.min_speed / np.maximum(speeds[slow, None], 1e-9))
        fast = speeds > cfg.max_speed
        if np.any(fast):
            vel[fast] *= (cfg.max_speed / np.maximum(speeds[fast, None], 1e-9))

        pos += vel * dt
        self.last_acceleration = acc

        # -------------------------------------------------------------- metrics
        self.average_velocity = vel.mean(axis=0)
        self.average_speed = float(np.linalg.norm(vel, axis=1).mean())
        unit = vel / np.maximum(np.linalg.norm(vel, axis=1, keepdims=True), 1e-9)
        self.polarization = float(np.linalg.norm(unit.mean(axis=0)))
        if np.linalg.norm(self.average_velocity) > 1e-6:
            avg_dir = normalize(self.average_velocity)
            dots = unit @ avg_dir
            self.alignment = float(np.mean(dots))
        else:
            self.alignment = 0.0
        self.neighbour_count = float(counts.mean())

    # ------------------------------------------------------------------- tests
    def nearest_neighbour_distance(self) -> float:
        delta = self.positions[None, :, :] - self.positions[:, None, :]
        dist = np.linalg.norm(delta, axis=2)
        np.fill_diagonal(dist, np.inf)
        return float(dist.min())

    def reset(self) -> None:
        self.__init__(self.config, self.count, seed=99, palm_crown=self.palm_crown)
