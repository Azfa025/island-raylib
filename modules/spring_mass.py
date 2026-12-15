"""Spring-mass flexible palm fronds.

Each frond is a chain of point masses:

    root (fixed) -- m1 -- m2 -- ... -- mN

* structural springs connect consecutive masses,
* weaker bending springs connect i and i+2 (resists folding and preserves the
  initial arc of the frond),
* velocities are damped,
* gravity, aerodynamic drag and turbulent wind act on every mass.

Integration is semi-implicit (symplectic) Euler with configurable substeps.
With the defaults (k = 210, m = 0.28, h = 1/240 s) the highest natural frequency
is comfortably inside the stability limit of explicit integration.  A safety
clamp on velocity and displacement protects against pathological dt values.

The wind callback returns a world-space wind vector for a position, which lets
the fluid module drive the fronds without either module importing the other.
"""
from __future__ import annotations

import math

import numpy as np

from config import SpringConfig
from core.mathx import normalize


def _initial_chain(root: np.ndarray, outward: np.ndarray, segments: int,
                   segment_length: float, upward: float, droop: float) -> np.ndarray:
    positions = np.zeros((segments + 1, 3), dtype=np.float64)
    positions[0] = root
    direction = normalize(np.asarray(outward, dtype=np.float64) + np.array([0.0, upward, 0.0]))
    for i in range(1, segments + 1):
        positions[i] = positions[i - 1] + direction * segment_length
        direction = normalize(direction + np.array([0.0, -droop, 0.0]), fallback=direction)
    return positions


class SpringLeaf:
    """One flexible frond (a connected spring-mass chain)."""

    def __init__(self, root, outward, length: float, params: SpringConfig,
                 seed: int = 0, upward: float = 0.72, droop: float = 0.24) -> None:
        self.params = params
        self.root = np.asarray(root, dtype=np.float64)
        self.length = float(length)
        self.segments = int(params.segments)
        self.segment_length = self.length / self.segments
        self.positions = _initial_chain(self.root, np.asarray(outward, dtype=np.float64),
                                        self.segments, self.segment_length,
                                        upward, droop)
        self.rest_positions = self.positions.copy()
        self.velocities = np.zeros_like(self.positions)
        self.rest_lengths = np.full(self.segments, self.segment_length)
        self.bend_rest = np.linalg.norm(
            self.rest_positions[2:] - self.rest_positions[:-2], axis=1)
        self._rng = np.random.default_rng(seed)
        self._phase = self._rng.uniform(0.0, math.tau, size=self.segments + 1)
        self._area = 1.0 - 0.42 * np.arange(self.segments + 1) / max(self.segments, 1)
        self._area[0] = 0.0
        self._area_col = self._area[:, None]
        self._root_target = self.root + (self.rest_positions[1] - self.root)
        self._turbulence = np.zeros_like(self.positions)
        self.time = 0.0
        self.max_displacement = 0.0
        self.max_speed = 0.0

    # ------------------------------------------------------------------ forces
    def _accumulate_forces(self, wind_vectors: np.ndarray,
                           turbulence: np.ndarray) -> np.ndarray:
        pos = self.positions
        vel = self.velocities
        force = np.zeros_like(pos)
        p = self.params

        # gravity
        force[1:, 1] += p.gravity

        # torsional attachment spring: keeps the frond's initial arch instead
        # of letting it swing freely down around the crown.
        force[1] += p.root_stiffness * (self._root_target - pos[1])

        # structural springs
        delta = pos[1:] - pos[:-1]
        dist = np.sqrt(np.einsum("ij,ij->i", delta, delta))
        safe = np.maximum(dist, 1e-9)
        stretch = dist - self.rest_lengths
        f_struct = (p.stiffness * stretch / safe)[:, None] * delta
        # A stretched spring pulls each mass *toward* the other one.
        force[1:] -= f_struct
        force[:-1] += f_struct

        # bending springs (i to i+2)
        if self.segments >= 2:
            delta_b = pos[2:] - pos[:-2]
            dist_b = np.sqrt(np.einsum("ij,ij->i", delta_b, delta_b))
            safe_b = np.maximum(dist_b, 1e-9)
            f_bend = (p.bend_stiffness * (dist_b - self.bend_rest) / safe_b)[:, None] * delta_b
            force[2:] -= f_bend
            force[:-2] += f_bend

        # wind, drag and turbulence on the free masses
        rel = wind_vectors[1:] - vel[1:]
        force[1:] += self._area_col[1:] * (p.wind_gain * rel
                                           + p.turbulence * turbulence[1:])

        # viscous damping
        force[1:] -= p.damping * vel[1:]
        return force

    # ------------------------------------------------------------------- step
    def update(self, dt: float, wind_fn, time: float) -> None:
        if dt <= 0.0:
            return
        p = self.params
        # Sample the (expensive) external wind field once per frame; it changes
        # slowly compared with the stiff spring substeps.
        wind_vectors = np.empty_like(self.positions)
        wind_vectors[0] = 0.0
        for i in range(1, self.segments + 1):
            wind_vectors[i] = np.asarray(wind_fn(self.positions[i]), dtype=np.float64)

        phase = self._phase
        turbulence = self._turbulence
        turbulence[:, 0] = np.sin(time * 2.7 + phase * 1.7)
        turbulence[:, 1] = 0.55 * np.sin(time * 3.9 + phase * 2.3)
        turbulence[:, 2] = np.cos(time * 2.2 + phase)

        substeps = max(1, int(p.substeps))
        h = dt / substeps
        for _ in range(substeps):
            self.time += h
            force = self._accumulate_forces(wind_vectors, turbulence)
            self.velocities[1:] += force[1:] * h
            speeds = np.sqrt(np.einsum("ij,ij->i", self.velocities[1:], self.velocities[1:]))
            too_fast = speeds > p.max_velocity
            if np.any(too_fast):
                scale = p.max_velocity / np.maximum(speeds[too_fast], 1e-9)
                self.velocities[1:][too_fast] *= scale[:, None]
            self.positions[1:] += self.velocities[1:] * h
            # the root is pinned to the crown
            self.positions[0] = self.root
            self.velocities[0] = 0.0

        delta = self.positions[1:] - self.rest_positions[1:]
        displacement = np.sqrt(np.einsum("ij,ij->i", delta, delta))
        self.max_displacement = float(np.max(displacement)) if displacement.size else 0.0
        speeds = np.sqrt(np.einsum("ij,ij->i", self.velocities[1:], self.velocities[1:]))
        self.max_speed = float(np.max(speeds)) if speeds.size else 0.0


class PalmLeafSystem:
    """A crown of fronds simulated together with the same spring-mass model.

    The equations are those of :class:`SpringLeaf` plus a weak "shape memory"
    spring that pulls every mass back to the grown arch, so wind bends the crown
    without sweeping it to one side.  The state is stored as ``(fronds, nodes, 3)``
    arrays and every force is evaluated across all fronds at once; the
    single-chain class above remains the readable reference implementation.

    Frond 0 is the youngest (short, upright, in the centre) and the last one is
    the oldest (long and hanging), like a real coconut crown.
    """

    GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))

    def __init__(self, crown, params: SpringConfig, count: int = 8,
                 seed: int = 1234) -> None:
        self.crown = np.asarray(crown, dtype=np.float64)
        self.params = params
        self.count = int(count)
        self.segments = int(params.segments)
        node_count = self.segments + 1
        rng = np.random.default_rng(seed)

        self.ages = np.linspace(0.0, 1.0, self.count)
        self.roots = np.empty((self.count, 3), dtype=np.float64)
        self.sides = np.empty((self.count, 3), dtype=np.float64)   # frond's left/right
        self.positions = np.empty((self.count, node_count, 3), dtype=np.float64)
        self.rest_positions = np.empty_like(self.positions)
        self.velocities = np.zeros_like(self.positions)
        self.rest_lengths = np.empty((self.count, self.segments), dtype=np.float64)
        self.bend_rest = np.empty((self.count, self.segments - 1), dtype=np.float64)
        self.phase = rng.uniform(0.0, math.tau, size=(self.count, node_count))

        for i in range(self.count):
            age = i / max(self.count - 1, 1)
            azimuth = i * self.GOLDEN_ANGLE + rng.uniform(-0.12, 0.12)
            outward = np.array([math.cos(azimuth), 0.0, math.sin(azimuth)])
            root = self.crown + outward * 0.16 + np.array([0.0, 0.16 - 0.26 * age, 0.0])
            length = (2.5 + 1.3 * math.sqrt(age)) * rng.uniform(0.94, 1.06)
            segment_length = length / self.segments
            chain = _initial_chain(root, outward, self.segments, segment_length,
                                   upward=1.9 - 2.1 * age, droop=0.30 - 0.08 * age)
            self.sides[i] = np.cross(outward, (0.0, 1.0, 0.0))
            self.roots[i] = root
            self.positions[i] = chain
            self.rest_positions[i] = chain
            self.rest_lengths[i] = segment_length
            self.bend_rest[i] = np.linalg.norm(chain[2:] - chain[:-2], axis=1)

        self.area = 1.0 - 0.42 * np.arange(node_count) / max(self.segments, 1)
        self.area[0] = 0.0
        self.area_col = self.area[None, :, None]
        self.set_params(params)
        self._turbulence = np.zeros_like(self.positions)
        self._displacement = 0.0

    def set_params(self, params: SpringConfig) -> None:
        """Swap the spring constants while running (the user's stiffness keys)."""
        self.params = params
        node_count = self.segments + 1
        # shape memory is strongest at the stem and weakest at the tip
        self.shape_gain = (params.shape_stiffness
                           * (1.0 - 0.75 * np.arange(1, node_count) / self.segments))[None, :, None]

    # ------------------------------------------------------------------- update
    def update(self, dt: float, wind_fn, time: float, offset=(0.0, 0.0, 0.0)) -> None:
        """Advance all fronds.

        ``wind_fn`` maps an ``(..., 3)`` array of positions to wind vectors and
        ``offset`` is how far the swaying trunk has carried the crown.
        """
        if dt <= 0.0:
            return
        p = self.params
        wind = wind_fn(self.positions)
        target = self.rest_positions + np.asarray(offset, dtype=np.float64)

        phase = self.phase
        turb = self._turbulence
        turb[:, :, 0] = np.sin(time * 2.7 + phase * 1.7)
        turb[:, :, 1] = 0.55 * np.sin(time * 3.9 + phase * 2.3)
        turb[:, :, 2] = np.cos(time * 2.2 + phase)

        substeps = max(1, int(p.substeps))
        h = dt / substeps
        for _ in range(substeps):
            force = np.zeros_like(self.positions)
            force[:, 1:, 1] += p.gravity
            force[:, 1] += p.root_stiffness * (target[:, 1] - self.positions[:, 1])
            force[:, 1:] += self.shape_gain * (target[:, 1:] - self.positions[:, 1:])

            delta = self.positions[:, 1:] - self.positions[:, :-1]
            dist = np.sqrt(np.einsum("lij,lij->li", delta, delta))
            safe = np.maximum(dist, 1e-9)
            f_struct = (p.stiffness * (dist - self.rest_lengths) / safe)[:, :, None] * delta
            force[:, 1:] -= f_struct
            force[:, :-1] += f_struct

            delta_b = self.positions[:, 2:] - self.positions[:, :-2]
            dist_b = np.sqrt(np.einsum("lij,lij->li", delta_b, delta_b))
            safe_b = np.maximum(dist_b, 1e-9)
            f_bend = (p.bend_stiffness * (dist_b - self.bend_rest) / safe_b)[:, :, None] * delta_b
            force[:, 2:] -= f_bend
            force[:, :-2] += f_bend

            rel = wind[:, 1:] - self.velocities[:, 1:]
            force[:, 1:] += self.area_col[:, 1:] * (
                p.wind_gain * rel + p.turbulence * turb[:, 1:])
            force[:, 1:] -= p.damping * self.velocities[:, 1:]

            self.velocities[:, 1:] += force[:, 1:] * h
            speeds = np.sqrt(np.einsum("lij,lij->li", self.velocities[:, 1:],
                                       self.velocities[:, 1:]))
            too_fast = speeds > p.max_velocity
            if np.any(too_fast):
                scale = (p.max_velocity / np.maximum(speeds[too_fast], 1e-9))[:, None]
                vel = self.velocities[:, 1:]
                vel[too_fast] *= scale
            self.positions[:, 1:] += self.velocities[:, 1:] * h
            self.positions[:, 0] = target[:, 0]
            self.velocities[:, 0] = 0.0

        delta = self.positions[:, 1:] - target[:, 1:]
        self._displacement = float(np.max(np.sqrt(np.einsum("lij,lij->li", delta, delta))))

    def apply_impulse(self, velocity) -> None:
        """Kick every free mass with a velocity (the user's "gust" key).

        The kick grows from the stem to the tip, like a push on the leaf
        blades.  Nothing else is touched: the springs pull each frond back to
        its arch and the damping lets the oscillation die out, so the key shows
        the spring-mass response directly.
        """
        kick = np.asarray(velocity, dtype=np.float64)
        weight = (np.arange(1, self.segments + 1, dtype=np.float64) / self.segments)
        self.velocities[:, 1:] += weight[None, :, None] * kick

    @property
    def max_displacement(self) -> float:
        return self._displacement

    def all_positions(self) -> np.ndarray:
        return self.positions

