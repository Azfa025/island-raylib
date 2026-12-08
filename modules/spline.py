"""Catmull-Rom spline with an arc-length lookup table.

The ship is not moved by a normalised spline parameter (which would speed up in
long segments and crawl in short ones).  We pre-sample the curve, integrate the
sample-to-sample distances into a cumulative arc-length table, and look up a
distance travelled.  The result is approximately constant world-space speed.

Reference: Parent, *Computer Animation Algorithms and Techniques*, ch. 2
(curve interpolation); course material Pertemuan 7 (Catmull-Rom).
"""
from __future__ import annotations

import numpy as np

from core.mathx import catmull_rom_point, catmull_rom_tangent, normalize


class CatmullRomPath:
    """A closed (or open) Catmull-Rom curve with arc-length reparameterisation."""

    def __init__(self, control_points, *, closed: bool = True,
                 samples_per_segment: int = 48) -> None:
        points = np.asarray(control_points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("control_points must be an (N, 3) array")
        if len(points) < 2:
            raise ValueError("need at least two control points")
        self.control_points = points
        self.closed = bool(closed)
        self.samples_per_segment = max(4, int(samples_per_segment))
        self._build()

    # ------------------------------------------------------------------ build
    def _segment_control(self, segment: int) -> tuple[np.ndarray, np.ndarray,
                                                      np.ndarray, np.ndarray]:
        n = len(self.control_points)
        if self.closed:
            p0 = self.control_points[(segment - 1) % n]
            p1 = self.control_points[segment % n]
            p2 = self.control_points[(segment + 1) % n]
            p3 = self.control_points[(segment + 2) % n]
        else:
            p0 = self.control_points[max(segment - 1, 0)]
            p1 = self.control_points[segment]
            p2 = self.control_points[min(segment + 1, n - 1)]
            p3 = self.control_points[min(segment + 2, n - 1)]
        return p0, p1, p2, p3

    def _build(self) -> None:
        n = len(self.control_points)
        segment_count = n if self.closed else n - 1
        samples = []
        tangents = []
        segment_ids = []
        params = []
        s = self.samples_per_segment
        for seg in range(segment_count):
            p0, p1, p2, p3 = self._segment_control(seg)
            for k in range(s):
                t = k / s
                samples.append(catmull_rom_point(p0, p1, p2, p3, t))
                tangents.append(normalize(catmull_rom_tangent(p0, p1, p2, p3, t),
                                          fallback=(p2 - p1)))
                segment_ids.append(seg)
                params.append(t)
        if not self.closed:
            p0, p1, p2, p3 = self._segment_control(segment_count - 1)
            samples.append(catmull_rom_point(p0, p1, p2, p3, 1.0))
            tangents.append(normalize(catmull_rom_tangent(p0, p1, p2, p3, 1.0),
                                      fallback=(p2 - p1)))
            segment_ids.append(segment_count - 1)
            params.append(1.0)

        self.samples = np.asarray(samples, dtype=np.float64)
        self.tangents = np.asarray(tangents, dtype=np.float64)
        self.segment_ids = np.asarray(segment_ids, dtype=np.int32)
        self.params = np.asarray(params, dtype=np.float64)

        m = len(self.samples)
        step = np.linalg.norm(np.diff(self.samples, axis=0), axis=1)
        if self.closed:
            step = np.append(step, np.linalg.norm(self.samples[0] - self.samples[-1]))
        arc = np.concatenate(([0.0], np.cumsum(step)))
        self.arc = arc
        self.length = float(arc[-1])
        self._segment_count = segment_count

    # --------------------------------------------------------------- queries
    def _sample_index(self, distance: float) -> tuple[int, float, int]:
        """Return (index, local blend, next index) for a distance along the curve."""
        m = len(self.samples)
        d = distance % self.length if self.closed else min(max(distance, 0.0), self.length)
        idx = int(np.searchsorted(self.arc, d, side="right") - 1)
        idx = min(max(idx, 0), m - 1)
        if not self.closed and idx >= m - 1:
            return m - 1, 0.0, m - 1
        nxt = (idx + 1) % m if self.closed else idx + 1
        span = self.arc[idx + 1] - self.arc[idx]
        f = 0.0 if span < 1e-12 else (d - self.arc[idx]) / span
        return idx, float(min(max(f, 0.0), 1.0)), nxt

    def evaluate_distance(self, distance: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Position, unit tangent and normalised progress for a travelled distance."""
        if self.length < 1e-9:
            return self.samples[0].copy(), self.tangents[0].copy(), 0.0
        d = distance % self.length if self.closed else min(max(distance, 0.0), self.length)
        idx, f, nxt = self._sample_index(d)
        position = self.samples[idx] * (1.0 - f) + self.samples[nxt] * f
        tangent = self.tangents[idx] * (1.0 - f) + self.tangents[nxt] * f
        tangent = normalize(tangent, fallback=self.tangents[idx])
        progress = d / self.length
        return position, tangent, progress

    def evaluate(self, progress: float) -> tuple[np.ndarray, np.ndarray]:
        """Position and tangent at normalised progress in [0, 1]."""
        if self.closed:
            distance = (progress % 1.0) * self.length
        else:
            distance = min(max(float(progress), 0.0), 1.0) * self.length
        position, tangent, _ = self.evaluate_distance(distance)
        return position, tangent

    def point_at(self, progress: float) -> np.ndarray:
        return self.evaluate(progress)[0]

    def tangent_at(self, progress: float) -> np.ndarray:
        return self.evaluate(progress)[1]

    # -------------------------------------------------------------------- test
    def tangent_error(self) -> float:
        """Max finite-difference vs analytic tangent angle (radians), for tests."""
        eps = self.length * 1e-5
        worst = 0.0
        for d in np.linspace(0.0, self.length, 97):
            _, analytic, _ = self.evaluate_distance(d)
            if self.closed:
                p_fwd, _, _ = self.evaluate_distance(d + eps)
                p_back, _, _ = self.evaluate_distance(d - eps)
            else:
                p_fwd, _, _ = self.evaluate_distance(min(d + eps, self.length))
                p_back, _, _ = self.evaluate_distance(max(d - eps, 0.0))
            numeric = normalize(p_fwd - p_back, fallback=analytic)
            dot = float(np.clip(np.dot(analytic, numeric), -1.0, 1.0))
            worst = max(worst, float(np.arccos(dot)))
        return worst
