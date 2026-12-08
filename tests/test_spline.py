import math
import unittest

import numpy as np

from modules.spline import CatmullRomPath


class SplineTests(unittest.TestCase):
    def setUp(self):
        angles = np.linspace(0.0, math.tau, 9, endpoint=False)
        self.points = np.column_stack((
            11.0 * np.cos(angles),
            np.full(9, 0.25),
            11.0 * np.sin(angles),
        ))
        self.path = CatmullRomPath(self.points, closed=True, samples_per_segment=64)

    def test_interpolates_control_points(self):
        for i in range(len(self.points)):
            distance = float(self.path.arc[i * self.path.samples_per_segment])
            position, _, _ = self.path.evaluate_distance(distance)
            self.assertLess(np.linalg.norm(position - self.points[i]), 1e-9)

    def test_closed_position_continuity(self):
        start, _ = self.path.evaluate(0.0)
        end, _ = self.path.evaluate(1.0)
        self.assertLess(np.linalg.norm(start - end), 1e-9)

    def test_c1_tangent_continuity_at_knots(self):
        samples = self.path.samples_per_segment
        for i in range(1, len(self.points)):
            distance = float(self.path.arc[i * samples])
            eps = 1e-4
            _, t_before, _ = self.path.evaluate_distance(distance - eps)
            _, t_after, _ = self.path.evaluate_distance(distance + eps)
            self.assertGreater(float(np.dot(t_before, t_after)), 0.9999,
                               msg=f"tangent jump at knot {i}")

    def test_tangent_matches_finite_difference(self):
        self.assertLess(self.path.tangent_error(), 0.02)

    def test_approximately_constant_speed(self):
        steps = 800
        distances = np.linspace(0.0, self.path.length, steps + 1)
        positions = np.stack([self.path.evaluate_distance(d)[0] for d in distances])
        chords = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        expected = self.path.length / steps
        variation = np.max(np.abs(chords - expected)) / expected
        self.assertLess(variation, 0.01)

    def test_open_path(self):
        path = CatmullRomPath(self.points[:4], closed=False, samples_per_segment=32)
        start, _ = path.evaluate(0.0)
        end, _ = path.evaluate(1.0)
        self.assertLess(np.linalg.norm(start - self.points[0]), 1e-9)
        self.assertLess(np.linalg.norm(end - self.points[3]), 1e-9)
        self.assertFalse(np.isnan(path.length))
        self.assertGreater(path.length, 0.0)


if __name__ == "__main__":
    unittest.main()
