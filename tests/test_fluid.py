import unittest

import numpy as np

from config import FluidConfig
from modules.fluid import FluidGrid


class FluidTests(unittest.TestCase):
    def setUp(self):
        self.grid = FluidGrid(FluidConfig(), fire_position=(2.55, 1.0, 1.95))

    def test_injection_creates_smoke(self):
        for _ in range(60):
            self.grid.step(1.0 / 60.0)
        self.assertGreater(self.grid.max_density, 0.05)
        self.assertGreater(float(self.grid.density.sum()), 0.0)

    def test_smoke_rises(self):
        for _ in range(240):
            self.grid.step(1.0 / 60.0)
        profile = self.grid.density.sum(axis=1)
        rows = np.arange(self.grid.ny)
        centroid = float((profile * rows).sum() / max(profile.sum(), 1e-9))
        self.assertGreater(centroid, self.grid.ny * 0.18)
        self.assertGreater(self.grid.density[2 * self.grid.ny // 3:].sum(), 0.01)
        self.assertGreater(self.grid.density[: self.grid.ny // 3].sum(), 0.0)

    def test_pressure_projection_reduces_divergence(self):
        # run a few frames so the field is developed, then measure one step
        for _ in range(30):
            self.grid.step(1.0 / 60.0)
        self.assertLess(self.grid.divergence_after, self.grid.divergence_before)

    def test_long_run_is_stable(self):
        for _ in range(1200):
            self.grid.step(1.0 / 60.0)
        self.assertTrue(np.all(np.isfinite(self.grid.u)))
        self.assertTrue(np.all(np.isfinite(self.grid.v)))
        self.assertTrue(np.all(np.isfinite(self.grid.density)))
        self.assertLessEqual(float(np.abs(self.grid.u).max()), 6.0)
        self.assertLessEqual(float(np.abs(self.grid.v).max()), 6.0)
        self.assertLess(self.grid.max_density, 4.01)

    def test_stable_at_low_frame_rate(self):
        for _ in range(300):
            self.grid.step(1.0 / 20.0)
        self.assertTrue(np.all(np.isfinite(self.grid.u)))
        self.assertTrue(np.all(np.isfinite(self.grid.v)))
        self.assertLessEqual(float(np.abs(self.grid.v).max()), 6.0)

    def test_wind_sampling_is_finite_and_directional(self):
        for _ in range(120):
            self.grid.step(1.0 / 60.0)
        center_wind = self.grid.wind_at(self.grid.fire[0], self.grid.fire[1] + 1.5)
        self.assertTrue(np.all(np.isfinite(center_wind)))
        self.assertLess(center_wind[0], 0.0, "ambient wind blows toward -x")
        # smoke source region has an upward component at some point in the plume
        _, vy = self.grid.velocity_at_uv(0.5, 0.25)
        self.assertGreater(vy, 0.0)

    def test_wind_at_many_matches_scalar_sampler(self):
        for _ in range(30):
            self.grid.step(1.0 / 60.0)
        x = np.array([0.0, 2.0, 5.0])
        y = np.array([2.0, 3.0, 4.0])
        many = self.grid.wind_at_many(x, y)
        for i in range(3):
            scalar = self.grid.wind_at(float(x[i]), float(y[i]))
            self.assertTrue(np.allclose(many[i], scalar, atol=1e-9))

    def test_time_accumulates_with_substeps(self):
        self.grid.step(0.05)
        self.assertAlmostEqual(self.grid.time, 0.05, places=9)
        self.assertGreaterEqual(self.grid.steps, 1)


if __name__ == "__main__":
    unittest.main()
