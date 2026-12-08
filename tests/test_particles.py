import unittest

import numpy as np

from config import ParticleConfig
from modules.particles import ParticleSystem, FLAME, SPARK, EMBER


class ParticleTests(unittest.TestCase):
    def setUp(self):
        self.system = ParticleSystem(ParticleConfig(), seed=4)
        self.origin = np.array([1.0, 1.0, 2.0])
        self.wind = np.array([-0.8, 0.0, 0.2])

    def _prime(self, frames: int = 10) -> None:
        for i in range(frames):
            self.system.update(1.0 / 60.0, self.origin, self.wind, i / 60.0)

    def test_emission_and_active_count(self):
        self._prime()
        self.assertGreater(self.system.active_count, 0)
        self.assertLessEqual(self.system.active_count, self.system.capacity)

    def test_particle_lifecycle(self):
        self._prime()
        self.assertGreater(self.system.active_count, 0)
        t = 10.0 / 60.0
        for _ in range(600):  # 10 seconds, no new emission
            t += 1.0 / 60.0
            self.system.update(1.0 / 60.0, self.origin, self.wind, t, rates=(0, 0, 0))
        self.assertEqual(self.system.active_count, 0)
        self.assertFalse(np.any(self.system.alive))

    def test_state_is_finite(self):
        t = 0.0
        for _ in range(300):
            t += 1.0 / 60.0
            self.system.update(1.0 / 60.0, self.origin, self.wind, t)
        idx = self.system.active_indices()
        self.assertGreater(idx.size, 0)
        self.assertTrue(np.all(np.isfinite(self.system.positions[idx])))
        self.assertTrue(np.all(np.isfinite(self.system.velocities[idx])))
        self.assertTrue(np.all(np.isfinite(self.system.accelerations[idx])))
        self.assertTrue(np.all(self.system.sizes[idx] > 0.0))
        self.assertTrue(np.all(self.system.colors[idx] >= 0.0))

    def test_flames_rise(self):
        self._prime()
        idx = self.system.active_indices()
        self.assertGreater(idx.size, 0)
        initial_y = self.system.positions[idx, 1].mean()
        for i in range(18):
            self.system.update(1.0 / 60.0, self.origin, self.wind, 0.3 + i / 60.0,
                               rates=(0, 0, 0))
        idx = self.system.active_indices()
        self.assertGreater(idx.size, 0)
        self.assertGreater(self.system.positions[idx, 1].mean(), initial_y + 0.15)

    def test_ring_buffer_never_exceeds_capacity(self):
        for i in range(200):
            self.system.update(1.0 / 60.0, self.origin, self.wind, i / 60.0,
                               rates=(600, 200, 100))
        self.assertLessEqual(self.system.active_count, self.system.capacity)
        self.assertGreaterEqual(self.system.positions.shape[0], self.system.active_count)

    def test_three_families_present(self):
        for i in range(60):
            self.system.update(1.0 / 60.0, self.origin, self.wind, i / 60.0)
        kinds = set(self.system.kinds[self.system.active_indices()].tolist())
        self.assertEqual(kinds, {FLAME, SPARK, EMBER})


if __name__ == "__main__":
    unittest.main()
