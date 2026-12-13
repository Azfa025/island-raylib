import unittest

import numpy as np

from config import SpringConfig
from modules.spring_mass import PalmLeafSystem, SpringLeaf


def calm_wind(_position):
    return np.zeros(3)


def gusty_wind(position):
    """Works for one point (SpringLeaf) and for arrays of points (PalmLeafSystem)."""
    phase = position[..., 0:1] + position[..., 2:3]
    return np.array([2.4, 0.4, 1.3]) + 0.6 * np.sin(phase * 2.0)


class SpringMassTests(unittest.TestCase):
    def _simulate(self, wind, seconds=8.0, dt=1.0 / 60.0):
        params = SpringConfig()
        leaf = SpringLeaf(root=[0, 6, 0], outward=[1, 0, 0], length=2.5, params=params, seed=3)
        steps = int(seconds / dt)
        for i in range(steps):
            leaf.update(dt, wind, i * dt)
        return leaf

    def test_chain_is_connected_with_positive_rest_lengths(self):
        params = SpringConfig()
        leaf = SpringLeaf(root=[0, 6, 0], outward=[1, 0, 0], length=2.5, params=params, seed=3)
        self.assertEqual(leaf.positions.shape, (params.segments + 1, 3))
        self.assertTrue(np.all(leaf.rest_lengths > 0.0))
        self.assertTrue(np.all(np.isfinite(leaf.positions)))

    def test_root_is_pinned(self):
        leaf = self._simulate(gusty_wind, seconds=3.0)
        self.assertTrue(np.allclose(leaf.positions[0], leaf.root))

    def test_remains_stable_under_calm_wind(self):
        leaf = self._simulate(calm_wind, seconds=10.0)
        self.assertTrue(np.all(np.isfinite(leaf.positions)))
        self.assertTrue(np.all(np.isfinite(leaf.velocities)))
        self.assertLess(leaf.max_displacement, 3.0)
        self.assertLess(leaf.max_speed, 8.0)
        # a damped chain should settle, not keep spinning
        final_speed = float(np.linalg.norm(leaf.velocities[1:], axis=1).max())
        self.assertLess(final_speed, 0.6)

    def test_remains_stable_under_strong_wind(self):
        leaf = self._simulate(gusty_wind, seconds=12.0)
        self.assertTrue(np.all(np.isfinite(leaf.positions)))
        self.assertLess(leaf.max_displacement, 4.0)
        self.assertLess(leaf.max_speed, 26.0)

    def test_wind_changes_the_equilibrium_shape(self):
        calm = self._simulate(calm_wind, seconds=8.0)
        windy = self._simulate(gusty_wind, seconds=8.0)
        # the steady wind holds the frond out and up instead of letting it droop
        self.assertGreater(windy.positions[-1, 1], calm.positions[-1, 1] + 0.8)
        self.assertGreater(windy.positions[-1, 0], calm.positions[-1, 0] + 0.5)
        self.assertGreater(windy.max_displacement, 0.0)

    def test_palm_leaf_system_has_multiple_chains(self):
        system = PalmLeafSystem(crown=[-3, 7, 1], params=SpringConfig(), count=8, seed=7)
        for i in range(240):
            system.update(1.0 / 60.0, gusty_wind, i / 60.0)
        positions = system.all_positions()
        self.assertEqual(positions.shape[0], 8)
        self.assertTrue(np.all(np.isfinite(positions)))
        self.assertGreater(system.max_displacement, 0.0)


if __name__ == "__main__":
    unittest.main()
