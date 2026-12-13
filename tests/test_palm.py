import unittest

import numpy as np

from config import DEFAULT_APP, WORLD
from core.terrain import island_height
from environment.grass import Grass
from environment.palm import Palm, build_leaf_mesh, build_palm_shadow


def steady_wind(positions):
    return np.broadcast_to([-1.5, 0.2, 0.1], np.shape(positions)).copy()


class PalmAnimationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.palm = Palm(DEFAULT_APP.spring, seed=3)
        cls.sways = []
        for i in range(60 * 30):
            cls.palm.update(1.0 / 60.0, steady_wind, i / 60.0)
            cls.sways.append(cls.palm.sway.copy())
        cls.sways = np.array(cls.sways)

    def test_trunk_sways_with_the_wind_but_stays_bounded(self):
        self.assertLess(self.sways[:, 0].mean(), -0.05)
        self.assertGreater(np.ptp(self.sways[-600:, 0]), 0.05, "the trunk must keep moving")
        self.assertLess(np.abs(self.sways).max(), 1.2)

    def test_trunk_base_is_fixed_and_fronds_follow_the_crown(self):
        palm = self.palm
        moved = np.abs(palm.trunk_mesh.vertices - palm._trunk_rest.vertices).max(axis=1)
        self.assertLess(moved[palm._trunk_rest.vertices[:, 1] <= palm.base[1]].max(), 1e-6)
        system = palm.leaf_system
        np.testing.assert_allclose(system.positions[:, 0], system.roots + palm.sway)

    def test_wind_does_not_sweep_the_crown_to_one_side(self):
        tips = self.palm.leaf_system.positions[:, -1] - self.palm.crown
        self.assertGreater(tips[:, 0].max(), 1.0)
        self.assertLess(tips[:, 0].min(), -1.0)

    def test_dynamic_meshes_keep_their_size(self):
        """Pre-sized GPU buffers rely on a constant vertex count."""
        leaves = build_leaf_mesh(self.palm)
        later = build_leaf_mesh(self.palm, time=99.0)
        self.assertEqual(leaves.vertex_count, later.vertex_count)
        shadow = build_palm_shadow(self.palm, leaves)
        self.assertTrue(np.all(np.isfinite(shadow.vertices)))
        ground = island_height(shadow.vertices[:, 0], shadow.vertices[:, 2])
        self.assertTrue(np.all(shadow.vertices[:, 1] > ground))

    def test_grass_roots_do_not_move(self):
        grass = Grass(WORLD)
        moved = np.abs(grass.mesh_at(2.0, np.array([-1.0, 0.0, 0.2])).vertices
                       - grass.rest.vertices).max(axis=1)
        self.assertLess(moved[grass.height < 0.02].max(), 0.03)
        self.assertGreater(moved.max(), 0.05)


if __name__ == "__main__":
    unittest.main()
