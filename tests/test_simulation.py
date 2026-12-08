import unittest

import numpy as np

from core.simulation import Simulation


class SimulationIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = Simulation()
        cls.sim.warmup(2.0)

    def test_all_simulation_state_is_finite(self):
        sim = self.sim
        self.assertTrue(np.all(np.isfinite(sim.palm.leaf_system.positions)))
        self.assertTrue(np.all(np.isfinite(sim.flock.positions)))
        self.assertTrue(np.all(np.isfinite(sim.flock.velocities)))
        self.assertTrue(np.all(np.isfinite(sim.ship.position)))
        self.assertTrue(np.all(np.isfinite(sim.fluid.u)))
        self.assertTrue(np.all(np.isfinite(sim.fluid.v)))
        self.assertTrue(np.all(np.isfinite(sim.fluid.density)))
        self.assertTrue(np.all(np.isfinite(sim.ocean.mesh.vertices)))

    def test_metrics_are_present_and_measurable(self):
        metrics = self.sim.metrics()
        for key in ("ship_speed", "ship_progress", "particles", "birds",
                    "flock_velocity", "fluid_grid", "fluid_ms",
                    "leaf_displacement", "total_ms"):
            self.assertIn(key, metrics)
        self.assertEqual(metrics["fluid_grid"], "56 x 28")
        self.assertGreater(metrics["particles"], 0)
        self.assertEqual(metrics["birds"], 26)
        self.assertGreater(metrics["leaf_displacement"], 0.0)
        self.assertGreaterEqual(metrics["fluid_ms"], 0.0)

    def test_ship_follows_the_closed_path(self):
        ship = self.sim.ship
        start_progress = ship.progress
        start_position = ship.position.copy()
        for _ in range(120):
            ship.update(1.0 / 60.0)
        self.assertNotAlmostEqual(ship.progress, start_progress, places=4)
        self.assertGreater(np.linalg.norm(ship.position - start_position), 0.5)
        self.assertLess(ship.progress, 1.0)
        self.assertGreater(ship.progress, 0.0)

    def test_fluid_wind_reaches_the_palm_and_boids(self):
        sim = self.sim
        crown_wind = sim.fluid.wind_at(float(sim.palm.crown[0]),
                                       float(sim.palm.crown[1]))
        self.assertGreater(np.linalg.norm(crown_wind), 0.2)
        plume_wind = sim.fluid.wind_at(float(sim.campfire.position[0]),
                                       float(sim.campfire.position[1]) + 1.0)
        self.assertTrue(np.all(np.isfinite(plume_wind)))
        self.assertGreater(plume_wind[1], 0.0, "the fire must create an updraft")

    def test_leaf_mesh_and_bird_mesh_build(self):
        from environment.birds import build_bird_mesh
        from environment.palm import build_leaf_mesh
        leaves = build_leaf_mesh(self.sim.palm)
        birds = build_bird_mesh(self.sim.flock, self.sim.time)
        self.assertGreater(leaves.triangle_count, 100)
        self.assertGreater(birds.triangle_count, 100)
        self.assertTrue(np.all(np.isfinite(leaves.vertices)))
        self.assertTrue(np.all(np.isfinite(birds.vertices)))
        self.assertTrue(np.all(leaves.colors[:, 3] == 255))


if __name__ == "__main__":
    unittest.main()
