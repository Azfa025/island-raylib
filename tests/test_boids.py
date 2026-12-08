import unittest

import numpy as np

from config import BoidConfig
from modules.boids import Flock


def zero_wind(x, y, z):
    return np.zeros((np.shape(x)[0] if np.ndim(x) else 1, 3))


def strong_wind(x, y, z):
    n = np.shape(x)[0] if np.ndim(x) else 1
    return np.tile(np.array([-4.5, 0.0, 0.4]), (n, 1))


class BoidTests(unittest.TestCase):
    def test_flock_stays_finite_and_coherent(self):
        flock = Flock(BoidConfig(), seed=21)
        for i in range(900):
            flock.update(1.0 / 60.0, zero_wind, time=i / 60.0)
        self.assertTrue(np.all(np.isfinite(flock.positions)))
        self.assertTrue(np.all(np.isfinite(flock.velocities)))
        self.assertGreater(flock.polarization, 0.70)
        self.assertGreater(flock.alignment, 0.60)
        self.assertGreater(flock.nearest_neighbour_distance(), 0.20)
        self.assertGreaterEqual(flock.average_speed, BoidConfig().min_speed - 1e-6)
        self.assertLessEqual(flock.average_speed, BoidConfig().max_speed + 1e-6)
        radius = np.hypot(flock.positions[:, 0], flock.positions[:, 2])
        self.assertLess(radius.max(), 18.0, "soft bounds must contain the flock")

    def test_separation_pushes_close_birds_apart(self):
        cfg = BoidConfig(count=2)
        flock = Flock(cfg, count=2, seed=1)
        flock.positions[0] = np.array([0.0, 6.0, 8.0])
        flock.positions[1] = np.array([0.05, 6.0, 8.05])
        flock.velocities[:] = np.array([0.0, 0.0, 0.0])
        before = flock.nearest_neighbour_distance()
        for i in range(60):
            flock.update(1.0 / 60.0, zero_wind, time=i / 60.0)
        self.assertGreater(flock.nearest_neighbour_distance(), before + 0.25)

    def test_alignment_steers_velocity_toward_neighbours(self):
        flock = Flock(BoidConfig(count=6), count=6, seed=2)
        base = np.array([0.0, 6.0, 8.0])
        for i in range(6):
            flock.positions[i] = base + np.array([0.9 * i, 0.0, 0.0])
            flock.velocities[i] = np.array([0.0, 0.0, 4.0])
        # one bird starts pointing sideways; alignment should turn it toward +Z
        flock.velocities[0] = np.array([4.0, 0.0, 0.0])
        for i in range(90):
            flock.update(1.0 / 60.0, zero_wind, time=i / 60.0)
        v = flock.velocities[0] / np.linalg.norm(flock.velocities[0])
        self.assertGreater(float(v[2]), 0.5)

    def test_wind_changes_velocity(self):
        cfg = BoidConfig(count=1, wander_strength=0.0)
        calm = Flock(cfg, count=1, seed=3)
        windy = Flock(cfg, count=1, seed=3)
        calm.positions[0] = np.array([12.0, 7.0, 0.0])
        windy.positions[0] = np.array([12.0, 7.0, 0.0])
        calm.velocities[0] = np.array([0.0, 0.0, 4.0])
        windy.velocities[0] = np.array([0.0, 0.0, 4.0])
        for i in range(120):
            calm.update(1.0 / 60.0, zero_wind, time=i / 60.0)
            windy.update(1.0 / 60.0, strong_wind, time=i / 60.0)
        self.assertLess(windy.velocities[0, 0], calm.velocities[0, 0] - 1.0)
        self.assertLess(windy.positions[0, 0], calm.positions[0, 0] - 0.5)

    def test_ship_avoidance_steers_bird_away(self):
        cfg = BoidConfig(count=1)
        flock = Flock(cfg, count=1, seed=5)
        flock.positions[0] = np.array([12.0, 4.0, 0.0])
        flock.velocities[0] = np.array([-2.0, 0.0, 0.0])
        ship_position = np.array([10.0, 0.0, 0.0])
        ship_velocity = np.array([0.0, 0.0, 1.5])
        start_distance = np.linalg.norm(flock.positions[0] - ship_position)
        for i in range(90):
            flock.update(1.0 / 60.0, zero_wind, ship_position=ship_position,
                         ship_velocity=ship_velocity, time=i / 60.0)
        end_distance = np.linalg.norm(flock.positions[0] - ship_position)
        self.assertGreater(end_distance, start_distance + 0.4)
        self.assertGreater(flock.positions[0, 1], 4.0, "avoidance should gain altitude")


if __name__ == "__main__":
    unittest.main()
