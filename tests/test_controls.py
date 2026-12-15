"""The live keyboard controls change real simulation state (one per module)."""
import unittest

import numpy as np

from core.simulation import Simulation


def run(sim: Simulation, seconds: float, probe=None) -> float | None:
    values = []
    for _ in range(int(seconds * 60)):
        sim.update(1.0 / 60.0)
        if probe is not None:
            values.append(probe(sim))
    return float(np.mean(values)) if values else None


def fresh() -> Simulation:
    sim = Simulation()
    sim.warmup(1.0)
    return sim


class ShipSpeedControlTests(unittest.TestCase):
    def test_speed_changes_distance_travelled_and_is_clamped(self):
        sim = fresh()
        self.assertAlmostEqual(sim.adjust_ship_speed(1.0), 2.55)
        start = sim.ship.distance
        run(sim, 1.0)
        travelled = (sim.ship.distance - start) % sim.ship.path.length
        self.assertAlmostEqual(travelled, 2.55, places=2)
        self.assertAlmostEqual(float(np.linalg.norm(sim.ship.velocity)), 2.55, places=6)
        self.assertEqual(sim.adjust_ship_speed(100.0), Simulation.SHIP_SPEED_RANGE[1])
        self.assertEqual(sim.adjust_ship_speed(-100.0), Simulation.SHIP_SPEED_RANGE[0])


class SpringControlTests(unittest.TestCase):
    def test_softer_fronds_bend_further_and_stay_finite(self):
        displacement = {}
        for step in (-2, 0, 2):
            sim = fresh()
            sim.adjust_spring_stiffness(step)
            displacement[sim.spring_scale] = run(
                sim, 3.0, lambda s: s.palm.leaf_system.max_displacement)
            self.assertTrue(np.all(np.isfinite(sim.palm.leaf_system.positions)))
        self.assertGreater(displacement[0.25], displacement[1.0] * 1.5)
        self.assertLess(displacement[2.0], displacement[1.0])

    def test_stiffness_scales_every_frond_spring(self):
        sim = fresh()
        sim.adjust_spring_stiffness(1)
        params = sim.palm.leaf_system.params
        base = sim.config.spring
        self.assertAlmostEqual(params.stiffness, base.stiffness * 1.5)
        self.assertAlmostEqual(params.bend_stiffness, base.bend_stiffness * 1.5)
        self.assertAlmostEqual(params.root_stiffness, base.root_stiffness * 1.5)
        self.assertAlmostEqual(float(sim.palm.leaf_system.shape_gain.max()),
                               base.shape_stiffness * 1.5 * (1.0 - 0.75 / base.segments))

    def test_gust_kicks_the_fronds_and_springs_pull_them_back(self):
        sim = fresh()
        run(sim, 2.0)
        calm = run(sim, 1.0, lambda s: s.palm.leaf_system.max_displacement)
        sim.gust_palm()
        peak = 0.0
        for _ in range(30):
            sim.update(1.0 / 60.0)
            peak = max(peak, sim.palm.leaf_system.max_displacement)
        self.assertGreater(peak, calm + 0.3)
        run(sim, 4.0)
        settled = run(sim, 1.0, lambda s: s.palm.leaf_system.max_displacement)
        self.assertLess(settled, peak)
        self.assertTrue(np.all(np.isfinite(sim.palm.leaf_system.positions)))


class FireControlTests(unittest.TestCase):
    def test_emission_scale_changes_the_particle_count(self):
        counts = {}
        for step in (-2, 0, 3):
            sim = fresh()
            sim.adjust_fire(step)
            counts[sim.fire_scale] = run(sim, 2.0, lambda s: s.particles.active_count)
        self.assertGreater(counts[3.0], counts[1.0] * 2.0)
        self.assertLess(counts[0.0], counts[1.0] * 0.5)

    def test_zero_emission_lets_the_fire_die_out(self):
        sim = fresh()
        sim.adjust_fire(-10)
        self.assertEqual(sim.fire_scale, 0.0)
        run(sim, 4.0)
        self.assertEqual(sim.particles.active_count, 0)
        # the flame mesh, its glow and the smoke source go out with the particles
        self.assertEqual(sim.flame_level, 0.0)
        self.assertEqual(sim.fluid.source_strength, 0.0)

    def test_flame_follows_the_emission_smoothly(self):
        sim = fresh()
        self.assertAlmostEqual(sim.flame_level, 1.0)
        sim.adjust_fire(-10)
        sim.update(1.0 / 60.0)
        self.assertGreater(sim.flame_level, 0.9)          # no pop: it shrinks over time
        run(sim, 1.5)
        self.assertLess(sim.flame_level, 0.05)
        sim.adjust_fire(2)                                # back to x1
        run(sim, 2.5)
        self.assertGreater(sim.flame_level, 0.97)
        sim.adjust_fire(10)                               # x3: bigger, but bounded
        run(sim, 3.0)
        self.assertLessEqual(sim.flame_level, Simulation.FLAME_MAX + 1e-9)
        self.assertGreater(sim.flame_level, 1.1)

    def test_no_fire_means_no_new_smoke(self):
        burning, out = fresh(), fresh()
        out.adjust_fire(-10)
        run(burning, 8.0)
        run(out, 8.0)
        self.assertLess(float(out.fluid.density.sum()), 0.25 * float(burning.fluid.density.sum()))


class BoidControlTests(unittest.TestCase):
    def test_separation_weight_changes_spacing(self):
        nearest = {}
        for delta in (-3.6, 0.0, 5.4):
            sim = fresh()
            weight = sim.adjust_separation(delta)
            nearest[weight] = run(sim, 4.0, lambda s: s.flock.nearest_neighbour_distance())
            self.assertTrue(np.all(np.isfinite(sim.flock.positions)))
        self.assertLess(nearest[0.0], nearest[3.6])
        self.assertGreater(nearest[9.0], nearest[3.6])


class WindControlTests(unittest.TestCase):
    def test_reversed_wind_reaches_the_fire_and_the_palm(self):
        def leaf_x(s):
            return float(s.palm.leaf_system.positions[:, 1:, 0].mean())

        left = fresh()
        self.assertAlmostEqual(left.adjust_wind(-1.95), -3.0)
        run(left, 1.0)
        right = fresh()
        self.assertAlmostEqual(right.adjust_wind(4.05), 3.0)
        run(right, 1.0)
        # fluid (F) -> fire particles (D)
        self.assertGreater(run(right, 3.0, lambda s: s.fire_wind[0]), 0.5)
        self.assertLess(run(left, 3.0, lambda s: s.fire_wind[0]), -0.5)
        # fluid (F) -> palm fronds (C): the crown leans with the wind, on average
        self.assertGreater(run(right, 3.0, leaf_x), run(left, 3.0, leaf_x) + 1.0)
        for sim in (left, right):
            self.assertTrue(np.all(np.isfinite(sim.fluid.u)))
            self.assertTrue(np.all(np.isfinite(sim.fluid.density)))

    def test_default_wind_blows_toward_negative_x(self):
        sim = fresh()
        wind_x = run(sim, 2.0, lambda s: s.fire_wind[0])
        self.assertLess(wind_x, 0.0)


class FakeKeys:
    """Stands in for pyray so the key mapping in main.py runs without a window."""
    KEY_ONE, KEY_TWO, KEY_THREE, KEY_FOUR, KEY_FIVE = 49, 50, 51, 52, 53
    KEY_SIX, KEY_SEVEN, KEY_EIGHT, KEY_NINE, KEY_ZERO = 54, 55, 56, 57, 48
    KEY_G, KEY_BACKSPACE = 71, 259

    def __init__(self, key):
        self.key = key

    def is_key_pressed(self, key):
        return key == self.key

    def is_key_pressed_repeat(self, key):
        return False

    def is_key_down(self, key):
        return key == self.key


class KeyMappingTests(unittest.TestCase):
    def test_every_module_key_changes_its_parameter(self):
        from main import handle_module_keys
        sim = fresh()
        k = FakeKeys
        cases = [
            (k.KEY_TWO, lambda s: s.ship.speed, 1.80),
            (k.KEY_ONE, lambda s: s.ship.speed, 1.55),
            (k.KEY_THREE, lambda s: s.spring_scale, 0.5),
            (k.KEY_FOUR, lambda s: s.spring_scale, 1.0),
            (k.KEY_SIX, lambda s: s.fire_scale, 1.5),
            (k.KEY_FIVE, lambda s: s.fire_scale, 1.0),
            (k.KEY_EIGHT, lambda s: s.flock.config.separation_weight, 4.5),
            (k.KEY_SEVEN, lambda s: s.flock.config.separation_weight, 3.6),
            (k.KEY_ZERO, lambda s: s.fluid.config.ambient_wind, -0.55),
            (k.KEY_NINE, lambda s: s.fluid.config.ambient_wind, -1.05),
        ]
        for key, read, expected in cases:
            message = handle_module_keys(FakeKeys(key), sim)
            self.assertIsNotNone(message)
            self.assertAlmostEqual(read(sim), expected, places=6)
        self.assertIn("Gust", handle_module_keys(FakeKeys(k.KEY_G), sim))
        sim.adjust_wind(1.0)
        self.assertIn("reset", handle_module_keys(FakeKeys(k.KEY_BACKSPACE), sim))
        self.assertFalse(any(sim.controls()["changed"].values()))
        self.assertIsNone(handle_module_keys(FakeKeys(-1), sim))


class ResetTests(unittest.TestCase):
    def test_reset_restores_config_values(self):
        sim = fresh()
        sim.adjust_ship_speed(1.0)
        sim.adjust_spring_stiffness(-1)
        sim.adjust_fire(2)
        sim.adjust_separation(2.0)
        sim.adjust_wind(1.0)
        self.assertTrue(any(sim.controls()["changed"].values()))
        sim.reset_controls()
        controls = sim.controls()
        self.assertFalse(any(controls["changed"].values()))
        self.assertEqual(sim.palm.leaf_system.params, sim.config.spring)


if __name__ == "__main__":
    unittest.main()
