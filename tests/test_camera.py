import math
import unittest

import numpy as np

from core.camera import FlyCamera, PITCH_LIMIT


class CameraTests(unittest.TestCase):
    def test_forward_includes_vertical_component(self):
        camera = FlyCamera(position=[0, 5, 0], yaw=0.0, pitch=-math.pi / 4)
        self.assertLess(camera.forward[1], -0.6)
        start = camera.position.copy()
        camera.update(dt=1.0, forward_axis=1.0)
        delta = camera.position - start
        self.assertLess(delta[1], -2.0, "W with a downward view must descend")
        self.assertGreater(delta[2], 2.0)
        self.assertAlmostEqual(float(np.linalg.norm(delta)), camera.speed, places=6)

    def test_movement_scales_with_dt(self):
        a = FlyCamera(position=[0, 5, 0], yaw=0.3, pitch=-0.2)
        b = FlyCamera(position=[0, 5, 0], yaw=0.3, pitch=-0.2)
        a.update(0.016, forward_axis=1.0)
        b.update(0.032, forward_axis=1.0)
        da = np.linalg.norm(a.position - np.array([0, 5, 0]))
        db = np.linalg.norm(b.position - np.array([0, 5, 0]))
        self.assertAlmostEqual(db / da, 2.0, places=6)

    def test_strafe_is_perpendicular_to_forward(self):
        camera = FlyCamera(position=[0, 5, 0], yaw=0.8, pitch=-0.5)
        self.assertAlmostEqual(float(np.dot(camera.forward, camera.right)), 0.0, places=10)
        self.assertAlmostEqual(float(camera.right[1]), 0.0, places=10)
        start = camera.position.copy()
        camera.update(dt=1.0, strafe_axis=1.0)
        delta = camera.position - start
        self.assertAlmostEqual(float(delta[1]), 0.0, places=10)
        self.assertGreater(float(np.dot(delta, camera.right)), 0.0)
        self.assertAlmostEqual(float(np.linalg.norm(delta)), camera.speed, places=6)

    def test_q_and_e_move_on_world_y(self):
        camera = FlyCamera(position=[0, 5, 0], yaw=1.1, pitch=0.4)
        camera.update(dt=1.0, vertical_axis=1.0)
        self.assertAlmostEqual(float(camera.position[1]), 5.0 + camera.speed, places=6)
        self.assertAlmostEqual(float(camera.position[0]), 0.0, places=10)
        self.assertAlmostEqual(float(camera.position[2]), 0.0, places=10)
        camera.update(dt=1.0, vertical_axis=-1.0)
        self.assertAlmostEqual(float(camera.position[1]), 5.0, places=6)

    def test_boost_multiplies_speed(self):
        camera = FlyCamera(position=[0, 5, 0], yaw=0.0, pitch=0.0)
        camera.update(dt=1.0, forward_axis=1.0, boost=True)
        distance = np.linalg.norm(camera.position - np.array([0, 5, 0]))
        self.assertAlmostEqual(distance, camera.speed * camera.boost_multiplier, places=6)

    def test_pitch_is_clamped(self):
        camera = FlyCamera(pitch=0.0)
        camera.apply_look(0.0, -100000.0)
        self.assertAlmostEqual(camera.pitch, PITCH_LIMIT, places=6)
        camera.apply_look(0.0, 200000.0)
        self.assertAlmostEqual(camera.pitch, -PITCH_LIMIT, places=6)

    def test_yaw_wraps(self):
        camera = FlyCamera(yaw=0.0)
        camera.apply_look(-10000.0, 0.0)
        self.assertGreaterEqual(camera.yaw, -math.pi)
        self.assertLessEqual(camera.yaw, math.pi)

    def test_looking_at(self):
        target = np.array([1.0, 2.0, -3.0])
        camera = FlyCamera.looking_at([0.0, 4.0, 5.0], target)
        direction = target - camera.position
        direction /= np.linalg.norm(direction)
        self.assertGreater(float(np.dot(camera.forward, direction)), 0.999999)


if __name__ == "__main__":
    unittest.main()
