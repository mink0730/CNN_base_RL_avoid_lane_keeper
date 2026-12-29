"""RaspbotSim must reproduce the calibrated physics exactly and reset cleanly."""
import math
import unittest

import numpy as np

from tools.calibrate_dynamics import CASES, Replay, coefficients, signed_turn
from simulator.raspbot_core import DT, RaspbotSim
from simulator.vehicle_parameters import PARAMETERS


def quaternion(yaw):
    return [math.cos(yaw/2), 0, 0, math.sin(yaw/2)]


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = RaspbotSim()

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def run_case(self, left, right, duration):
        sim = self.sim
        sim.reset()
        start = sim.data.qpos[:2].copy()
        sim.set_command(left/255, right/255)
        headings = [sim.data.qpos[3:7].copy()]
        for _ in range(round(duration/DT)):
            sim.step()
            headings.append(sim.data.qpos[3:7].copy())
        if left == right:
            return float(np.linalg.norm(sim.data.qpos[:2]-start))
        return signed_turn(np.array(headings))

    def test_matches_calibration_replay_on_measured_runs(self):
        expected = Replay().measure(np.r_[coefficients(PARAMETERS), PARAMETERS['motor']['dead_zone']])
        for (left, right, duration, _), value in zip(CASES, expected):
            with self.subTest(left=left, right=right):
                self.assertAlmostEqual(self.run_case(left, right, duration), value, places=6)

    def test_multi_step_hold_equals_single_steps(self):
        sim = self.sim
        sim.reset()
        sim.set_command(.3, .2)
        self.assertEqual(sim.step(.04), 20)
        held = sim.data.qpos.copy()
        sim.reset()
        sim.set_command(.3, .2)
        for _ in range(20):
            sim.step()
        np.testing.assert_array_equal(sim.data.qpos, held)

    def test_reset_places_car_at_rest_and_clears_motor_state(self):
        sim = self.sim
        sim.set_command(1, -1)
        sim.step(.5)
        sim.reset(x=.3, y=-.2, yaw=1.2)
        x, y, yaw = sim.pose()
        self.assertAlmostEqual(x, .3, places=3)
        self.assertAlmostEqual(y, -.2, places=3)
        self.assertAlmostEqual(yaw, 1.2, places=3)
        self.assertEqual(sim.time, 0)
        np.testing.assert_array_equal(sim.motor.activation, 0)
        np.testing.assert_array_equal(sim.command, 0)
        self.assertLess(max(abs(v) for v in sim.velocity()), 1e-4)
        self.assertAlmostEqual(sim.data.qpos[2], .03237, places=4)  # settled on wheels

    def test_episodes_are_deterministic(self):
        def trajectory():
            self.sim.reset(yaw=.4)
            poses = []
            for left, right in [(.3, .3), (.35, .2), (.2, .35)]*5:
                self.sim.set_command(left, right)
                self.sim.step(.04)
                poses.append(self.sim.pose())
            return np.array(poses)
        np.testing.assert_array_equal(trajectory(), trajectory())

    def test_velocity_is_body_frame(self):
        sim = self.sim
        sim.reset(yaw=math.pi/2)
        sim.set_command(.3, .3)
        sim.step(1.)
        forward, lateral, yaw_rate = sim.velocity()
        self.assertGreater(forward, .2)
        self.assertLess(abs(lateral), .01)
        self.assertLess(abs(yaw_rate), .01)

    def test_command_scaling_clipping_and_validation(self):
        sim = RaspbotSim(left_scale=.5, right_scale=2)
        sim.set_command(.4, .8)
        np.testing.assert_allclose(sim.command, [.2, 1])
        with self.assertRaises(ValueError):
            sim.set_command(math.nan, 0)
        with self.assertRaises(ValueError):
            RaspbotSim(left_scale=-1)
        sim.close()

    def test_render_shape(self):
        self.sim.reset()
        frame = self.sim.render(160, 90)
        self.assertEqual(frame.shape, (90, 160, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertGreater(frame.std(), 5)


if __name__ == '__main__':
    unittest.main()
