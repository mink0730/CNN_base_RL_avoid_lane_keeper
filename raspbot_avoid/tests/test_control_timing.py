"""Camera 30 FPS / motor 50 Hz / latency timing on the 2 ms physics grid."""
import unittest

import numpy as np

from rlenv.control_timing import PHYSICS_HZ, ControlTiming, MultiRateDriver
from simulator.raspbot_core import DT, RaspbotSim


class TimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = RaspbotSim()

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def test_config_and_grids(self):
        timing = ControlTiming.from_config()
        self.assertEqual((timing.camera_fps, timing.motor_update_hz, timing.latency_steps), (30, 50, 0))
        frames = [timing.frame_step(k) for k in range(31)]
        self.assertEqual(frames[30], PHYSICS_HZ)                  # exactly 1 s after 30 frames
        self.assertEqual(set(np.diff(frames)), {16, 17})          # 33.3 ms on a 2 ms grid
        self.assertEqual([timing.next_motor_tick(s) for s in (0, 1, 10, 11, 19)], [0, 10, 10, 20, 20])
        with self.assertRaises(ValueError):
            ControlTiming(inference_latency_s=-1)

    def run_driver(self, latency, frames=60):
        timing = ControlTiming(30, 50, latency)
        self.sim.reset()
        driver = MultiRateDriver(self.sim, timing)
        for k in range(frames):
            self.assertEqual(round(self.sim.time/DT), timing.frame_step(k))   # observe at frame time
            driver.act(.2+.001*k, .3)
        return timing, driver

    def test_zero_latency_writes_each_action_within_one_motor_period(self):
        timing, driver = self.run_driver(0.)
        written = {round((left-.2)/.001): step for step, (left, _) in driver.writes}
        for k, step in written.items():
            delay = step-timing.frame_step(k)
            self.assertTrue(0 <= delay < 10, (k, delay))
        # 30 actions/s into 50 writes/s: no action is lost at zero latency
        self.assertEqual(sorted(written), list(range(60)))
        self.assertTrue(all(step % 10 == 0 for step, _ in driver.writes))

    def test_latency_longer_than_a_frame(self):
        timing, driver = self.run_driver(.05)   # 25 steps > 16.7-step frame interval
        steps = [step for step, _ in driver.writes]
        self.assertEqual(steps, sorted(steps))
        for step, (left, _) in driver.writes:
            k = round((left-.2)/.001)
            delay = step-timing.frame_step(k)
            self.assertTrue(25 <= delay < 35, (k, delay))
        self.assertGreater(len(driver.writes), 50)

    def test_matches_plain_simulation_for_a_constant_command(self):
        timing = ControlTiming.from_config()
        self.sim.reset()
        driver = MultiRateDriver(self.sim, timing)
        for _ in range(30):
            driver.act(.3, .25)
        multi_rate = self.sim.data.qpos.copy()
        self.sim.reset()
        self.sim.set_command(.3, .25)       # written at tick 0 = frame 0 with zero latency
        self.sim.step(1.)
        np.testing.assert_array_equal(multi_rate, self.sim.data.qpos)

    def test_reset_clears_pending_actions(self):
        timing = ControlTiming(30, 50, .2)
        self.sim.reset()
        driver = MultiRateDriver(self.sim, timing)
        driver.act(.5, .5)
        self.assertTrue(driver.pending)
        self.sim.reset()
        driver.reset()
        self.assertEqual((driver.pending, driver.applied, driver.frame, driver.writes), ([], (0., 0.), 0, []))


if __name__ == '__main__':
    unittest.main()
