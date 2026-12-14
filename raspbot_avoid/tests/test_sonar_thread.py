"""O-2: the sonar runs as its own periodic thread beside the camera/motor loop, like the car."""
import json
import unittest
from pathlib import Path

import numpy as np

from rlenv.control_timing import ControlTiming, MultiRateDriver
from rlenv.lane_env import CONFIG, LaneTask
from rlenv.obstacle_course import CAR_FRONT_M
from rlenv.sonar_thread import SonarThread
from simulator.raspbot_core import DT
from simulator.obstacles import Obstacle, ObstaclePool
from simulator.raspbot_core import RaspbotSim
from simulator.sim import START_X, START_Y
from simulator.ultrasonic import Ultrasonic
from simulator.vehicle_parameters import ULTRASONIC

STRAIGHT = 2.3       # ccw outer-lane station at the start of a long straight


def sonar_config(**changes):
    cfg = json.loads(Path(CONFIG).read_text())
    cfg['sonar'] = dict(cfg['sonar'], enabled=True, **changes)
    return cfg


class ThreadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = RaspbotSim()

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def run_driver(self, sonar, frames=40, seed=0):
        self.sim.reset()
        thread = SonarThread(sonar)
        driver = MultiRateDriver(self.sim, ControlTiming())
        driver.tasks.append(thread)
        thread.reset(0, np.random.default_rng(seed))
        captures = []
        for _ in range(frames):
            driver.act(0., 0.)
            captures.append((driver.capture, thread.observation(driver.capture), list(thread.history)))
        return thread, driver, captures

    def test_period_and_busy_time(self):
        thread, _, _ = self.run_driver(Ultrasonic(self.sim, dict(ULTRASONIC, pulse_jitter_us_assumed=0.)))
        triggers = [t for t, _, _ in thread.log]
        self.assertEqual(set(np.diff(triggers)), {30})                     # 60 ms
        busy = {c-t for t, c, _ in thread.log}
        self.assertEqual(busy, {20})       # 10 us + 450 us + 38 ms no-echo pulse -> 19.23 steps -> 20

    def test_overrunning_measurement_delays_next_trigger(self):
        long = dict(ULTRASONIC, pulse_jitter_us_assumed=0., no_echo_pulse_us_assumed=70000., echo_timeout_us=90000.)
        thread, _, _ = self.run_driver(Ultrasonic(self.sim, long))
        for (t0, c0, _), (t1, _, _) in zip(thread.log[3:], thread.log[4:]):
            self.assertEqual(t1, c0)         # starts right after the 70.5 ms measurement
            self.assertGreater(t1-t0, 30)

    def test_policy_sees_only_completed_readings(self):
        _, _, captures = self.run_driver(Ultrasonic(self.sim, seed=0), frames=60)
        for capture, obs, history in captures:
            self.assertTrue(all(done <= capture for done, _ in history))
            self.assertEqual(len(history), 3)
            age = (capture-history[-1][0])*.002/.1
            self.assertAlmostEqual(obs[6], min(age, 1.), places=6)
            self.assertLessEqual(capture-history[-1][0], 30)    # never older than one period

    def test_random_phase_per_episode(self):
        phases = {self.run_driver(Ultrasonic(self.sim, seed=0), frames=1, seed=s)[0].log[0][0] for s in range(10)}
        self.assertGreater(len(phases), 3)

    def test_observation_encoding(self):
        sonar = Ultrasonic(self.sim, seed=0)
        thread = SonarThread(sonar, range_m=1.)
        far = thread.observation(0)
        self.assertEqual(far.shape, (8,))
        self.assertEqual(far[7], 1.)                                         # nothing seen yet
        np.testing.assert_array_equal(far[:6], [1, 1, 1, 0, 0, 0])           # no echo: far, invalid
        pool = ObstaclePool(self.sim)
        try:
            pool.place([Obstacle('box', START_X+CAR_FRONT_M+.6+.05, START_Y, 0., (.1, .25, .15))])
            self.sim.reset()
            thread.reset(0, np.random.default_rng(0))
            near = thread.observation(0)
            np.testing.assert_allclose(near[:3], .608/1., atol=.01)
            np.testing.assert_array_equal(near[3:6], [1, 1, 1])
            self.assertLess(near[7], .05)                                    # seen moments ago
            later = thread.observation(thread.history[-1][0]+int(1.5/DT))      # 1.5 s on, no new reading
            self.assertAlmostEqual(float(later[7]), .5, delta=.01)             # 1.5 s / 3 s scale
        finally:
            pool.clear()


class EnvTests(unittest.TestCase):
    def test_disabled_sonar_keeps_image_observation(self):
        task = LaneTask()
        try:
            obs, info = task.reset(seed=0)
            self.assertIsInstance(obs, np.ndarray)
            self.assertNotIn('sonar_cm', info)
        finally:
            task.close()

    def test_approach_reads_decreasing_distance(self):
        task = LaneTask(sonar_config())
        pool = ObstaclePool(task.sim)
        try:
            track = task.tracks['ccw']
            pool.place([Obstacle('box', *track.pose_at(STRAIGHT+CAR_FRONT_M+.85), (.1, .25, .15))])
            obs, _ = task.reset(seed=1, options=dict(direction='ccw', station=STRAIGHT, lateral=0., heading=0.))
            self.assertEqual(set(obs), {'image', 'sonar'})
            newest = [obs['sonar'][0]]
            for _ in range(60):
                obs, *_ = task.step([0.])
                d = obs['sonar']
                self.assertTrue(d[0] <= d[1]+5e-3 and d[1] <= d[2]+5e-3)    # newest first, approaching (0.75 cm noise allowance)
                newest.append(d[0])
            scale = task.sonar_thread.range_m*100                       # cm per unit
            self.assertAlmostEqual(newest[0]*scale, 80.8, delta=1.5)
            self.assertLess(newest[-1]*scale, 60)
        finally:
            task.close()

    def test_gym_space_contains_observation(self):
        from rlenv.lane_env import RaspbotLaneEnv
        env = RaspbotLaneEnv(sonar_config())
        try:
            obs, _ = env.reset(seed=0)
            self.assertTrue(env.observation_space.contains(obs))
            obs, *_ = env.step(np.array([.2], np.float32))
            self.assertTrue(env.observation_space.contains(obs))
        finally:
            env.close()

    def test_seeded_episodes_repeat(self):
        runs = []
        for _ in range(2):
            task = LaneTask(sonar_config())
            try:
                obs, _ = task.reset(seed=4)
                seq = [obs['sonar']]
                for _ in range(20):
                    seq.append(task.step([.1])[0]['sonar'])
                runs.append(np.array(seq))
            finally:
                task.close()
        np.testing.assert_array_equal(runs[0], runs[1])


if __name__ == '__main__':
    unittest.main()
