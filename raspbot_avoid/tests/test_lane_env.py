"""Step 5 environment: reset contract, determinism, termination, ground-truth drivability."""
import copy
import json
import math
import unittest

import numpy as np

from rlenv.lane_env import CONFIG, LaneTask
from rlenv.observation import OBSERVATION_SHAPE
from rlenv.track import wrap


def pursuit(info, track, k=.5, lookahead=.2):
    """Ground-truth pure pursuit on the env's info (same as validate_action_space)."""
    tx, ty, _ = track.pose_at(info['station']+lookahead)
    alpha = wrap(math.atan2(ty-info['y'], tx-info['x'])-info['yaw'])
    return [k*2*math.sin(alpha)/lookahead]


class LaneEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = LaneTask()

    @classmethod
    def tearDownClass(cls):
        cls.task.close()

    def test_observation_contract(self):
        obs, info = self.task.reset(seed=0)
        self.assertEqual((obs.shape, obs.dtype), (OBSERVATION_SHAPE, np.uint8))
        np.testing.assert_array_equal(obs[..., :3], obs[..., 6:])     # reset repeats frame 0
        self.assertEqual((info['frame'], info['time'], info['pwm'], info['applied']), (0, 0., None, (0., 0.)))
        obs2, *_ = self.task.step([0.])
        np.testing.assert_array_equal(obs2[..., :6], obs[..., 3:])     # oldest frame shifted out

    def test_seeded_reset_is_reproducible(self):
        runs = []
        for _ in range(2):
            obs, info = self.task.reset(seed=123)
            for a in (.3, -.2, .5):
                obs, _, _, _, info = self.task.step([a])
            runs.append((obs, info['x'], info['y'], self.task.start))
        np.testing.assert_array_equal(runs[0][0], runs[1][0])
        self.assertEqual(runs[0][1:], runs[1][1:])

    def test_reset_clears_internal_state(self):
        self.task.reset(seed=1)
        for _ in range(20):
            self.task.step([1.])
        obs, info = self.task.reset(seed=2, options=dict(direction='ccw', station=1., lateral=0., heading=0.))
        sim = self.task.sim
        self.assertEqual(sim.time, 0.)
        np.testing.assert_array_equal(sim.motor.activation, 0)
        np.testing.assert_array_equal(sim.command, 0)
        self.assertEqual((self.task.driver.pending, self.task.driver.writes, self.task.distance), ([], [], 0.))
        self.assertLess(abs(info['speed']), 1e-3)              # at rest after the 1 s stop
        self.assertLess(abs(info['cte']), 2e-3)

    def test_random_starts_cover_both_directions_and_the_whole_lap(self):
        starts = [self.task.reset(seed=s)[1] for s in range(40)]
        directions = [i['direction'] for i in starts]
        self.assertTrue(10 <= directions.count('cw') <= 30)
        stations = np.array([i['station'] for i in starts])
        self.assertGreater(np.ptp(stations), .8*self.task.tracks['ccw'].length)
        for i in starts:
            self.assertGreater(min(i['left_margin'], i['right_margin']), 0)

    def test_constant_full_steer_leaves_the_lane(self):
        self.task.reset(seed=0, options=dict(direction='cw', station=1., lateral=0., heading=0.))
        for _ in range(300):
            _, reward, terminated, truncated, info = self.task.step([1.])   # hard left on a cw lap
            if terminated:
                break
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertIn(info['end_reason'], ('left_lane', 'right_lane', 'wrong_way'))
        self.assertLess(reward, -9.)                                       # termination penalty
        with self.assertRaises(ValueError):
            self.task.step([math.nan])

    def test_ground_truth_controller_drives_full_episodes(self):
        cfg = json.loads(CONFIG.read_text())
        cfg = copy.deepcopy(cfg)
        cfg['episode']['max_frames'] = 300                    # 10 s, about 3 m
        task = LaneTask(cfg, sim=self.task.sim)
        for seed in range(4):
            _, info = task.reset(seed=seed)
            while True:
                _, _, terminated, truncated, info = task.step(pursuit(info, task.track))
                if terminated or truncated:
                    break
            self.assertTrue(truncated, (seed, info['end_reason']))
            self.assertEqual(info['frame'], 300)
            self.assertAlmostEqual(info['time'], 10., places=9)
            self.assertGreater(info['distance'], 2.5)


if __name__ == '__main__':
    unittest.main()


class CropRenderTests(unittest.TestCase):
    def test_crop_render_matches_full_frame(self):
        from rlenv.lane_env import CROP_REGION
        from rlenv.observation import preprocess, preprocess_crop
        task = LaneTask()
        try:
            task.reset(seed=4)
            for _ in range(10):
                task.step([.3])
            full = task.camera_frame()
            top, bottom, left, right = CROP_REGION
            crop = task.camera_frame(CROP_REGION)
            np.testing.assert_array_equal(crop, full[top:bottom, left:right])
            np.testing.assert_array_equal(preprocess_crop(crop), preprocess(full))
        finally:
            task.close()

    def test_lean_info_keeps_only_training_keys(self):
        task = LaneTask(lean_info=True)
        try:
            _, info = task.reset(seed=0)
            self.assertEqual(sorted(info), ['cte', 'direction', 'distance', 'end_reason'])
            _, _, _, _, info = task.step([0.])
            self.assertEqual(sorted(info), ['cte', 'direction', 'distance', 'end_reason'])
        finally:
            task.close()
