"""O-7 return curriculum: episode.inner_start_probability."""
import unittest
from pathlib import Path

import numpy as np

from rlenv.lane_env import CONFIG, LaneTask, load_config

CURRICULUM = Path(CONFIG).parent/'avoid_env_split_dir_inner.json'


class InnerStartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = load_config(CURRICULUM)
        cfg['randomization']['enabled'] = False
        cls.cfg = cfg
        cls.task = LaneTask(cfg)

    def test_share_lane_and_no_obstacles(self):
        n, inner = 200, 0
        for seed in range(n):
            _, info = self.task.reset(seed=seed)
            if self.task.start['inner_start']:
                inner += 1
                self.assertEqual(self.task.obstacles, [])
                self.assertGreater(abs(self.task.start['lateral']), .2)      # ~0.27-0.33 m from the outer center (+-0.06 start offset)
                self.assertLess(abs(self.task.start['lateral']), .40)    # lanes widen in the corners
        self.assertAlmostEqual(inner/n, .2, delta=.07)

    def test_starts_inside_the_inner_lane(self):
        for seed in range(80):
            self.task.reset(seed=seed)
            if not self.task.start['inner_start']:
                continue
            d = self.task.start['direction']
            x, y, yaw = self.task.track.pose_at(self.task.start['station'], self.task.start['lateral'])
            m = self.task.inner_tracks[d].metrics(x, y, yaw)
            self.assertLess(abs(m['cte']), m['half_width']-.03)
            _, _, te, _, info = self.task.step([0.])
            self.assertFalse(te)
            self.assertEqual(info['lane'], 'inner')

    def test_options_and_off_switch_keep_the_old_behavior(self):
        _ = self.task.reset(seed=3, options=dict(lateral=0.))
        self.assertFalse(self.task.start['inner_start'])
        off = dict(self.cfg, episode=dict(self.cfg['episode'], inner_start_probability=0.))
        plain = LaneTask(off, sim=self.task.sim)
        base = LaneTask(load_config(Path(CONFIG).parent/'avoid_env_split_dir.json') | dict(randomization=self.cfg['randomization']),
                        sim=self.task.sim)
        for seed in range(10):                       # same random streams as before the option existed
            plain.reset(seed=seed); a = dict(plain.start)
            base.reset(seed=seed); b = dict(base.start)
            self.assertEqual(a, b)
            self.assertFalse(a['inner_start'])
        with self.assertRaises(ValueError):
            LaneTask(dict(self.cfg, episode=dict(self.cfg['episode'], inner_start_probability=1.5)), sim=self.task.sim)


if __name__ == '__main__':
    unittest.main()
