"""O-4: free-window avoid reward (rlenv.reward.AvoidReward) on synthetic info."""
import math
import unittest
from pathlib import Path

from rlenv.lane_env import CONFIG, load_config
from rlenv.reward import AvoidReward, LaneReward

CFG = load_config(Path(CONFIG).parent/'avoid_env.json')


def info(gap=math.inf, behind=-1., lane='outer', cte=0., heading=0., clearance=math.inf, end=None, a=0.):
    obstacles = [] if math.isinf(gap) else [dict(gap_ahead=gap, behind=behind, passed=behind > 0)]
    return dict(progress=.011, cte=cte, heading_error=heading, lane=lane, obstacles=obstacles,
                clearance=clearance, end_reason=end, action=a)


class AvoidRewardTests(unittest.TestCase):
    def setUp(self):
        self.r = AvoidReward.from_config(CFG)

    def test_without_obstacles_equals_lane_reward_in_the_outer_lane(self):
        lane = LaneReward.from_config(CFG)
        for cte, heading in ((0., 0.), (.03, .1), (-.05, -.3)):
            self.r.reset(), lane.reset()
            self.assertAlmostEqual(self.r(info(cte=cte, heading=heading)), lane(info(cte=cte, heading=heading)))

    def test_lane_weight_window_and_return_ramp(self):
        w = self.r.lane_weight
        self.assertEqual(w([dict(gap_ahead=1.2, behind=-1.5)]), 1.)          # not perceivable yet
        self.assertEqual(w([dict(gap_ahead=.9, behind=-1.2)]), 0.)           # free window opens at 1 m
        self.assertEqual(w([dict(gap_ahead=-.3, behind=.1)]), 0.)            # alongside / just past
        self.assertAlmostEqual(w([dict(gap_ahead=-.6, behind=.4)]), .5)      # half way up the ramp
        self.assertEqual(w([dict(gap_ahead=-1., behind=.8)]), 1.)            # fully back

    def test_inner_lane_costs_outside_the_window_only(self):
        far = self.r(info(lane='inner', cte=.27))
        self.assertEqual(self.r.terms['inner'], -1.)
        self.r.reset()
        near = self.r(info(gap=.5, behind=-.8, lane='inner', cte=.27, heading=.3))
        self.assertLess(far, -.5)                       # net loss per frame: driving there never pays
        self.assertGreater(near, .3)                    # swerving inside the window pays
        self.assertEqual(self.r.terms['inner'], 0.)

    def test_swerve_heading_is_cheap_in_the_window(self):
        r_window = self.r(info(gap=.5, behind=-.8, heading=math.radians(25)))
        self.r.reset()
        r_normal = self.r(info(heading=math.radians(25)))
        self.assertGreater(r_window, r_normal+.2)

    def test_near_miss_and_termination(self):
        self.assertAlmostEqual(self.r(info(gap=.0, behind=-.3, clearance=.025)) -
                               (self.r.terms['drive']+self.r.terms['smooth']), -.1)
        self.r.reset()
        self.assertLess(self.r(info(gap=0., behind=-.3, clearance=0., end='collision')), -9)

    def test_env_uses_avoid_reward_only_with_its_section(self):
        from rlenv.lane_env import LaneTask
        self.assertNotIn('avoid_reward', load_config(CONFIG))
        self.assertIsInstance(LaneTask(Path(CONFIG).parent/'avoid_env.json').reward_fn, AvoidReward)


if __name__ == '__main__':
    unittest.main()
