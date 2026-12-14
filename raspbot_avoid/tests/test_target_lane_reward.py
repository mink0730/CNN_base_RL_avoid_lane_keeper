"""O-7 reward A: target-lane avoid reward (rlenv.reward.TargetLaneReward, avoid_reward mode "target")."""
import json
import math
import unittest
from pathlib import Path

from rlenv.lane_env import CONFIG, load_config
from rlenv.reward import AvoidReward, TargetLaneReward

CFG = load_config(Path(CONFIG).parent/'avoid_env.json')
HALF = .15


def info(gap=math.inf, behind=-1., s=-HALF, direction='ccw', heading=0., end=None, a=0.):
    """s = yellow_offset (+ = inner lane); cte (+ = left) points toward the yellow line in ccw."""
    side = 1. if direction == 'ccw' else -1.
    obstacles = [] if math.isinf(gap) else [dict(gap_ahead=gap, behind=behind, passed=behind > 0)]
    return dict(progress=.011, cte=side*(s+HALF), heading_error=heading, lane='inner' if s > 0 else 'outer',
                obstacles=obstacles, clearance=math.inf, end_reason=end, action=a, yellow_offset=s,
                outer_white_margin=2*HALF+s, inner_white_margin=2*HALF-s, direction=direction)


def target(**over):
    cfg = json.loads(json.dumps(CFG))
    cfg['avoid_reward'].update(mode='target', **over)
    return AvoidReward.from_config(cfg)


class TargetLaneRewardTests(unittest.TestCase):
    def test_mode_selects_class(self):
        self.assertIsInstance(target(), TargetLaneReward)
        self.assertNotIsInstance(AvoidReward.from_config(CFG), TargetLaneReward)
        cfg = json.loads(json.dumps(CFG))
        cfg['avoid_reward']['mode'] = 'bogus'
        with self.assertRaises(ValueError):
            AvoidReward.from_config(cfg)

    def test_target_weight_schedule(self):
        w = target().target_weight
        self.assertEqual(w([dict(gap_ahead=1.2, behind=-1.5)]), 0.)
        self.assertAlmostEqual(w([dict(gap_ahead=.8, behind=-1.)]), .5)
        self.assertEqual(w([dict(gap_ahead=.3, behind=-.5)]), 1.)
        self.assertEqual(w([dict(gap_ahead=-.3, behind=.1)]), 1.)            # still beside it
        self.assertAlmostEqual(w([dict(gap_ahead=-.8, behind=.4)]), .5)      # returning
        self.assertEqual(w([dict(gap_ahead=-1.5, behind=.7)]), 0.)

    def test_no_obstacle_equals_free_window_reward(self):
        a, b = target(), AvoidReward.from_config(CFG)
        for s in (-HALF, -.1, .05, HALF):
            for d in ('ccw', 'cw'):
                a.reset(), b.reset()
                self.assertAlmostEqual(a(info(s=s, direction=d)), b(info(s=s, direction=d)))

    def test_inner_center_is_the_target_when_beside_the_obstacle(self):
        for d in ('ccw', 'cw'):
            r = target()
            self.assertAlmostEqual(r.target_cte(info(gap=.2, s=HALF, direction=d), 1.), 0.)
            self.assertAlmostEqual(r.target_cte(info(gap=.2, s=-HALF, direction=d), 1.),
                                   -(1 if d == 'ccw' else -1)*2*HALF)
            r.reset()
            inner = r(info(gap=.2, s=HALF, direction=d))
            r.reset()
            outer = r(info(gap=.2, s=-HALF, direction=d))
            self.assertGreater(inner, outer)
            self.assertEqual(r.terms['inner'], 0.)

    def test_inner_lane_still_costs_without_an_obstacle(self):
        r = target()
        r(info(s=HALF))
        self.assertEqual(r.terms['inner'], -1.)

    def test_rejects_bad_schedule(self):
        with self.assertRaises(ValueError):
            target(target_start_m=.5, target_full_m=.6)


if __name__ == '__main__':
    unittest.main()
