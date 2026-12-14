"""O-7: potential-based shaping on top of the free-window avoid reward (AvoidReward potential_scale)."""
import json
import math
import unittest
from pathlib import Path

from rlenv.lane_env import CONFIG, load_config
from rlenv.reward import AvoidReward

CFG = load_config(Path(CONFIG).parent/'avoid_env.json')
HALF = .15     # lane half width of the synthetic road


def info(gap=math.inf, behind=-1., s=-HALF, end=None, a=0.):
    """s = yellow_offset (chassis center past the yellow line, + = inner lane)."""
    obstacles = [] if math.isinf(gap) else [dict(gap_ahead=gap, behind=behind, passed=behind > 0)]
    return dict(progress=.011, cte=s+HALF, heading_error=0., lane='inner' if s > 0 else 'outer',
                obstacles=obstacles, clearance=math.inf, end_reason=end, action=a, yellow_offset=s,
                outer_white_margin=2*HALF+s, inner_white_margin=2*HALF-s)


def shaped(scale, gamma=1.):
    cfg = json.loads(json.dumps(CFG))
    cfg['avoid_reward'].update(potential_scale=scale, potential_gamma=gamma)
    return AvoidReward.from_config(cfg)


class PotentialShapingTests(unittest.TestCase):
    def test_lateral_position(self):
        lp = AvoidReward.lateral_position
        self.assertAlmostEqual(lp(info(s=-HALF)), 0.)
        self.assertAlmostEqual(lp(info(s=0.)), .5)
        self.assertAlmostEqual(lp(info(s=-.3)), 0.)      # clipped beyond the outer center

    def test_zero_scale_changes_nothing(self):
        base, off = AvoidReward.from_config(CFG), shaped(0.)
        for i in (info(), info(gap=.5, s=0.), info(gap=.5, s=.1, end='collision')):
            self.assertEqual(base(i), off(i))
            self.assertEqual(off.terms['shaping'], 0.)

    def test_moving_in_inside_the_window_pays_and_outside_does_not(self):
        r = shaped(4.)
        r(info(gap=.8))
        r(info(gap=.75, s=-.05))
        self.assertGreater(r.terms['shaping'], 0)
        r = shaped(4.)
        r(info())
        r(info(s=-.05))                       # no obstacle near: lam 1, no potential
        self.assertEqual(r.terms['shaping'], 0.)

    def test_sums_to_end_minus_start(self):
        """gamma 1: in-out weaving inside the window earns nothing net."""
        r = shaped(4.)
        total = 0.
        path = [info(gap=.9), info(gap=.8, s=0.), info(gap=.7, s=-HALF), info(gap=.6, s=0.),
                info(gap=.5, s=-HALF), info(gap=.4, s=.1), info(gap=.3, s=-HALF)]
        for i in path:
            r(i)
            total += r.terms['shaping']
        self.assertAlmostEqual(total, 0.)

    def test_failure_end_has_zero_potential(self):
        r = shaped(4.)
        r(info(gap=.5, s=HALF))
        r(info(gap=.4, s=HALF, end='collision'))
        self.assertAlmostEqual(r.terms['shaping'], -4.)

    def test_reset_clears_potential(self):
        r = shaped(4.)
        r(info(gap=.5, s=HALF))
        r.reset()
        r(info(gap=.5, s=HALF))
        self.assertAlmostEqual(r.terms['shaping'], 4.)

    def test_rejects_bad_parameters(self):
        with self.assertRaises(ValueError):
            shaped(-1.)
        with self.assertRaises(ValueError):
            shaped(1., gamma=0.)


if __name__ == '__main__':
    unittest.main()
