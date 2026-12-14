"""O-7 split reward: w_lane*R_lane + w_avoid*R_avoid (rlenv.reward.SplitReward, avoid_reward mode "split")."""
import json
import math
import unittest
from pathlib import Path

from rlenv.lane_env import CONFIG, load_config
from rlenv.obstacle_course import CAR_WIDTH_M
from rlenv.reward import AvoidReward, LaneReward, SplitReward

CFG = load_config(Path(CONFIG).parent/'avoid_env_split.json')
LANE = .27       # outer lane center to inner lane center (about)


def info(s=0., gap=math.inf, offset=0., half_across=.1, passed=False, direction='ccw', heading=0., end=None, a=0.):
    """s = car lateral position toward the yellow line from the outer lane center (m)."""
    side = 1. if direction == 'ccw' else -1.
    obstacles = [] if math.isinf(gap) else [dict(gap_ahead=gap, behind=-1., passed=passed, offset=offset,
                                                  half_across=half_across)]
    return dict(progress=.011, cte=side*s, heading_error=heading, obstacles=obstacles, end_reason=end,
                action=a, direction=direction, lane='inner' if s > LANE/2 else 'outer')


def split(**over):
    cfg = json.loads(json.dumps(CFG))
    cfg['avoid_reward']['split'].update(over)
    return AvoidReward.from_config(cfg)


class SplitRewardTests(unittest.TestCase):
    def test_mode_selects_class_and_ignores_free_window_keys(self):
        r = split()
        self.assertIsInstance(r, SplitReward)
        self.assertEqual((r.w_lane, r.w_avoid, r.collision_penalty), (1., 1.5, 20.))
        self.assertIn('free_distance_m', CFG['avoid_reward'])          # inherited, not passed on

    def test_no_obstacle_is_lane_reward_plus_avoid_weight(self):
        lane = LaneReward.from_config(CFG)
        for s in (0., .05, LANE):
            r = split()
            self.assertAlmostEqual(r(info(s=s)), lane(info(s=s))+r.w_avoid)
            self.assertEqual(r.terms['avoid'], 1.)

    def test_blocked_path_ramp(self):
        r = split()
        for gap, want in ((1.5, 1.), (1., 1.), (.65, .5), (.3, 0.), (-.1, 0.)):
            self.assertAlmostEqual(r.avoid_score(info(gap=gap)), want)
        self.assertEqual(r.avoid_score(info(gap=.3, passed=True)), 1.)

    def test_clear_path_both_directions(self):
        r = split()
        clear = .1+CAR_WIDTH_M/2+.03
        for d in ('ccw', 'cw'):
            self.assertEqual(r.avoid_score(info(s=clear+.001, gap=.3, direction=d)), 1.)
            self.assertEqual(r.avoid_score(info(s=clear-.01, gap=.3, direction=d)), 0.)
            # moving away from the yellow line does not clear an obstacle offset toward the outside
            self.assertEqual(r.avoid_score(info(s=-.05, gap=.3, offset=-.05, direction=d)), 0.)

    def test_failure_costs(self):
        r = split()
        base = split()(info())
        self.assertAlmostEqual(r(info(end='collision'))-base, -20.)
        for reason in ('off_road', 'wrong_way', 'left_lane'):
            self.assertAlmostEqual(split()(info(end=reason))-base, -10.)

    def test_weight_inequality(self):
        r = split()
        inner = r.orientation(LANE, 0.)
        self.assertLess(inner, .2)
        # no obstacle: outer lane better; blocked in front: inner lane better
        self.assertGreater(split()(info(s=0.)), split()(info(s=LANE)))
        self.assertGreater(split()(info(s=LANE, gap=.3)), split()(info(s=0., gap=.3)))

    def test_bad_parameters(self):
        for over in (dict(avoid_end_m=1.2), dict(avoid_weight=-1.), dict(lateral_margin_m=-.1)):
            with self.assertRaises(ValueError):
                split(**over)


if __name__ == '__main__':
    unittest.main()
