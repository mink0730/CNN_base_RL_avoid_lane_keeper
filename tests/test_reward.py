"""Driving reward (rlenv/reward.py), term by term."""
import math
import unittest

from rlenv.obstacle_course import CAR_WIDTH_M
from rlenv.reward import DrivingReward, leaky_cosine
from tests.common import nominal_config

INNER = .27          # outer to inner lane center, about
FULL_SPEED = .011    # progress per frame at v_ref


def info(s=0., direction='ccw', obstacles=(), **over):
    """s = car offset from the outer lane center toward the yellow line (m)."""
    base = dict(progress=FULL_SPEED, cte=s if direction == 'ccw' else -s, heading_error=0., curvature=0., action=0.,
                obstacles=list(obstacles), end_reason=None, assist=0., direction=direction,
                lane='inner' if s > INNER/2 else 'outer')
    return dict(base, **over)


def obstacle(gap=math.inf, behind=-1., offset=0., half_across=.1):
    return dict(gap_ahead=gap, behind=behind, passed=behind > 0, offset=offset, half_across=half_across)


def reward(**over):
    return DrivingReward.from_config(nominal_config(reward=over))


class LaneTests(unittest.TestCase):
    def test_leaky_cosine(self):
        self.assertAlmostEqual(leaky_cosine(0., 1.), 1.)
        self.assertAlmostEqual(leaky_cosine(1., 1.), 0.)
        self.assertLess(leaky_cosine(2., 1.), 0.)

    def test_centered_car_earns_full_reward_only_when_moving(self):
        r = reward()
        self.assertAlmostEqual(r.lane_term(info()), 1.)
        self.assertAlmostEqual(r.lane_term(info(progress=0.)), 0.)
        self.assertLess(r.lane_term(info(progress=-FULL_SPEED)), 0.)

    def test_heading_back_to_the_center_is_better_than_away(self):
        r = reward()
        self.assertGreater(r.lane_term(info(s=.05, heading_error=-.3)), r.lane_term(info(s=.05, heading_error=.3)))

    def test_directions_are_symmetric(self):
        for s, e in ((.03, .1), (-.06, -.2), (.2, 0.)):
            left = reward()(info(s=s, heading_error=e, curvature=1.))
            right = reward()(info(s=s, heading_error=-e, curvature=-1., direction='cw'))
            self.assertAlmostEqual(left, right)

    def test_smoothness_is_squared_action_change(self):
        r = reward(smooth_weight=1.)
        r(info(action=0.))
        r(info(action=.5))
        self.assertAlmostEqual(r.terms['smooth'], -.25)
        r.reset()
        r(info(action=.5))
        self.assertEqual(r.terms['smooth'], 0.)


class ObstacleTests(unittest.TestCase):
    def test_blocked_path_ramp(self):
        r = reward()
        for gap, want in ((1.5, 1.), (.7, 1.), (.5, .5), (.3, 0.), (-.1, 0.)):
            self.assertAlmostEqual(r.avoid_term(info(obstacles=[obstacle(gap)])), want)
        self.assertEqual(r.avoid_term(info(obstacles=[obstacle(-.5, behind=.1)])), 1.)      # passed
        self.assertEqual(r.avoid_term(info()), 1.)

    def test_clear_path_needs_the_full_width(self):
        r = reward()
        clear = .1+CAR_WIDTH_M/2+.03
        for d in ('ccw', 'cw'):
            self.assertEqual(r.avoid_term(info(s=clear+.001, direction=d, obstacles=[obstacle(.3)])), 1.)
            self.assertEqual(r.avoid_term(info(s=clear-.01, direction=d, obstacles=[obstacle(.3)])), 0.)

    def test_outer_lane_wins_on_a_free_road_and_inner_lane_in_front_of_an_obstacle(self):
        self.assertGreater(reward()(info(s=0.)), reward()(info(s=INNER)))
        blocked = [obstacle(.3)]
        self.assertGreater(reward()(info(s=INNER, obstacles=blocked)), reward()(info(s=0., obstacles=blocked)))

    def test_rear_zone_falls_off_behind_and_to_the_side(self):
        r = reward(rear_penalty=4.)
        edge = .1+CAR_WIDTH_M/2                         # side by side with the obstacle
        def rear(behind, s):
            return r.rear_term(info(s=s, obstacles=[obstacle(-.5, behind=behind)]))
        self.assertAlmostEqual(rear(.125, 0.), -2.)     # back in its path, half way through the zone
        self.assertAlmostEqual(rear(.125, edge+.03), -1.)
        self.assertEqual(rear(.125, edge+.07), 0.)
        self.assertEqual(rear(.3, 0.), 0.)
        self.assertEqual(r.rear_term(info(obstacles=[obstacle(.2)])), 0.)

    def test_failure_costs(self):
        base = reward()(info())
        self.assertAlmostEqual(reward()(info(end_reason='collision'))-base, -20.)
        for reason in ('off_road', 'wrong_way'):
            self.assertAlmostEqual(reward()(info(end_reason=reason))-base, -10.)
        self.assertAlmostEqual(reward()(info(end_reason='time_limit')), base)


class GateTests(unittest.TestCase):
    def terms(self, **kw):
        r = reward()
        r(info(**kw))
        return r.terms

    def test_center_and_curve(self):
        self.assertAlmostEqual(self.terms(s=.04)['center'], -.2)
        self.assertEqual(self.terms(s=.01)['center'], 0.)
        self.assertAlmostEqual(self.terms(s=.04, curvature=1.)['curve'], -2.)
        self.assertEqual(self.terms(s=-.04, curvature=1.)['curve'], 0.)       # outside of the curve
        self.assertEqual(self.terms(s=.04)['curve'], 0.)                      # straight

    def test_off_near_an_obstacle_and_in_the_inner_lane(self):
        for kw in (dict(s=.05, obstacles=[obstacle(.8)]), dict(s=INNER), dict(s=.05, obstacles=[obstacle(-1., behind=.5)])):
            terms = self.terms(curvature=1., **kw)
            self.assertEqual((terms['center'], terms['curve']), (0., 0.))

    def test_inner_penalty_follows_the_assist_gate(self):
        self.assertAlmostEqual(self.terms(s=INNER, assist=1.)['inner'], -1.6)
        self.assertEqual(self.terms(s=INNER, assist=0.)['inner'], 0.)

    def test_total_is_the_sum_of_the_terms(self):
        r = reward()
        self.assertAlmostEqual(r(info(s=.04, curvature=1.)), sum(r.terms.values()))

    def test_bad_parameters(self):
        for over in (dict(avoid_end_m=.8), dict(avoid_weight=-1.), dict(v_ref_mps=0.), dict(rear_length_m=0.)):
            with self.assertRaises(ValueError):
                reward(**over)


if __name__ == '__main__':
    unittest.main()
