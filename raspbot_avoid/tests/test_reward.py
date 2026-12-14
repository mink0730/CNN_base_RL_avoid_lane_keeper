"""Step 7 reward: forward gate, orientation shape, symmetry, smoothness, termination."""
import math
import unittest

from rlenv.reward import LaneReward, leaky_cosine_reward

STEP = .33/30          # progress of one frame at the reference speed


def info(progress=STEP, cte=0., heading=0., action=0., end=None):
    return dict(progress=progress, cte=cte, heading_error=heading, action=action, end_reason=end)


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.r = LaneReward()

    def test_centered_and_aligned_at_reference_speed_is_one(self):
        self.assertAlmostEqual(self.r(info()), 1.)
        self.assertAlmostEqual(self.r(info(progress=3*STEP)), 1.)        # no bonus for speed

    def test_no_positive_reward_without_forward_progress(self):
        self.assertEqual(self.r(info(progress=0.)), 0.)                  # perfectly aligned, not moving
        self.assertAlmostEqual(self.r(info(progress=STEP/2)), .5)        # proportional to progress
        self.assertLess(self.r(info(progress=-STEP)), 0.)                # backwards along the lane
        for progress in (-STEP, 0., STEP/4, STEP):                       # never positive when misaligned
            self.r.reset()
            self.assertLessEqual(self.r(info(progress=progress, heading=math.radians(90))), 0.)

    def test_misalignment_is_penalized_even_when_stopped(self):
        self.assertLess(self.r(info(progress=0., heading=math.radians(80))), 0.)

    def test_target_heading_points_back_to_center(self):
        # 7 cm left of center: facing 30 deg right (toward center) is ideal, straight is worse
        best = self.r.orientation(.07, -math.radians(30))
        self.assertAlmostEqual(best, 1.)
        self.assertGreater(best, self.r.orientation(.07, 0.))
        self.assertGreater(self.r.orientation(.07, 0.), self.r.orientation(.07, math.radians(30)))
        self.assertAlmostEqual(self.r.orientation(.03, .1), self.r.orientation(-.03, -.1))   # mirror symmetric

    def test_leaky_cosine_is_continuous_and_decreasing_outside(self):
        phi = math.radians(10)
        self.assertAlmostEqual(leaky_cosine_reward(phi*(1-1e-9), phi), 0., places=6)
        self.assertAlmostEqual(leaky_cosine_reward(phi, phi), 0.)
        self.assertLess(leaky_cosine_reward(3*phi, phi), leaky_cosine_reward(2*phi, phi))

    def test_smoothness_and_reset(self):
        self.r(info(action=-1.))
        self.assertAlmostEqual(self.r(info(action=1.)), 1.-.2*4)       # bang-bang: 0.2*2^2
        self.assertAlmostEqual(self.r(info(action=1.04)), 1.-.2*.04**2)   # small correction ~free
        self.r.reset()
        self.assertAlmostEqual(self.r(info(action=1.)), 1.)              # no carry-over across episodes

    def test_termination_penalty_only_on_failure(self):
        self.assertAlmostEqual(self.r(info(end='left_lane')), -9.)
        self.r.reset()
        self.assertAlmostEqual(self.r(info(end='time_limit')), 1.)


if __name__ == '__main__':
    unittest.main()
