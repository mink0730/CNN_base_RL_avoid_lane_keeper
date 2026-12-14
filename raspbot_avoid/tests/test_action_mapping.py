"""Action -> integer PWM mapping must be exact, bounded and reproducible in C++."""
import math
import unittest

from rlenv.action_mapping import ActionMapping
from simulator.raspbot_core import RaspbotSim


class ActionMappingTests(unittest.TestCase):
    def test_config_defaults_and_endpoints(self):
        mapping = ActionMapping.from_config()
        self.assertEqual(mapping.to_pwm(0), (70, 70))
        self.assertEqual(mapping.to_pwm(1), (40, 100))    # full left: right wheel faster
        self.assertEqual(mapping.to_pwm(-1), (100, 40))
        self.assertEqual(mapping.to_pwm(5), (40, 100))    # clipped
        self.assertEqual(mapping.to_pwm(-math.inf), (100, 40))

    def test_round_half_up_like_cpp_floor_plus_half(self):
        mapping = ActionMapping(70, 30)
        # 68.5 -> 69 and 71.5 -> 72 (half up); mirrored action mirrors the wheels exactly.
        self.assertEqual(mapping.to_pwm(.05), (69, 72))
        self.assertEqual(mapping.to_pwm(-.05), (72, 69))
        self.assertEqual(ActionMapping(70, 1).to_pwm(.5), (70, 71))  # 69.5 -> 70, 70.5 -> 71
        for i in range(-100, 101):
            left, right = mapping.to_pwm(i/100)
            self.assertIsInstance(left, int)
            self.assertEqual(left, math.floor(70-30*i/100+.5))
            self.assertEqual(right, math.floor(70+30*i/100+.5))

    def test_invalid_actions_and_limits(self):
        mapping = ActionMapping()
        with self.assertRaises(ValueError):
            mapping.to_pwm(math.nan)
        with self.assertRaises(ValueError):
            ActionMapping(70, 80)            # inner wheel would need negative PWM
        with self.assertRaises(ValueError):
            ActionMapping(70, 30, pwm_max=300)

    def test_positive_action_turns_the_car_left(self):
        mapping = ActionMapping.from_config()
        with RaspbotSim() as sim:
            sim.reset(yaw=0.)
            sim.set_command(*mapping.to_normalized(.8))
            sim.step(1.5)
            self.assertGreater(sim.pose()[2], .3)
            self.assertGreater(sim.velocity()[2], 0)


if __name__ == '__main__':
    unittest.main()
