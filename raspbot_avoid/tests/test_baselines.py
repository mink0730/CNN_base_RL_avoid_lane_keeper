"""Step 6: evaluation protocol is fixed and reproducible; baselines order as expected."""
import unittest

from training.baselines import Constant, LanePD, PurePursuit, episode_starts, evaluate, run_episode
from rlenv.lane_env import LaneTask


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = LaneTask()

    @classmethod
    def tearDownClass(cls):
        cls.task.close()

    def test_evaluation_starts_are_fixed_and_balanced(self):
        a = episode_starts(self.task, 40, 2026)
        self.assertEqual(a, episode_starts(self.task, 40, 2026))
        self.assertNotEqual(a, episode_starts(self.task, 40, 9000, spread=False))
        directions = [s['options']['direction'] for s in a]
        self.assertEqual((directions.count('ccw'), directions.count('cw')), (20, 20))
        stations = sorted(s['options']['station'] for s in a if s['options']['direction'] == 'ccw')
        length = self.task.tracks['ccw'].length
        self.assertAlmostEqual(stations[0], length/40, places=9)        # evenly spread over the lap
        self.assertAlmostEqual(stations[-1], length*39/40, places=9)

    def test_episode_is_reproducible(self):
        start = episode_starts(self.task, 2, 2026)[1]
        self.assertEqual(run_episode(self.task, PurePursuit(), start), run_episode(self.task, PurePursuit(), start))

    def test_ground_truth_beats_straight(self):
        guided, _ = evaluate(self.task, LanePD(), count=4)
        straight, _ = evaluate(self.task, Constant(0.), count=4)
        self.assertEqual(guided['completed'], 4)
        self.assertLess(straight['completed'], 4)
        self.assertGreater(guided['distance_m'], straight['distance_m'])


if __name__ == '__main__':
    unittest.main()
