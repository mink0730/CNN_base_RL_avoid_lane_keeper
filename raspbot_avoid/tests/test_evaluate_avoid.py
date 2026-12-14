"""O-7: obstacle-avoidance evaluation sets (training/evaluate_avoid.py)."""
import unittest

from rlenv.lane_env import LaneTask, load_config
from rlenv.obstacle_course import ObstacleCourse
from training import evaluate_avoid as ev

COUNTS = dict(visible=3, hidden=2, free=2)


class EvaluateAvoidTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(ev.CONFIG)
        cls.task = LaneTask(ev.set_config(cls.config, 'nominal'))

    @classmethod
    def tearDownClass(cls):
        cls.task.close()

    def test_set_configs(self):
        n, r = ev.set_config(self.config, 'nominal'), ev.set_config(self.config, 'randomized')
        self.assertFalse(n['randomization']['enabled'] or n['sonar_randomization']['enabled'])
        self.assertTrue(r['randomization']['enabled'] and r['sonar_randomization']['enabled'])
        self.assertTrue(self.config['sonar_randomization']['enabled'])          # source untouched

    def test_episode_set_is_fixed_and_grouped(self):
        a, b = ev.episode_set(self.task, COUNTS), ev.episode_set(self.task, COUNTS)
        self.assertEqual([g for g, _ in a], ['visible']*3+['hidden']*2+['free']*2)
        self.assertEqual([s['seed'] for _, s in a], [s['seed'] for _, s in b])
        for (group, start), (_, other) in zip(a, b):
            o = start['options']
            self.assertEqual(o['hidden'], group == 'hidden')
            if group == 'free':
                self.assertFalse(o['obstacles'])
                continue
            self.assertEqual(o['obstacles'], other['options']['obstacles'])
            if group == 'hidden':
                track = self.task.tracks[o['direction']]
                self.assertTrue(all(ObstacleCourse.sonar_cue(track, x) for x in o['obstacles']))

    def test_straight_driver_hits_and_free_episodes_complete(self):
        summary, episodes = ev.evaluate(self.task, lambda obs, info, task: 0., COUNTS)
        self.assertEqual(summary['free']['episodes'], 2)
        for e in episodes:
            self.assertIn(e['end_reason'], ('time_limit', 'collision', 'off_road', 'wrong_way'))
            if e['group'] != 'free':
                self.assertFalse(e['success'] and e['end_reason'] != 'time_limit')
        self.assertIn('inner_fraction', summary['free'])
        self.assertIn('swerve_gap_m', summary['visible'])
        self.assertTrue(ev.line('nominal', summary).startswith('nominal: visible'))

    def test_ground_truth_avoider_succeeds(self):
        from tools.validate_avoid_reward import GroundTruthAvoid
        summary, _ = ev.evaluate(self.task, GroundTruthAvoid(start=.8), dict(visible=3, hidden=1))
        self.assertEqual(summary['visible']['success'], 3)
        self.assertEqual(summary['hidden']['success'], 1)


if __name__ == '__main__':
    unittest.main()
