"""O-3: obstacle scenario in the environment (configs/avoid_env.json)."""
import math
import unittest
from pathlib import Path

import numpy as np

from rlenv.lane_env import CONFIG, CROP_REGION, LaneTask, load_config
from rlenv.obstacle_course import CAR_FRONT_M
from simulator.obstacles import Obstacle

AVOID = Path(CONFIG).parent/'avoid_env.json'
STRAIGHT = dict(direction='ccw', station=2.3, lateral=0., heading=0.)   # long straight ahead


class AvoidEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = LaneTask(AVOID)

    @classmethod
    def tearDownClass(cls):
        cls.task.close()

    def obstacle_ahead(self, gap, width=.20, depth=.10, offset=0.):
        """A box on the straight, its near face `gap` m ahead of the car front."""
        t = self.task
        track = t.tracks['ccw']
        x, y, yaw = track.pose_at(STRAIGHT['station']+CAR_FRONT_M+gap+depth/2, offset)
        return t.course.describe(track, Obstacle('box', x, y, yaw, (depth, width, .15), (.2, .6, .9, 1.)))

    def test_config_extends_lane_baseline(self):
        base, avoid = load_config(CONFIG), load_config(AVOID)
        self.assertEqual(avoid['episode']['max_frames'], 600)
        self.assertTrue(avoid['obstacles']['enabled'] and avoid['sonar']['enabled'])
        self.assertFalse(base['obstacles']['enabled'] or base['sonar']['enabled'])
        self.assertEqual(avoid['reward'], base['reward'])                       # untouched keys inherited
        self.assertEqual(avoid['obstacles']['depth_m'], base['obstacles']['depth_m'])
        self.assertEqual(self.task.max_frames, 600)

    def test_episode_mix(self):
        counts = np.zeros(4)
        for seed in range(300):
            _, info = self.task.reset(seed=seed)
            cue = info['obstacle_count'] > 0 and info['sonar_cue']
            counts += [info['obstacle_count'] > 0, info['hidden'], cue, 1]
            self.assertTrue(cue or not info['hidden'])       # hide_requires_cue on in avoid_env.json
        self.assertAlmostEqual(counts[0]/counts[3], .7, delta=.07)
        self.assertAlmostEqual(counts[1]/counts[2], .5, delta=.1)

    def test_require_cue_curriculum(self):
        cfg = load_config(Path(CONFIG).parent/'avoid_env_cue.json')
        self.assertTrue(cfg['obstacles']['require_cue'])
        task = LaneTask(cfg, sim=self.task.sim)
        counts = np.zeros(2)
        for seed in range(200):
            _, info = task.reset(seed=seed)
            if info['obstacle_count']:
                counts += [1, info['sonar_cue']]
        self.assertEqual(counts[0], counts[1])                       # every obstacle has the cue
        self.assertAlmostEqual(counts[0]/200, .7, delta=.1)          # obstacle episodes still ~70 %

    def test_hide_requires_cue_switch_off(self):
        cfg = load_config(AVOID)
        cfg['obstacles'] = dict(cfg['obstacles'], hide_requires_cue=False)
        task = LaneTask(cfg, sim=self.task.sim)
        counts = np.zeros(3)
        for seed in range(200):
            _, info = task.reset(seed=seed)
            if info['obstacle_count']:
                counts += [info['hidden'], info['hidden'] and not info['sonar_cue'], 1]
        self.assertAlmostEqual(counts[0]/counts[2], .5, delta=.1)            # unconditional
        self.assertGreater(counts[1], 0)                                      # incl. late-cue ones

    def test_seeded_reset_repeats(self):
        a = self.task.reset(seed=11)[1]
        placed = [o.world for o in self.task.obstacles]
        b = self.task.reset(seed=11)[1]
        self.assertEqual(placed, [o.world for o in self.task.obstacles])
        self.assertEqual((a['hidden'], a['obstacle_count']), (b['hidden'], b['obstacle_count']))

    def test_head_on_collision_terminates_with_penalty(self):
        t = self.task
        t.reset(seed=0, options=dict(STRAIGHT, obstacles=[self.obstacle_ahead(.4)], hidden=False))
        for _ in range(200):
            _, reward, terminated, truncated, info = t.step([0.])
            if terminated or truncated:
                break
        self.assertEqual(info['end_reason'], 'collision')
        self.assertLess(reward, -9)
        self.assertTrue(info['sonar_saw_obstacle'])
        self.assertLess(info['min_clearance'], .005)

    def test_hidden_obstacle_is_invisible_to_the_camera_only(self):
        t = self.task
        frames, sonar = {}, {}
        for case, obstacles, hidden in (('none', False, False), ('visible', None, False), ('hidden', None, True)):
            obs = t.reset(seed=1, options=dict(STRAIGHT, obstacles=obstacles if obstacles is False else [self.obstacle_ahead(.25)],
                                                hidden=hidden))[0]
            frames[case] = t.camera_frame(CROP_REGION).astype(int)
            sonar[case] = obs['sonar']
        self.assertTrue(np.array_equal(frames['hidden'], frames['none']))
        self.assertGreater((np.abs(frames['visible']-frames['none']).sum(-1) > 30).sum(), 500)
        np.testing.assert_allclose(sonar['hidden'][:6], sonar['visible'][:6], atol=.02)
        self.assertEqual(sonar['visible'][3], 1.)                              # in range
        self.assertEqual(sonar['none'][3], 0.)

    def test_yellow_line_may_be_crossed_white_lines_may_not(self):
        t = self.task
        for direction, steer in (('ccw', 1.), ('cw', -1.)):
            t.reset(seed=3, options=dict(STRAIGHT, direction=direction, obstacles=False))
            lanes = []
            for _ in range(200):
                _, _, terminated, _, info = t.step([steer])
                lanes.append(info['lane'])
                if terminated:
                    break
            self.assertIn('inner', lanes)                    # crossed the yellow line, still running
            self.assertNotEqual(info['end_reason'], 'left_lane')
        t.reset(seed=3, options=dict(STRAIGHT, obstacles=False))
        for _ in range(200):
            _, reward, terminated, _, info = t.step([-1.])  # toward the outer white line
            if terminated:
                break
        self.assertEqual(info['end_reason'], 'off_road')
        self.assertLess(info['outer_white_margin'], 0.)
        self.assertLess(reward, -9)

    def test_gap_and_passed_follow_the_car(self):
        t = self.task
        _, info = t.reset(seed=0, options=dict(STRAIGHT, obstacles=[self.obstacle_ahead(.8)], hidden=True))
        self.assertAlmostEqual(info['gap_ahead'], .8, delta=.01)
        self.assertEqual(info['passed'], 0)
        self.assertTrue(info['hidden'])

    def test_sonar_cue_straight_vs_past_a_curve(self):
        t = self.task
        self.assertTrue(t.course.sonar_cue(t.tracks['ccw'], self.obstacle_ahead(.8)))
        track = t.tracks['ccw']
        cues = []
        for station in np.arange(0, track.length, .05):
            x, y, yaw = track.pose_at(station)
            o = t.course.describe(track, Obstacle('box', x, y, yaw, (.1, .2, .15)))
            approach = [abs(track.curvature[track.center.locate((station-d) % track.length)[0]]) for d in np.arange(.3, 1., .05)]
            cues.append((t.course.sonar_cue(track, o), max(approach)))
        self.assertTrue(all(c for c, k in cues if k < 1e-6))              # straight approach: always seen
        self.assertTrue(any(not c for c, k in cues))                        # just past a curve: not
        self.assertTrue(all(k > 0 for c, k in cues if not c))

    def test_no_obstacle_episode_has_no_ground_truth_obstacle(self):
        _, info = self.task.reset(seed=0, options=dict(STRAIGHT, obstacles=False))
        self.assertEqual(info['obstacle_count'], 0)
        self.assertFalse(info['hidden'])
        self.assertTrue(math.isinf(info['gap_ahead']))
        self.assertEqual(info['lane'], 'outer')


if __name__ == '__main__':
    unittest.main()
