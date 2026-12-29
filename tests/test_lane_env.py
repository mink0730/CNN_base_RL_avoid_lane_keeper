"""Environment: reset contract, episode mix, obstacles, termination and return assist."""
import math
import unittest
import warnings

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

from rlenv.lane_env import CONFIG, CROP_REGION, LEAN_INFO_KEYS, LaneTask, load_config
from rlenv.observation import OBSERVATION_SHAPE, preprocess, preprocess_crop
from rlenv.obstacle_course import CAR_FRONT_M
from simulator.obstacles import Obstacle
from tests.common import nominal_config

STRAIGHT = dict(direction='ccw', station=2.3, lateral=0., heading=0.)   # long straight ahead


class TaskCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = LaneTask(nominal_config())

    @classmethod
    def tearDownClass(cls):
        cls.task.close()

    def obstacle_ahead(self, gap, width=.20, depth=.10):
        """A box on the straight, its near face `gap` m ahead of the car front."""
        track = self.task.tracks['ccw']
        x, y, yaw = track.pose_at(STRAIGHT['station']+CAR_FRONT_M+gap+depth/2)
        return self.task.course.describe(track, Obstacle('box', x, y, yaw, (depth, width, .15), (.2, .6, .9, 1.)))

    def drive(self, policy, frames=600):
        for _ in range(frames):
            obs, reward, terminated, truncated, info = self.task.step([policy(self.task)])
            if terminated or truncated:
                break
        return reward, info


class ContractTests(TaskCase):
    def test_observation(self):
        obs, info = self.task.reset(seed=0)
        self.assertEqual((obs['image'].shape, obs['image'].dtype), (OBSERVATION_SHAPE, np.uint8))
        self.assertEqual((obs['sonar'].shape, obs['sonar'].dtype), ((9,), np.float32))
        np.testing.assert_array_equal(obs['image'][..., :3], obs['image'][..., 6:])      # reset repeats frame 0
        self.assertEqual((info['frame'], info['time'], info['pwm'], info['applied']), (0, 0., None, (0., 0.)))
        after, *_ = self.task.step([0.])
        np.testing.assert_array_equal(after['image'][..., :6], obs['image'][..., 3:])   # oldest frame shifted out

    def test_direction_input(self):
        for direction, value in (('ccw', 1.), ('cw', -1.)):
            obs, _ = self.task.reset(seed=0, options=dict(direction=direction))
            self.assertEqual(obs['sonar'][8], value)

    def test_seeded_reset_is_reproducible(self):
        task = LaneTask(CONFIG)          # with every randomization on
        runs = []
        try:
            for _ in range(2):
                task.reset(seed=123)
                for a in (.3, -.2, .5):
                    obs, _, _, _, info = task.step([a])
                runs.append((obs, info['x'], info['y'], task.start, task.conditions, [o.world for o in task.obstacles]))
        finally:
            task.close()
        np.testing.assert_array_equal(runs[0][0]['image'], runs[1][0]['image'])
        np.testing.assert_array_equal(runs[0][0]['sonar'], runs[1][0]['sonar'])
        self.assertEqual(runs[0][1:], runs[1][1:])

    def test_reset_clears_internal_state(self):
        self.task.reset(seed=1)
        for _ in range(20):
            self.task.step([1.])
        _, info = self.task.reset(seed=2, options=dict(STRAIGHT))
        sim = self.task.sim
        self.assertEqual(sim.time, 0.)
        np.testing.assert_array_equal(sim.motor.activation, 0)
        self.assertEqual((self.task.driver.pending, self.task.driver.writes, self.task.distance), ([], [], 0.))
        self.assertLess(abs(info['speed']), 1e-3)
        self.assertLess(abs(info['cte']), 2e-3)

    def test_crop_render_matches_full_frame(self):
        self.task.reset(seed=4)
        full, crop = self.task.camera_frame(), self.task.camera_frame(CROP_REGION)
        top, bottom, left, right = CROP_REGION
        np.testing.assert_array_equal(crop, full[top:bottom, left:right])
        np.testing.assert_array_equal(preprocess_crop(crop), preprocess(full))

    def test_hsv_input_has_four_colors(self):
        task = LaneTask(nominal_config(observation=dict(hsv=True)), sim=self.task.sim)
        obs, _ = task.reset(seed=0)
        self.assertLessEqual(len(np.unique(obs['image'][..., :3].reshape(-1, 3), axis=0)), 4)

    def test_lean_info(self):
        lean = LaneTask(nominal_config(), sim=self.task.sim, lean_info=True)
        self.assertEqual(set(lean.reset(seed=0)[1]), set(LEAN_INFO_KEYS))
        self.assertEqual(set(lean.step([0.])[4]), set(LEAN_INFO_KEYS))

    def test_every_config_loads(self):
        for path in sorted(CONFIG.parent.glob('*.json')):
            if not path.name.startswith('vehicle'):
                with self.subTest(path.name):
                    LaneTask(load_config(path), sim=self.task.sim).reset(seed=0)

    def test_nonfinite_action(self):
        self.task.reset(seed=0)
        with self.assertRaises(ValueError):
            self.task.step([math.nan])

    def test_gymnasium_checker(self):
        env = gym.make('RaspbotLane-v0', render_mode='rgb_array')
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                check_env(env.unwrapped)
            env.reset(seed=0)
            self.assertEqual(env.render().shape, (540, 960, 3))
        finally:
            env.close()


class EpisodeMixTests(TaskCase):
    def test_starts_and_obstacles(self):
        n, count = 250, dict(inner=0, recovery=0, cw=0, normal=0, obstacle=0, hidden=0)
        for seed in range(n):
            _, info = self.task.reset(seed=seed)
            start = self.task.start
            count['cw'] += start['direction'] == 'cw'
            if start['inner_start'] or start['recovery_start']:
                count['inner' if start['inner_start'] else 'recovery'] += 1
                self.assertEqual((info['lane'], info['obstacle_count']), ('inner', 0))
                continue
            count['normal'] += 1
            self.assertEqual(info['lane'], 'outer')
            count['obstacle'] += info['obstacle_count']
            count['hidden'] += info['hidden']
            self.assertTrue(info['sonar_cue'])                       # training obstacles are always sensed in time
        self.assertAlmostEqual(count['cw']/n, .5, delta=.1)
        self.assertAlmostEqual(count['inner']/n, .2, delta=.08)
        self.assertAlmostEqual(count['recovery']/n, .15, delta=.08)
        self.assertAlmostEqual(count['obstacle']/count['normal'], .7, delta=.12)
        self.assertAlmostEqual(count['hidden']/count['obstacle'], .5, delta=.15)


class ObstacleTests(TaskCase):
    def test_head_on_collision(self):
        self.task.reset(seed=0, options=dict(STRAIGHT, obstacles=[self.obstacle_ahead(.4)], hidden=False))
        reward, info = self.drive(lambda task: 0.)
        self.assertEqual(info['end_reason'], 'collision')
        self.assertLess(reward, -15)
        self.assertTrue(info['sonar_saw_obstacle'])

    def test_hidden_obstacle_is_invisible_to_the_camera_only(self):
        frames, sonar = {}, {}
        for case, obstacles, hidden in (('none', False, False), ('visible', [self.obstacle_ahead(.25)], False),
                                        ('hidden', [self.obstacle_ahead(.25)], True)):
            obs, _ = self.task.reset(seed=1, options=dict(STRAIGHT, obstacles=obstacles, hidden=hidden))
            frames[case], sonar[case] = self.task.camera_frame(CROP_REGION).astype(int), obs['sonar']
        np.testing.assert_array_equal(frames['hidden'], frames['none'])
        self.assertGreater((np.abs(frames['visible']-frames['none']).sum(-1) > 30).sum(), 500)
        np.testing.assert_allclose(sonar['hidden'][:6], sonar['visible'][:6], atol=.03)
        self.assertEqual((sonar['visible'][3], sonar['none'][3]), (1., 0.))

    def test_yellow_line_may_be_crossed_white_line_may_not(self):
        self.task.reset(seed=3, options=dict(STRAIGHT, obstacles=False))
        lanes = [self.task.step([.6])[4]['lane'] for _ in range(60)]
        self.assertIn('inner', lanes)
        self.task.reset(seed=3, options=dict(STRAIGHT, obstacles=False))
        reward, info = self.drive(lambda task: -.6)
        self.assertEqual(info['end_reason'], 'off_road')
        self.assertLess(reward, -8)

    def test_gap_is_measured_from_the_car_front(self):
        _, info = self.task.reset(seed=0, options=dict(STRAIGHT, obstacles=[self.obstacle_ahead(.8)], hidden=True))
        self.assertAlmostEqual(info['gap_ahead'], .8, delta=.01)
        self.assertEqual((info['passed'], info['hidden']), (0, True))

    def test_a_scripted_driver_can_pass_and_return(self):
        """Swerve with the ground-truth gap, return with the teacher: the course is solvable."""
        def driver(task):
            s, side = task.state, 1. if task.track.direction == 'ccw' else -1.
            if any(o['gap_ahead'] < .6 and o['behind'] < .1 for o in s['obstacles']):
                error = side*.27-s['cte']                            # aim at the inner lane center
                return float(np.clip(8*error-3*s['heading_error'], -1, 1))
            return task.assist()['teacher']
        self.task.reset(seed=0, options=dict(STRAIGHT, obstacles=[self.obstacle_ahead(1.)]))
        _, info = self.drive(driver, 240)
        self.assertIsNone(info['end_reason'])
        self.assertEqual((info['passed'], info['lane']), (1, 'outer'))


class ReturnAssistTests(TaskCase):
    def test_teacher_brings_the_car_back_from_the_inner_lane(self):
        task = self.task
        for d in ('ccw', 'cw'):
            for station in (0., 1.3, 2.6):
                lateral = -task.inner_tracks[d].metrics(*task.tracks[d].pose_at(station))['cte']
                _, info = task.reset(seed=1, options=dict(direction=d, station=station, heading=0., lateral=lateral,
                                                          obstacles=False))
                frames = 0
                while info['lane'] == 'inner':
                    self.assertEqual(info['assist'], 1.)
                    _, _, terminated, _, info = task.step([info['teacher']])
                    self.assertFalse(terminated)
                    frames += 1
                self.assertEqual(info['assist'], 0.)
                self.assertLess(frames, 90)

    def test_gate(self):
        task = self.task
        task.reset(seed=3, options=dict(lateral=0., obstacles=False))
        far, near = dict(passed=False, behind=-2., gap_ahead=1.5), dict(passed=False, behind=-1., gap_ahead=.8)
        just_passed, passed = dict(passed=True, behind=.1, gap_ahead=-.3), dict(passed=True, behind=.3, gap_ahead=-.5)
        for obstacles, want in (([], 1.), ([far], 1.), ([near], 0.), ([just_passed], 0.), ([passed], 1.), ([passed, near], 0.)):
            task.state = dict(task.state, lane='inner', cte=.3, heading_error=0., obstacles=obstacles)
            self.assertEqual(task.assist()['assist'], want, obstacles)
        self.assertEqual(task.assist()['teacher'], -1.)              # left of the outer lane: turn right
        task.state = dict(task.state, lane='outer', obstacles=[])
        self.assertEqual(task.assist()['assist'], 0.)


if __name__ == '__main__':
    unittest.main()
