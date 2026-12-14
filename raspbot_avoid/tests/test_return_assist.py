"""O-7 return assist: config return_assist (gate + teacher), SplitReward inner_penalty and the
SymmetricPPO imitation term (assist_coef)."""
import unittest
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

from rlenv.lane_env import CONFIG, LaneTask, load_config
from rlenv.reward import SplitReward
from tests.test_direction_input import DirEnv
from training.policy_net import NormalizedSDEPolicy, policy_kwargs
from training.symmetric_ppo import AssistRolloutBuffer, SymmetricPPO, action_mean

ASSIST = Path(CONFIG).parent/'avoid_env_split_dir_assist.json'
SPLIT_DIR = Path(CONFIG).parent/'avoid_env_split_dir.json'


def inner_center(task, direction, station):
    x, y, yaw = task.tracks[direction].pose_at(station)
    return -task.inner_tracks[direction].metrics(x, y, yaw)['cte']


class AssistEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = load_config(ASSIST)
        cfg['randomization']['enabled'] = False
        cls.task = LaneTask(cfg)

    def test_default_off(self):
        cfg = load_config(SPLIT_DIR)
        cfg['randomization']['enabled'] = False
        task = LaneTask(cfg, sim=self.task.sim)
        _, info = task.reset(seed=0)
        _, _, _, _, info = task.step([0.])
        self.assertNotIn('assist', info)
        self.assertEqual(info['reward_terms']['inner'], 0.)

    def test_teacher_brings_the_car_back_from_the_inner_lane(self):
        for d in ('ccw', 'cw'):
            for station in (0., 1.3, 2.6):
                obs, info = self.task.reset(seed=1, options=dict(direction=d, station=station, heading=0., obstacles=False,
                                                                 lateral=inner_center(self.task, d, station)))
                self.assertEqual(info['assist'], 1.)
                back = None
                for t in range(120):
                    obs, r, te, tr, info = self.task.step([info['teacher']])
                    self.assertFalse(te)
                    if info['lane'] == 'outer':
                        back = t
                        self.assertEqual(info['assist'], 0.)
                        break
                    self.assertEqual(info['assist'], 1.)
                    self.assertAlmostEqual(info['reward_terms']['inner'], -1.2)
                self.assertIsNotNone(back, (d, station))
                self.assertLess(back, 90)

    def test_outer_lane_is_never_assisted(self):
        _, info = self.task.reset(seed=2, options=dict(lateral=0., heading=0., obstacles=False))
        self.assertEqual(info['assist'], 0.)
        for _ in range(30):
            _, _, _, _, info = self.task.step([info['teacher']])
            self.assertEqual(info['assist'], 0.)

    def test_gate_logic(self):
        task = self.task
        task.reset(seed=3, options=dict(lateral=0., obstacles=False))
        n = 2*task.sonar_thread.history_size+1
        obs = {'sonar': np.ones(n+2, np.float32)}
        base = dict(task.state, lane='inner', cte=.3, heading_error=0.)
        far = dict(passed=False, behind=-2., gap_ahead=1.5)
        near = dict(passed=False, behind=-1., gap_ahead=.8)
        beside = dict(passed=True, behind=.02, gap_ahead=-.3)
        past = dict(passed=True, behind=.2, gap_ahead=-.5)
        cases = [([], 1.), ([far], 1.), ([near], 0.), ([beside], 0.), ([past], 1.), ([past, near], 0.)]
        for obstacles, want in cases:
            task.state = dict(base, obstacles=obstacles)
            self.assertEqual(task.assist(obs)['assist'], want, obstacles)
        task.state = dict(base, obstacles=[], lane='outer')
        self.assertEqual(task.assist(obs)['assist'], 0.)
        task.state = dict(base, obstacles=[])
        obs['sonar'][n] = .5                       # sonar echo .5*3 s ago
        self.assertEqual(task.assist(obs)['assist'], 1.)                     # seen_min 0 (config)
        task.assist_cfg = dict(task.assist_cfg, seen_min=.9)
        try:
            self.assertEqual(task.assist(obs)['assist'], 0.)
        finally:
            task.assist_cfg = dict(task.assist_cfg, seen_min=0.)
        self.assertEqual(task.assist(obs)['teacher'], -1.)   # cte +.3 (left of the outer center): turn right

    def test_lean_info_and_validation(self):
        cfg = load_config(ASSIST)
        cfg['randomization']['enabled'] = False
        lean = LaneTask(cfg, sim=self.task.sim, lean_info=True)
        _, info = lean.reset(seed=4)
        self.assertIn('assist', info)
        _, _, _, _, info = lean.step([0.])
        self.assertEqual(set(info), {'direction', 'cte', 'distance', 'end_reason', 'assist', 'teacher'})
        bad = dict(cfg, sonar=dict(cfg['sonar'], enabled=False), observation={})
        with self.assertRaises(ValueError):
            LaneTask(bad, sim=self.task.sim)

    def test_inner_penalty(self):
        reward = SplitReward(inner_penalty=1.2, frame_rate_hz=30)
        info = dict(progress=.01, cte=.3, heading_error=0., action=0., end_reason=None, obstacles=[], direction='ccw')
        reward.reset()
        r0 = reward(dict(info, assist=0.))
        reward.reset()
        r1 = reward(dict(info, assist=1.))
        self.assertAlmostEqual(r0-r1, 1.2)
        with self.assertRaises(ValueError):
            SplitReward(inner_penalty=-1.)


class LabelEnv(DirEnv):
    """sonar[0] = step/100 of the returned observation; info labels that observation with
    teacher = sonar[0] and assist on even steps. Episodes of 10 steps."""
    def reset(self, *, seed=None, options=None):
        self.k = 0
        return self.obs(), {}

    def obs(self):
        o = self.observation_space.sample()
        o['sonar'][0] = self.k/100
        return o

    def step(self, action):
        self.k += 1
        o = self.obs()
        return o, 0., self.k >= 10, False, dict(teacher=float(o['sonar'][0]), assist=float(self.k % 2 == 0))


class AssistPPOTests(unittest.TestCase):
    def model(self, env, sym_coef=1., **kw):
        torch.manual_seed(0)
        return SymmetricPPO(NormalizedSDEPolicy, env, policy_kwargs=policy_kwargs(-.5), use_sde=True, n_steps=64,
                            batch_size=32, n_epochs=2, device='cpu', seed=0, sym_coef=sym_coef, direction_input=True, **kw)

    def test_labels_belong_to_their_observation(self):
        m = self.model(LabelEnv(), assist_coef=1.)
        self.assertIsInstance(m.rollout_buffer, AssistRolloutBuffer)
        m.learn(64)
        b = m.rollout_buffer                       # flattened by train()
        step = b.observations['sonar'][:, 0]*100
        assist, teacher = b.assist.flatten(), b.teacher.flatten()
        self.assertGreater(assist.sum(), 10)
        on = assist > .5
        np.testing.assert_allclose(teacher[on], step[on]/100, atol=1e-6)
        np.testing.assert_array_equal(np.round(step[on]) % 2, 0)
        self.assertFalse(on[np.round(step) == 0].any())    # reset observations: no labels

    def test_imitation_pulls_the_mean_to_the_teacher(self):
        class Const(LabelEnv):
            def step(self, action):
                o, r, te, tr, info = super().step(action)
                return o, r, te, tr, dict(info, teacher=.8, assist=1.)
        env = Const()
        m = self.model(env, sym_coef=0., assist_coef=5., assist_until=1.)   # a constant teacher is not mirror-symmetric
        def mu():
            with torch.no_grad():
                return float(action_mean(m.policy, m.policy.obs_to_tensor({k: v for k, v in env.reset()[0].items()})[0])[0, 0])
        before = np.mean([mu() for _ in range(20)])
        m.learn(640)
        after = np.mean([mu() for _ in range(20)])
        self.assertLess(abs(after-.8), abs(before-.8)-.2)

    def test_weight_schedule_and_off(self):
        m = self.model(DirEnv(), assist_coef=2., assist_until=.5)
        m._current_progress_remaining = 1.
        self.assertAlmostEqual(m.assist_weight(), 2.)
        m._current_progress_remaining = .75
        self.assertAlmostEqual(m.assist_weight(), 1.)
        m._current_progress_remaining = .4
        self.assertEqual(m.assist_weight(), 0.)
        plain = self.model(DirEnv())
        self.assertNotIsInstance(plain.rollout_buffer, AssistRolloutBuffer)
        with self.assertRaises(ValueError):
            self.model(DirEnv(), assist_coef=1., assist_until=0.)


if __name__ == '__main__':
    unittest.main()
