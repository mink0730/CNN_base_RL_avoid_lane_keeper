"""Policy network, symmetric PPO, evaluation sets and export."""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO

from rlenv.lane_env import CONFIG, LaneTask, load_config
from rlenv.obstacle_course import ObstacleCourse
from training import evaluate
from training.export_policy import TENSORS, write_policy
from training.policy_net import NormalizedSDEPolicy, SonarFusionExtractor, policy_kwargs
from training.symmetric_ppo import AssistRolloutBuffer, SymmetricPPO, action_mean, mirror_observation
from tests.common import DummyEnv

ROOT = Path(__file__).resolve().parents[1]


def make_model(env=None, **kw):
    torch.manual_seed(0)
    return SymmetricPPO(NormalizedSDEPolicy, env or DummyEnv(), policy_kwargs=policy_kwargs(-.5), use_sde=True, n_steps=64,
                        batch_size=32, n_epochs=2, device='cpu', seed=0, **kw)


def batch(model, n=16):
    rng = np.random.default_rng(0)
    sonar = rng.random((n, 9), dtype=np.float32)
    sonar[:, 8] = rng.choice([-1., 1.], n)
    return model.policy.obs_to_tensor({'image': rng.integers(0, 256, (n, 84, 84, 9), dtype=np.uint8), 'sonar': sonar})[0]


class PolicyNetTests(unittest.TestCase):
    def test_architecture(self):
        policy = make_model().policy
        self.assertTrue(policy.share_features_extractor and policy.normalize_images)
        self.assertEqual(len(policy.mlp_extractor.policy_net), 0)
        shapes = {k: tuple(v.shape) for k, v in policy.state_dict().items()}
        for name, shape in TENSORS:
            self.assertEqual(shapes[name], shape)

    def test_rejects_other_observations(self):
        with self.assertRaises(ValueError):
            SonarFusionExtractor(spaces.Dict(image=DummyEnv.observation_space['image'],
                                             lidar=spaces.Box(0., 1., (8,), np.float32)))

    def test_exploration_noise_does_not_grow_with_the_features(self):
        model = make_model()
        policy, obs = model.policy, batch(model, 1)
        with torch.no_grad():
            for scale in (1., 50.):
                policy.features_extractor.fusion[0].weight.mul_(scale)
                self.assertAlmostEqual(float(policy.get_distribution(obs).distribution.stddev), np.exp(-.5), places=3)


class SymmetricPPOTests(unittest.TestCase):
    def test_mirror(self):
        obs = batch(make_model())
        mirrored = mirror_observation(obs)
        self.assertTrue(torch.equal(mirrored['image'], obs['image'].flip(-1)))
        self.assertTrue(torch.equal(mirrored['sonar'][:, :8], obs['sonar'][:, :8]))
        self.assertTrue(torch.equal(mirrored['sonar'][:, 8], -obs['sonar'][:, 8]))
        self.assertTrue(torch.equal(mirror_observation(mirrored)['sonar'], obs['sonar']))

    def test_symmetry_loss_trains_an_odd_policy(self):
        m = make_model()
        obs = batch(m, 32)
        with torch.no_grad():
            m.policy.action_net.bias.fill_(.5)        # a pure bias is the opposite of symmetric
        before = float(m.symmetry_loss(obs))
        optimizer = torch.optim.Adam(m.policy.parameters(), lr=1e-3)
        for _ in range(100):
            optimizer.zero_grad()
            m.symmetry_loss(obs).backward()
            optimizer.step()
        self.assertGreater(before, .5)
        self.assertLess(float(m.symmetry_loss(obs)), .05*before)

    def test_save_and_reload_as_plain_ppo(self):
        m = make_model()
        m.learn(128)
        self.assertIn('train/symmetry_loss', m.logger.name_to_value)
        with tempfile.TemporaryDirectory() as d:
            m.save(Path(d)/'m.zip')
            loaded = PPO.load(Path(d)/'m.zip', device='cpu')
        obs = batch(m, 4)
        with torch.no_grad():
            self.assertTrue(torch.allclose(action_mean(loaded.policy, obs), action_mean(m.policy, obs)))

    def test_assist_weight_schedule(self):
        m = make_model(assist_coef=1., assist_until=.5, assist_floor=.3)
        for remaining, want in ((1., 1.), (.75, .5), (.6, .3), (0., .3)):
            m._current_progress_remaining = remaining
            self.assertAlmostEqual(m.assist_weight(), want)
        self.assertEqual(make_model().assist_weight(), 0.)
        with self.assertRaises(ValueError):
            make_model(assist_coef=1., assist_until=0.)


class LabelEnv(DummyEnv):
    """sonar[0] = step/100; info labels that observation: teacher = sonar[0], assist on even steps."""
    def observation(self):
        obs = self.observation_space.sample()
        obs['sonar'][0] = self.k/100
        return obs

    def reset(self, *, seed=None, options=None):
        self.k = 0
        return self.observation(), {}

    def step(self, action):
        self.k += 1
        return self.observation(), 0., self.k >= 10, False, dict(teacher=self.k/100, assist=float(self.k % 2 == 0))


class ReturnAssistTests(unittest.TestCase):
    def test_labels_belong_to_their_observation(self):
        m = make_model(LabelEnv(), assist_coef=1.)
        self.assertIsInstance(m.rollout_buffer, AssistRolloutBuffer)
        m.learn(64)
        buffer = m.rollout_buffer                                # flattened by train()
        step, on = buffer.observations['sonar'][:, 0]*100, buffer.assist.flatten() > .5
        self.assertGreater(on.sum(), 10)
        np.testing.assert_allclose(buffer.teacher.flatten()[on], step[on]/100, atol=1e-6)
        np.testing.assert_array_equal(np.round(step[on]) % 2, 0)
        self.assertFalse(on[np.round(step) == 0].any())          # reset observations have no labels

    def test_imitation_pulls_the_mean_to_the_teacher(self):
        class Constant(LabelEnv):
            def step(self, action):
                obs, reward, terminated, truncated, _ = super().step(action)
                return obs, reward, terminated, truncated, dict(teacher=.8, assist=1.)
        m = make_model(Constant(), sym_coef=0., assist_coef=5.)
        obs = batch(m, 20)
        before = float(action_mean(m.policy, obs).mean())
        m.learn(640)
        after = float(action_mean(m.policy, obs).mean())
        self.assertLess(abs(after-.8), abs(before-.8)-.2)


class EvaluateTests(unittest.TestCase):
    COUNTS = dict(visible=3, hidden=2, free=2)

    def test_episode_set_is_fixed_and_straight_driver_fails(self):
        config = load_config(CONFIG)
        nominal, randomized = (evaluate.set_config(config, name) for name in evaluate.SETS)
        self.assertFalse(nominal['randomization']['enabled'] or nominal['sonar_randomization']['enabled'])
        self.assertTrue(randomized['randomization']['enabled'] and randomized['sonar_randomization']['enabled'])
        task = LaneTask(nominal)
        try:
            a, b = evaluate.episode_set(task, self.COUNTS), evaluate.episode_set(task, self.COUNTS)
            self.assertEqual(a, b)
            self.assertEqual([g for g, _ in a], ['visible']*3+['hidden']*2+['free']*2)
            for _, start in a[3:5]:
                track = task.tracks[start['options']['direction']]
                self.assertTrue(all(ObstacleCourse.sonar_cue(track, o, **task.cue_kw) for o in start['options']['obstacles']))
            summary, episodes = evaluate.evaluate(task, lambda obs, info, task: 0., self.COUNTS)
        finally:
            task.close()
        self.assertEqual(len(episodes), 7)
        self.assertEqual(sum(summary[g]['success'] for g in evaluate.GROUPS), 0)
        self.assertTrue(evaluate.line('nominal', summary).startswith('nominal: visible 0/3'))


class ReleasedModelTests(unittest.TestCase):
    def test_bin_files_match_the_models(self):
        for name in ('avoid', 'avoid_hsv'):
            model = PPO.load(ROOT/f'models/{name}.zip', device='cpu')
            with tempfile.TemporaryDirectory() as d:
                write_policy(model.policy, Path(d)/'p.bin')
                data = (Path(d)/'p.bin').read_bytes()
            self.assertEqual(data[:8]+data[8:12], b'RBPOLv02'+struct.pack('<I', len(TENSORS)))
            self.assertEqual(data, (ROOT/f'models/{name}.bin').read_bytes())


if __name__ == '__main__':
    unittest.main()
