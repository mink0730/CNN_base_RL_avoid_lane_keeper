"""O-7 direction input: observation.direction_input, its mirror and the weight widening."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

from rlenv.lane_env import CONFIG, LaneTask, RaspbotLaneEnv, load_config
from tests.test_policy_net import DictEnv
from training.policy_net import NormalizedSDEPolicy, load_widened, policy_kwargs
from training.symmetric_ppo import SymmetricPPO, action_mean, mirror_observation

SPLIT_DIR = Path(CONFIG).parent/'avoid_env_split_dir.json'


class DirEnv(DictEnv):
    observation_space = spaces.Dict(image=spaces.Box(0, 255, (84, 84, 9), np.uint8),
                                    sonar=spaces.Box(np.append(np.zeros(8), -1.).astype(np.float32),
                                                     np.ones(9, np.float32), dtype=np.float32))


def model(env, seed=0):
    torch.manual_seed(seed)
    return SymmetricPPO(NormalizedSDEPolicy, env, policy_kwargs=policy_kwargs(-.5), use_sde=True, n_steps=64,
                        batch_size=32, n_epochs=2, device='cpu', seed=seed, sym_coef=1.,
                        direction_input=env.observation_space['sonar'].shape[0] == 9)


class DirectionObservationTests(unittest.TestCase):
    def test_last_sonar_element_is_the_direction(self):
        cfg = load_config(SPLIT_DIR)
        cfg['randomization']['enabled'] = False
        task = LaneTask(cfg)
        for d, sign in (('ccw', 1.), ('cw', -1.)):
            obs, _ = task.reset(seed=0, options=dict(direction=d, obstacles=False))
            self.assertEqual(obs['sonar'].shape, (9,))
            self.assertEqual(obs['sonar'].dtype, np.float32)
            self.assertEqual(obs['sonar'][-1], sign)
            obs, *_ = task.step([0.])
            self.assertEqual(obs['sonar'][-1], sign)

    def test_space_and_default_off(self):
        env = RaspbotLaneEnv(SPLIT_DIR)
        box = env.observation_space['sonar']
        self.assertEqual(box.shape, (9,))
        self.assertEqual((box.low[-1], box.high[-1]), (-1., 1.))
        obs, _ = env.reset(seed=1)
        self.assertTrue(env.observation_space.contains(obs))
        plain = RaspbotLaneEnv(SPLIT_DIR.parent/'avoid_env_split.json')
        self.assertEqual(plain.observation_space['sonar'].shape, (8,))


class DirectionMirrorAndWidenTests(unittest.TestCase):
    def test_mirror_flips_the_direction_only_when_asked(self):
        obs = {'image': torch.zeros(2, 9, 84, 84), 'sonar': torch.tensor([[.5]*8+[1.], [.2]*8+[-1.]])}
        mir = mirror_observation(obs, direction_input=True)
        self.assertTrue(torch.equal(mir['sonar'][:, -1], torch.tensor([-1., 1.])))
        self.assertTrue(torch.equal(mir['sonar'][:, :8], obs['sonar'][:, :8]))
        self.assertTrue(torch.equal(obs['sonar'][:, -1], torch.tensor([1., -1.])))     # input untouched
        self.assertTrue(torch.equal(mirror_observation(obs)['sonar'], obs['sonar']))

    def test_widened_policy_starts_identical_and_then_can_use_the_direction(self):
        old = model(DictEnv())
        with tempfile.TemporaryDirectory() as d:
            old.save(Path(d)/'old.zip')
            new = model(DirEnv(), seed=1)
            names = load_widened(new.policy, Path(d)/'old.zip')
            self.assertIn('features_extractor.sonar.0.weight', names)
            with self.assertRaises(ValueError):           # already widened
                load_widened(old.policy, Path(d)/'old.zip')
        rng = np.random.default_rng(0)
        image = rng.integers(0, 256, (6, 84, 84, 9), dtype=np.uint8)
        sonar = rng.random((6, 8), dtype=np.float32)
        o8 = old.policy.obs_to_tensor({'image': image, 'sonar': sonar})[0]
        with torch.no_grad():
            ref = action_mean(old.policy, o8)
            for sign in (1., -1.):
                o9 = new.policy.obs_to_tensor({'image': image, 'sonar': np.c_[sonar, np.full(6, sign, np.float32)]})[0]
                self.assertTrue(torch.allclose(action_mean(new.policy, o9), ref, atol=1e-6))
                self.assertTrue(torch.allclose(new.policy.predict_values(o9), old.policy.predict_values(o8), atol=1e-5))
        self.assertTrue(new.policy.features_extractor.sonar[0].weight.requires_grad)
        new.learn(128)                                    # the new column gets gradients
        self.assertGreater(float(new.policy.features_extractor.sonar[0].weight[:, -1].abs().sum()), 0.)

    def test_symmetry_with_direction_is_consistent(self):
        m = model(DirEnv())
        rng = np.random.default_rng(0)
        o = m.policy.obs_to_tensor({'image': rng.integers(0, 256, (4, 84, 84, 9), dtype=np.uint8),
                                    'sonar': np.c_[rng.random((4, 8)), np.ones(4)].astype(np.float32)})[0]
        loss = m.symmetry_loss(o)
        mirrored = mirror_observation(o, True)
        with torch.no_grad():
            expect = torch.mean((action_mean(m.policy, mirrored)+action_mean(m.policy, o))**2)
        self.assertAlmostEqual(float(loss), float(expect), places=6)


if __name__ == '__main__':
    unittest.main()
