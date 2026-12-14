"""O-7: PPO with the mirror-symmetry loss (training.symmetric_ppo)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from stable_baselines3 import PPO
from tests.test_policy_net import DictEnv
from training.policy_net import NormalizedSDEPolicy, policy_kwargs
from training.symmetric_ppo import SymmetricPPO, action_mean, mirror_observation


def batch(model, n=16, seed=0):
    rng = np.random.default_rng(seed)
    obs = {'image': rng.integers(0, 256, (n, 84, 84, 9), dtype=np.uint8),
           'sonar': rng.random((n, 8), dtype=np.float32)}
    return model.policy.obs_to_tensor(obs)[0]


class SymmetricPPOTests(unittest.TestCase):
    def model(self, sym=1., **kw):
        torch.manual_seed(0)
        return SymmetricPPO(NormalizedSDEPolicy, DictEnv(), policy_kwargs=policy_kwargs(-.5), use_sde=True,
                            n_steps=64, batch_size=32, n_epochs=2, device='cpu', seed=0, sym_coef=sym, **kw)

    def test_mirror_flips_image_columns_only(self):
        m = self.model()
        self.assertEqual(m.observation_space['image'].shape, (9, 84, 84))    # channels first inside SB3
        obs = batch(m)
        mir = mirror_observation(obs)
        self.assertTrue(torch.equal(mir['image'][..., 0], obs['image'][..., -1]))
        self.assertTrue(torch.equal(mir['image'][:, :, 5, :], obs['image'][:, :, 5, :].flip(-1)))
        self.assertTrue(torch.equal(mir['sonar'], obs['sonar']))
        self.assertTrue(torch.equal(mirror_observation(mir)['image'], obs['image']))

    def test_symmetry_loss_trains_an_odd_policy(self):
        m = self.model()
        obs = batch(m, 64)
        with torch.no_grad():
            m.policy.action_net.bias.fill_(.5)        # a pure bias is the opposite of symmetric
        before = float(m.symmetry_loss(obs))
        opt = torch.optim.Adam(m.policy.parameters(), lr=1e-3)
        for _ in range(200):
            opt.zero_grad()
            m.symmetry_loss(obs).backward()
            opt.step()
        after = float(m.symmetry_loss(obs))
        self.assertGreater(before, .5)
        self.assertLess(after, .01*before)
        with torch.no_grad():
            a, b = action_mean(m.policy, obs), action_mean(m.policy, mirror_observation(obs))
        self.assertLess(float((a+b).abs().max()), .1)

    def test_learn_logs_symmetry_and_reloads_as_ppo(self):
        m = self.model()
        m.learn(128)
        self.assertIn('train/symmetry_loss', m.logger.name_to_value)
        with tempfile.TemporaryDirectory() as d:
            m.save(Path(d)/'m.zip')
            loaded = PPO.load(Path(d)/'m.zip', device='cpu')
            obs = batch(m, 4)
            with torch.no_grad():
                self.assertTrue(torch.allclose(action_mean(loaded.policy, obs), action_mean(m.policy, obs)))

    def test_zero_coefficient_adds_nothing(self):
        m = self.model(sym=0.)
        m.learn(128)
        self.assertNotIn('train/symmetry_loss', m.logger.name_to_value)


if __name__ == '__main__':
    unittest.main()
