"""O-5: multimodal policy network (training.policy_net)."""
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO

from training.policy_net import NormalizedSDEPolicy, SonarFusionExtractor, load_lane_cnn, policy_kwargs


class DictEnv(gym.Env):
    observation_space = spaces.Dict(image=spaces.Box(0, 255, (84, 84, 9), np.uint8),
                                    sonar=spaces.Box(0., 1., (8,), np.float32))
    action_space = spaces.Box(-1, 1, (1,), np.float32)

    def reset(self, *, seed=None, options=None):
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0., False, False, {}


class LaneEnv(DictEnv):
    observation_space = DictEnv.observation_space['image']


def obs(image_value=100, sonar=None):
    return {'image': np.full((1, 84, 84, 9), image_value, np.uint8),
            'sonar': np.asarray([sonar if sonar is not None else [1, 1, 1, 0, 0, 0, .5, 1]], np.float32)}


class PolicyNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = PPO('MultiInputPolicy', DictEnv(), policy_kwargs=policy_kwargs(), device='cpu', seed=0)
        cls.policy = cls.model.policy

    def test_architecture(self):
        p = self.policy
        self.assertIsInstance(p.features_extractor, SonarFusionExtractor)
        self.assertTrue(p.share_features_extractor)
        self.assertEqual(len(p.mlp_extractor.policy_net), 0)          # linear heads on the fusion features
        self.assertEqual(tuple(p.action_net.weight.shape), (1, 256))
        self.assertEqual(tuple(p.value_net.weight.shape), (1, 256))
        shapes = {k: tuple(v.shape) for k, v in p.state_dict().items()}
        self.assertEqual(shapes['features_extractor.cnn.linear.0.weight'], (512, 3136))
        self.assertEqual(shapes['features_extractor.sonar.0.weight'], (64, 8))
        self.assertEqual(shapes['features_extractor.fusion.0.weight'], (256, 576))
        self.assertAlmostEqual(float(p.log_std.item()), -.5)

    def test_sonar_input_reaches_the_action(self):
        with torch.no_grad():
            a = self.model.predict(obs(sonar=[1, 1, 1, 0, 0, 0, .5, 1]), deterministic=True)[0]
            b = self.model.predict(obs(sonar=[.3, .32, .34, 1, 1, 1, .1, 0]), deterministic=True)[0]
            c = self.model.predict(obs(image_value=10), deterministic=True)[0]
        self.assertNotAlmostEqual(float(a[0, 0]), float(b[0, 0]), places=6)
        self.assertNotAlmostEqual(float(a[0, 0]), float(c[0, 0]), places=6)

    def test_image_is_scaled_like_the_lane_policy(self):
        self.assertTrue(self.policy.normalize_images)

    def test_load_lane_cnn_copies_only_the_cnn(self):
        lane = PPO('CnnPolicy', LaneEnv(), device='cpu', seed=1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'lane.zip'
            lane.save(path)
            torch.manual_seed(2)
            model = PPO('MultiInputPolicy', DictEnv(), policy_kwargs=policy_kwargs(), device='cpu', seed=2)
            sonar_before = model.policy.features_extractor.sonar[0].weight.clone()
            names = load_lane_cnn(model.policy, path)
        self.assertEqual(len(names), 8)
        src, dst = lane.policy.state_dict(), model.policy.state_dict()
        for k in ('cnn.0.weight', 'cnn.4.bias', 'linear.0.weight'):
            self.assertTrue(torch.equal(src[f'features_extractor.{k}'], dst[f'features_extractor.cnn.{k}']))
        self.assertTrue(torch.equal(sonar_before, model.policy.features_extractor.sonar[0].weight))

    def test_export_rbpolv02_round_trip(self):
        import struct
        from training.export_policy import ORDER_FUSION, write_policy
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'p.bin'
            write_policy(self.policy, path)
            raw = path.read_bytes()
        self.assertEqual(raw[:8], b'RBPOLv02')
        count, = struct.unpack_from('<I', raw, 8)
        self.assertEqual(count, 16)
        state, offset = self.policy.state_dict(), 12
        for name, shape in ORDER_FUSION:
            ndim, = struct.unpack_from('<I', raw, offset)
            dims = struct.unpack_from(f'<{ndim}I', raw, offset+4)
            offset += 4+4*ndim
            n = int(np.prod(dims))
            data = np.frombuffer(raw, '<f4', n, offset)
            offset += 4*n
            self.assertEqual(dims, shape)
            np.testing.assert_array_equal(data, state[name].numpy().ravel())
        self.assertEqual(offset, len(raw))

    def test_rejects_other_observations(self):
        with self.assertRaises(ValueError):
            SonarFusionExtractor(spaces.Dict(image=DictEnv.observation_space['image'],
                                             lidar=spaces.Box(0., 1., (8,), np.float32)))


if __name__ == '__main__':
    unittest.main()


class NormalizedSDETests(unittest.TestCase):
    def test_action_std_independent_of_feature_size(self):
        torch.manual_seed(0)
        model = PPO(NormalizedSDEPolicy, DictEnv(), policy_kwargs=policy_kwargs(-.5), use_sde=True, device='cpu', seed=0)
        p = model.policy
        stds = []
        for scale in (1., 50.):     # features 50x larger: plain gSDE noise would grow 50x
            with torch.no_grad():
                for layer in p.features_extractor.fusion:
                    if isinstance(layer, torch.nn.Linear):
                        layer.weight.mul_(scale)
                o, _ = p.obs_to_tensor(obs())
                stds.append(float(p.get_distribution(o).distribution.stddev))
        self.assertAlmostEqual(stds[0], np.exp(-.5), places=3)
        self.assertAlmostEqual(stds[1], np.exp(-.5), places=3)

    def test_noise_fixed_between_resets(self):
        torch.manual_seed(0)
        model = PPO(NormalizedSDEPolicy, DictEnv(), policy_kwargs=policy_kwargs(-.5), use_sde=True, device='cpu', seed=0)
        p = model.policy
        o, _ = p.obs_to_tensor(obs())
        with torch.no_grad():
            p.reset_noise()
            a, b = p.get_distribution(o).sample(), p.get_distribution(o).sample()
            p.reset_noise()
            c = p.get_distribution(o).sample()
        self.assertTrue(torch.allclose(a, b))       # same state, same noise matrix -> same action
        self.assertFalse(torch.allclose(a, c))
