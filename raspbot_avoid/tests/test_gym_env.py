"""Gymnasium wrapper passes the official checker (skipped if Gymnasium is not installed)."""
import unittest
import warnings

try:
    import gymnasium as gym
    from gymnasium.utils.env_checker import check_env
except ImportError:
    gym = None


@unittest.skipIf(gym is None, 'gymnasium not installed')
class GymEnvTests(unittest.TestCase):
    def test_official_env_checker(self):
        from rlenv import lane_env  # noqa: F401  registers RaspbotLane-v0
        env = gym.make('RaspbotLane-v0', render_mode='rgb_array')
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                check_env(env.unwrapped)
            self.assertEqual([str(w.message) for w in caught if 'WARN' in str(w.message)], [])
            obs, info = env.reset(seed=3)
            self.assertEqual(obs.shape, (84, 84, 9))
            self.assertEqual(env.render().shape, (540, 960, 3))
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
