"""Step 8: vector env builds, seeds workers differently, autoresets in the same step."""
import unittest

import numpy as np

try:
    import gymnasium  # noqa: F401
except ImportError:
    gymnasium = None


@unittest.skipIf(gymnasium is None, 'gymnasium not installed')
class VecEnvTests(unittest.TestCase):
    def test_two_workers(self):
        from rlenv.vec_env import make_vector_env
        env = make_vector_env(2, seed=7)
        try:
            obs, info = env.reset(seed=7)
            self.assertEqual(obs.shape, (2, 84, 84, 9))
            self.assertFalse(np.array_equal(obs[0], obs[1]))            # different start per worker
            ended = False
            for _ in range(400):                                         # hard turn: episodes end
                obs, reward, terminated, truncated, info = env.step(np.ones((2, 1), np.float32))
                if (terminated | truncated).any():
                    ended = True
                    i = int(np.argmax(terminated | truncated))
                    self.assertIn('final_obs', info)                     # SAME_STEP autoreset
                    self.assertEqual(info['final_obs'][i].shape, (84, 84, 9))
                    self.assertIn('episode', info['final_info'])
                    break
            self.assertTrue(ended)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
