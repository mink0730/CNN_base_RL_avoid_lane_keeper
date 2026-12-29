"""Shared helpers for the tests."""
import copy

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rlenv.lane_env import CONFIG, load_config


def nominal_config(**sections):
    """configs/avoid.json without randomization; keyword arguments override keys per section."""
    cfg = copy.deepcopy(load_config(CONFIG))
    cfg['randomization']['enabled'] = cfg['sonar_randomization']['enabled'] = False
    for name, values in sections.items():
        cfg[name].update(values)
    return cfg


class DummyEnv(gym.Env):
    """Random observations with the spaces of RaspbotLaneEnv, without a simulator."""
    observation_space = spaces.Dict(image=spaces.Box(0, 255, (84, 84, 9), np.uint8),
                                    sonar=spaces.Box(np.array([0.]*8+[-1.], np.float32), np.ones(9, np.float32)))
    action_space = spaces.Box(-1, 1, (1,), np.float32)

    def reset(self, *, seed=None, options=None):
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0., False, False, {}
