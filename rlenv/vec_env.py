"""Environment factory for parallel training.

`make_env(rank, seed, config)` returns a thunk that builds one RaspbotLaneEnv in the calling
process (one environment per 'spawn' process: each worker needs its own EGL context). Every
worker gets seed + rank, so episodes differ across workers and a run is reproducible.
"""
import os


def make_env(rank, seed=0, config=None):
    def thunk():
        os.environ.setdefault('MUJOCO_GL', 'egl')
        import cv2
        cv2.setNumThreads(1)   # one core per worker: OpenCV's own thread pool only oversubscribes
        from rlenv.lane_env import CONFIG, RaspbotLaneEnv
        env = RaspbotLaneEnv(CONFIG if config is None else config, lean_info=True)
        env.action_space.seed(seed+rank)
        env.reset(seed=seed+rank)
        return env
    return thunk
