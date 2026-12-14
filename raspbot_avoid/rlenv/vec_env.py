"""Step 8: parallel environments for training.

`make_env(rank, seed)` returns a thunk that builds one RaspbotLaneEnv in the calling process.
Thunks are the common currency of every RL library (Gymnasium AsyncVectorEnv, SB3
SubprocVecEnv, RLlib env creators), so the training library can be chosen later without
touching the environment. `make_vector_env(n)` builds a Gymnasium AsyncVectorEnv.

Choices (measured in docs/RL_ENVIRONMENT.md, Step 8):
- one environment per process ('spawn' context: a fresh EGL context per worker; 'fork' after
  an EGL context exists in the parent is unsafe);
- autoreset SAME_STEP: when an episode ends, step() already returns the first observation
  of the next episode and puts the terminal observation in info['final_obs']; truncated
  episodes (500-frame time limit) must be bootstrapped from it, terminated ones not;
- every worker gets its own seed (seed + rank), so episodes differ across workers and the
  whole run is reproducible from one seed;
- default worker count 8: on this PC (6-core Ryzen 5 7600, one RTX 5060) offscreen rendering
  stops scaling at about 3x, and 8 workers reach ~90% of the 12-worker throughput while
  leaving cores for the learner.
"""
import os

DEFAULT_WORKERS = 8


def make_env(rank, seed=0, config=None, record_stats=True):
    def thunk():
        os.environ.setdefault('MUJOCO_GL', 'egl')
        import cv2
        cv2.setNumThreads(1)   # one worker per core: OpenCV's own thread pool only oversubscribes
        import gymnasium as gym
        from rlenv.lane_env import CONFIG, RaspbotLaneEnv
        env = RaspbotLaneEnv(CONFIG if config is None else config, lean_info=True)
        if record_stats:
            env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed+rank)
        env.reset(seed=seed+rank)
        return env
    return thunk


def make_vector_env(n=DEFAULT_WORKERS, seed=0, config=None):
    import gymnasium as gym
    return gym.vector.AsyncVectorEnv([make_env(i, seed, config) for i in range(n)], context='spawn',
                                     autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


def benchmark(workers=(1, 4, 8, 12), steps_total=2400, seed=0):
    """Vector-env steps/s per worker count, random steering in [-0.4, 0.4]."""
    import time
    import numpy as np
    results = {}
    for n in workers:
        env = make_vector_env(n, seed)
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for _ in range(20):
            env.step(rng.uniform(-.4, .4, (n, 1)).astype(np.float32))
        steps = max(200, steps_total//n)
        start = time.perf_counter()
        for _ in range(steps):
            env.step(rng.uniform(-.4, .4, (n, 1)).astype(np.float32))
        results[n] = n*steps/(time.perf_counter()-start)
        env.close()
        print(f'{n:2d} workers: {results[n]:5.0f} steps/s', flush=True)
    return results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Benchmark the vector environment')
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 4, 8, 12])
    benchmark(parser.parse_args().workers)
