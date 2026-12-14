"""Headless control-step throughput of the RL environment's building blocks.

One control step = one camera frame interval of physics (1/camera_fps) + render the front camera
+ ground-truth lane metrics. At 960x540 it also runs the policy preprocessing and frame stack,
i.e. the full observation pipeline; the parallel runs use that full pipeline. Run early and after every environment change: PPO needs
millions of steps, so this number decides whether training time is realistic.

Headless rendering backend comes from MUJOCO_GL (egl on Linux with a GPU, osmesa as a CPU
fallback; Windows uses an offscreen WGL context and needs no setting).
"""
import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PERIOD = 1/json.loads((ROOT/'configs/rl_env.json').read_text())['timing']['camera_fps']


def worker(args):
    width, height, steps, seed = args
    from rlenv.action_mapping import ActionMapping
    from simulator.raspbot_core import RaspbotSim
    from rlenv.track import Track
    rng = np.random.default_rng(seed)
    mapping, track = ActionMapping.from_config(), Track()
    from rlenv.observation import FrameStack, preprocess
    stack = FrameStack()
    timings = dict(physics=0., render=0., preprocess=0., metrics=0.)
    with RaspbotSim() as sim:
        sim.reset()
        if width:
            sim.render(width, height)  # create the context outside the timed loop
        started = time.perf_counter()
        for i in range(steps):
            if i % 500 == 0:
                sim.reset()
            t0 = time.perf_counter()
            sim.set_command(*mapping.to_normalized(rng.uniform(-.3, .3)))
            sim.step(PERIOD)
            t1 = time.perf_counter()
            frame = sim.render(width, height) if width else None
            t2 = time.perf_counter()
            if width == 960:  # the full observation pipeline of the RL environment
                processed = preprocess(frame)
                stack.push(processed) if stack.ready else stack.reset(processed)
                stack.observation()
            t3 = time.perf_counter()
            track.metrics(*sim.pose())
            t4 = time.perf_counter()
            timings['physics'] += t1-t0
            timings['render'] += t2-t1
            timings['preprocess'] += t3-t2
            timings['metrics'] += t4-t3
        total = time.perf_counter()-started
    return total, {k: 1e3*v/steps for k, v in timings.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 4, 8])
    args = parser.parse_args()
    sizes = [(0, 0), (160, 90), (320, 180), (960, 540)]
    context = get_context('spawn')  # fresh GL context per process
    results = dict(mujoco_gl=os.environ.get('MUJOCO_GL', 'default'), control_period_s=PERIOD, single={}, parallel={})
    for width, height in sizes:
        total, ms = worker((width, height, args.steps, 0))
        label = f'{width}x{height}' if width else 'no_render'
        results['single'][label] = dict(steps_per_s=args.steps/total, ms_per_step=ms)
        print(f'{label:>9}: {args.steps/total:7.0f} control steps/s  '
              + '  '.join(f'{k} {v:.3f} ms' for k, v in ms.items()), flush=True)
    for count in args.workers:
        with context.Pool(count) as pool:
            started = time.perf_counter()
            pool.map(worker, [(960, 540, args.steps, seed) for seed in range(count)])
            rate = count*args.steps/(time.perf_counter()-started)
        results['parallel'][str(count)] = rate
        print(f'{count} processes, full pipeline (960x540 + preprocess): {rate:7.0f} control steps/s total (incl. startup)', flush=True)
    out = ROOT/'results/throughput'
    out.mkdir(parents=True, exist_ok=True)
    (out/'benchmark.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()
