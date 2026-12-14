"""Step 6: ground-truth baselines and the fixed evaluation protocol.

Purpose
- Reference numbers for the RL policy. A controller that sees the true pose bounds what a
  camera-only policy can reach with this action space and timing; trivial controllers
  (straight, random) give the floor. The paper compares its agent with a PD baseline and a
  human driver on survival time, distance and lateral/orientation deviation; we do the same.
- One evaluation protocol for everything: `evaluate(policy)` runs the same fixed episodes
  (directions, start points, noise seeds) for a ground-truth controller now and for the
  trained CNN policy later, so numbers are directly comparable.

Policies are callables `policy(obs, info, task) -> a` (a in [-1, 1]) with an optional
`reset()`. Ground-truth controllers read `info` and `task.track`; the RL policy reads `obs`.
Gains are tuned on a separate tuning set, never on the evaluation set.
"""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np

from rlenv.lane_env import CONFIG, LaneTask
from rlenv.track import wrap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/baselines'
EVAL_EPISODES = 40
EVAL_SEED = 2026
TUNE_SEED = 9000


# ----- controllers -------------------------------------------------------------------------
class PurePursuit:
    """Steer toward the lane center `lookahead` m ahead (same law as validate_action_space)."""
    def __init__(self, k=.5, lookahead=.2):
        self.k, self.lookahead = k, lookahead

    def __call__(self, obs, info, task):
        tx, ty, _ = task.track.pose_at(info['station']+self.lookahead)
        alpha = wrap(math.atan2(ty-info['y'], tx-info['x'])-info['yaw'])
        return self.k*2*math.sin(alpha)/self.lookahead


class LanePD:
    """a = -kp*cte - kh*heading_error - kd*d(cte)/dt  (the paper's PD baseline form).

    cte and heading_error are + to the left, a > 0 turns left, hence the minus signs.
    """
    def __init__(self, kp=10., kh=3., kd=0.):
        self.kp, self.kh, self.kd = kp, kh, kd
        self.reset()

    def reset(self):
        self.previous = None

    def __call__(self, obs, info, task):
        rate = 0. if self.previous is None else (info['cte']-self.previous)*task.timing.camera_fps
        self.previous = info['cte']
        return -self.kp*info['cte']-self.kh*info['heading_error']-self.kd*rate


class Constant:
    def __init__(self, a=0.):
        self.a = a

    def __call__(self, obs, info, task):
        return self.a


class Random:
    def __init__(self, seed=0):
        self.seed = seed
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)

    def __call__(self, obs, info, task):
        return self.rng.uniform(-1, 1)


# ----- protocol ----------------------------------------------------------------------------
def episode_starts(task, count, seed, spread=True):
    """Fixed starts: alternating directions; stations evenly spread (or random); lateral and
    heading drawn inside the env's reset ranges; one noise seed per episode."""
    rng = np.random.default_rng(seed)
    starts = []
    for i in range(count):
        direction = task.directions[i % len(task.directions)]
        length = task.tracks[direction].length
        per_direction = math.ceil(count/len(task.directions))
        station = ((i//len(task.directions)+.5)/per_direction*length) if spread else rng.uniform(0, length)
        starts.append(dict(seed=int(rng.integers(2**31)), options=dict(
            direction=direction, station=float(station),
            lateral=float(rng.uniform(-task.start_lateral, task.start_lateral)),
            heading=float(rng.uniform(-task.start_heading, task.start_heading)))))
    return starts


def run_episode(task, policy, start):
    if hasattr(policy, 'reset'):
        policy.reset()
    obs, info = task.reset(seed=start['seed'], options=start['options'])
    ctes, headings, actions, rewards, terms = [], [], [], [], {}
    while True:
        a = float(np.clip(policy(obs, info, task), -1, 1))
        actions.append(a)
        obs, reward, terminated, truncated, info = task.step([a])
        rewards.append(reward)
        for key, value in info.get('reward_terms', {}).items():
            terms[key] = terms.get(key, 0.)+value
        ctes.append(info['cte'])
        headings.append(info['heading_error'])
        if terminated or truncated:
            break
    ctes, headings, actions = np.array(ctes), np.array(headings), np.array(actions)
    return dict(direction=info['direction'], completed=bool(truncated), end_reason=info['end_reason'],
                survival_s=round(info['time'], 4), distance_m=float(info['distance']),
                rms_cte_m=float(np.sqrt(np.mean(ctes**2))), max_abs_cte_m=float(np.abs(ctes).max()),
                rms_heading_deg=float(np.degrees(np.sqrt(np.mean(headings**2)))),
                mean_abs_action_change=float(np.mean(np.abs(np.diff(actions)))) if len(actions) > 1 else 0.,
                saturated_fraction=float(np.mean(np.abs(actions) > .99)),
                episode_return=float(np.sum(rewards)), reward_per_step=float(np.mean(rewards)),
                reward_terms_per_step={k: v/len(rewards) for k, v in terms.items()})


def summarize(episodes):
    keys = ('survival_s', 'distance_m', 'rms_cte_m', 'max_abs_cte_m', 'rms_heading_deg',
            'mean_abs_action_change', 'saturated_fraction', 'episode_return', 'reward_per_step')
    out = dict(episodes=len(episodes), completed=sum(e['completed'] for e in episodes))
    out.update({k: float(np.mean([e[k] for e in episodes])) for k in keys})
    out['worst_abs_cte_m'] = float(max(e['max_abs_cte_m'] for e in episodes))
    for direction in sorted({e['direction'] for e in episodes}):
        part = [e for e in episodes if e['direction'] == direction]
        out[f'completed_{direction}'] = f"{sum(e['completed'] for e in part)}/{len(part)}"
    return out


def evaluate(task, policy, count=EVAL_EPISODES, seed=EVAL_SEED, spread=True):
    episodes = [run_episode(task, policy, s) for s in episode_starts(task, count, seed, spread)]
    return summarize(episodes), episodes


def score(summary):
    """Tuning objective: finish everything, then track the lane center, then be smooth."""
    return (summary['completed'], -summary['rms_cte_m']-.02*summary['mean_abs_action_change'])


def task_with_latency(base_cfg, latency, sim):
    cfg = copy.deepcopy(base_cfg)
    cfg['timing']['inference_latency_s'] = latency
    return LaneTask(cfg, sim=sim)


MAKERS = {'pure_pursuit': PurePursuit, 'lane_pd': LanePD, 'straight': lambda: Constant(0.), 'random': lambda: Random(0)}
GRIDS = {
    'pure_pursuit': [dict(k=k, lookahead=l) for k in (.12, .18, .25, .35, .5) for l in (.15, .2, .3)],
    # Gains must be large: |a| below ~0.3 barely turns the car (skid-steer dead band, Step 3).
    'lane_pd': [dict(kp=kp, kh=kh, kd=kd) for kp in (6., 10., 15., 20.) for kh in (2., 3., 5.) for kd in (0., .5)],
}
_WORKER = {}


def _job(job):
    """Process-pool worker: one (controller, params, latency, episode set) evaluation."""
    name, params, latency, count, seed, spread = job
    if latency not in _WORKER:
        base = _WORKER.get('base') or json.loads(CONFIG.read_text())
        _WORKER['base'] = base
        sim = next((t.sim for k, t in _WORKER.items() if k != 'base'), None)
        _WORKER[latency] = task_with_latency(base, latency, sim)
    return evaluate(_WORKER[latency], MAKERS[name](**params), count, seed, spread)


def main():
    import multiprocessing as mp
    import os
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--tune-episodes', type=int, default=20)
    parser.add_argument('--latencies', type=float, nargs='+', default=[0., .05, .1])
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2)-2))
    args = parser.parse_args()
    results = dict(protocol=dict(episodes=EVAL_EPISODES, seed=EVAL_SEED, max_frames=json.loads(CONFIG.read_text())['episode']['max_frames'],
                                 tuning_episodes=args.tune_episodes, tuning_seed=TUNE_SEED), runs=[])
    with mp.get_context('spawn').Pool(args.workers) as pool:
        for latency in args.latencies:
            for name, grid in GRIDS.items():
                tuning = pool.map(_job, [(name, p, latency, args.tune_episodes, TUNE_SEED, False) for p in grid])
                tuned = grid[max(range(len(grid)), key=lambda i: score(tuning[i][0]))]
                summary, episodes = pool.map(_job, [(name, tuned, latency, EVAL_EPISODES, EVAL_SEED, True)])[0]
                results['runs'].append(dict(controller=name, latency_s=latency, params=tuned,
                                            summary=summary, episodes=episodes))
                print(f"latency {latency*1000:3.0f} ms {name:12s} {tuned} -> {summary['completed']}/{summary['episodes']}"
                      f" rms cte {summary['rms_cte_m']:.3f} worst {summary['worst_abs_cte_m']:.3f}"
                      f" rms head {summary['rms_heading_deg']:.1f} deg |da| {summary['mean_abs_action_change']:.3f}", flush=True)
        for name in ('straight', 'random'):
            summary, episodes = pool.map(_job, [(name, {}, 0., EVAL_EPISODES, EVAL_SEED, True)])[0]
            results['runs'].append(dict(controller=name, latency_s=0., params={}, summary=summary, episodes=episodes))
            print(f"latency   0 ms {name:12s} -> {summary['completed']}/{summary['episodes']}"
                  f" survival {summary['survival_s']:.1f} s distance {summary['distance_m']:.2f} m", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'summary.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
