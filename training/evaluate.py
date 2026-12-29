"""Evaluate a policy on fixed episode sets.

Groups (obstacles drawn once from a fixed seed, so every model sees the same episodes):
  visible   one obstacle, seen by camera and sonar (box / cylinder or model car). Unlike in
            training it may also stand where the sonar sees it late (just past a curve).
  hidden    one obstacle invisible to the camera: only the sonar can detect it
  free      no obstacle (plain lane keeping)
Starts alternate directions and spread over the track. Each set runs `nominal` (no randomization)
and `randomized` (camera, dynamics, timing, sonar and glare randomization, one seeded draw per
episode).

Success: the time limit (20 s) is reached without collision / leaving the road / wrong way, and
the obstacle was passed.

    python -m training.evaluate models/avoid.zip [--config configs/avoid.json] [--quick] [--json out.json]
"""
import argparse
import json
import math
import multiprocessing as mp
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np

from rlenv.lane_env import CONFIG, LaneTask, load_config
from rlenv.obstacle_course import ObstacleCourse

SEED = 7070
FULL = dict(visible=32, hidden=16, free=16)
QUICK = dict(visible=8, hidden=4, free=4)
SETS = ('nominal', 'randomized')
GROUPS = ('visible', 'hidden', 'free')
DT_FRAME = 1/30
MAX_REDRAWS = 200


def set_config(config, name):
    """Copy of the config for one evaluation set."""
    cfg = json.loads(json.dumps(config))
    randomized = name == 'randomized'
    cfg['randomization']['enabled'] = randomized
    cfg['sonar_randomization']['enabled'] = randomized
    return cfg


class SB3Policy:
    """SB3 model as policy(obs, info, task) -> steering."""
    def __init__(self, model):
        self.model = model

    def __call__(self, obs, info, task):
        return float(self.model.predict(obs, deterministic=True)[0][0])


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


def episode_set(task, counts=FULL, seed=SEED):
    """[(group, start)]: start = dict(seed, options) for task.reset, obstacles fixed."""
    total = sum(counts.values())
    starts = episode_starts(task, total, seed)
    rng = np.random.default_rng(seed+1)
    out, i = [], 0
    for group, count in counts.items():
        for _ in range(count):
            start = starts[i]
            i += 1
            options = dict(start['options'])
            if group == 'free':
                options.update(obstacles=False, hidden=False)
            else:
                track = task.tracks[options['direction']]
                for _ in range(MAX_REDRAWS):
                    lane = task.course.sample(rng, track, options['station'])
                    if group == 'visible' or all(ObstacleCourse.sonar_cue(track, o, **task.cue_kw) for o in lane):
                        break
                else:
                    raise RuntimeError('no cue obstacle found for a hidden episode')
                options.update(obstacles=lane, hidden=group == 'hidden')
            out.append((group, dict(seed=start['seed'], options=options)))
    return out


def run_episode(task, policy, group, start):
    if hasattr(policy, 'reset'):
        policy.reset()
    obs, info = task.reset(seed=start['seed'], options=start['options'])
    obstacles = list(task.obstacles)
    lanes, ctes, actions, rewards = [], [], [], []
    swerve_gap, passed_frame = None, None
    while True:
        a = float(np.clip(policy(obs, info, task), -1, 1))
        obs, reward, terminated, truncated, info = task.step([a])
        actions.append(a)
        rewards.append(reward)
        lanes.append(info['lane'])
        if info['lane'] == 'outer':
            ctes.append(info['cte'])
        if obstacles and swerve_gap is None and info['lane'] == 'inner' and not info['passed']:
            swerve_gap = float(info['obstacles'][0]['gap_ahead'])
        # latched: more than half a lap later the obstacle reads as ahead again
        if obstacles and passed_frame is None and info['passed'] == len(obstacles):
            passed_frame = len(lanes)
        if terminated or truncated:
            break
    inner = np.array(lanes) == 'inner'
    completed = bool(truncated)
    return_delay = None         # s from passing the obstacle until back in the outer lane for good
    if passed_frame is not None and completed:
        back = [k for k in np.flatnonzero(~inner[passed_frame:]) if not inner[passed_frame+k:].any()]
        return_delay = float(back[0]*DT_FRAME) if back else None
    return dict(group=group, direction=info['direction'], completed=completed,
                success=completed and (not obstacles or passed_frame is not None),
                end_reason=info['end_reason'], frames=len(lanes),
                shape=obstacles[0].world.shape if obstacles else None, hidden=info['hidden'], cue=info['sonar_cue'],
                min_clearance_m=info['min_clearance'] if obstacles else None,
                swerve_gap_m=swerve_gap, return_delay_s=return_delay, inner_fraction=float(inner.mean()),
                rms_cte_m=float(np.sqrt(np.mean(np.square(ctes)))) if ctes else None,
                mean_abs_action_change=float(np.mean(np.abs(np.diff(actions)))) if len(actions) > 1 else 0.,
                episode_return=float(np.sum(rewards)))


def _median(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def summarize(episodes):
    out = {}
    for group in GROUPS:
        eps = [e for e in episodes if e['group'] == group]
        if not eps:
            continue
        row = dict(episodes=len(eps), success=sum(e['success'] for e in eps),
                   end_reasons=dict(Counter(e['end_reason'] for e in eps)),
                   episode_return=float(np.mean([e['episode_return'] for e in eps])))
        if group == 'free':
            row.update(inner_fraction=float(np.mean([e['inner_fraction'] for e in eps])))
        else:
            row.update({key: _median([e[key] for e in eps]) for key in ('min_clearance_m', 'swerve_gap_m', 'return_delay_s')})
        row['rms_cte_m'] = _median([e['rms_cte_m'] for e in eps])
        out[group] = row
    return out


def line(name, summary):
    parts = []
    for group, row in summary.items():
        text = f"{group} {row['success']}/{row['episodes']}"
        if group == 'free':
            text += f" (inner lane {row['inner_fraction']:.1%}, rms cte {100*(row['rms_cte_m'] or 0):.1f} cm)"
        else:
            text += f" ({row['end_reasons'].get('collision', 0)} collisions)"
        parts.append(text)
    return f'{name}: '+' | '.join(parts)


def evaluate(task, policy, counts=QUICK, seed=SEED):
    """In-process evaluation (training callback)."""
    episodes = [run_episode(task, policy, g, s) for g, s in episode_set(task, counts, seed)]
    return summarize(episodes), episodes


# ----- parallel evaluation of a saved model -------------------------------------------------
_W = {}


def _init(model_path, configs):
    import torch
    torch.set_num_threads(1)
    _W.update(model_path=model_path, configs=configs, tasks={}, policy=None)


def _job(job):
    name, group, start = job
    if _W['policy'] is None:
        from stable_baselines3 import PPO
        _W['policy'] = SB3Policy(PPO.load(_W['model_path'], device='cpu'))
    if name not in _W['tasks']:
        _W['tasks'][name] = LaneTask(_W['configs'][name])
    return dict(run_episode(_W['tasks'][name], _W['policy'], group, start), set=name)


def evaluate_model(model_path, config=CONFIG, sets=SETS, counts=FULL, seed=SEED, workers=10):
    """Full evaluation of a saved model in worker processes: {set: (summary, episodes)}."""
    base = load_config(config)
    configs = {name: set_config(base, name) for name in sets}
    probe = LaneTask(configs[sets[0]])
    try:
        plan = episode_set(probe, counts, seed)
    finally:
        probe.close()
    jobs = [(name, g, s) for name in sets for g, s in plan]
    with mp.get_context('spawn').Pool(workers, initializer=_init, initargs=(str(model_path), configs)) as pool:
        done = pool.map(_job, jobs, chunksize=1)
    out = {}
    for name in sets:
        eps = [e for e in done if e['set'] == name]
        out[name] = (summarize(eps), eps)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('model', help='SB3 model .zip')
    parser.add_argument('--config', default=str(CONFIG))
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--quick', action='store_true', help='the small episode set used during training')
    parser.add_argument('--json', type=Path, help='write the summary and every episode to this file')
    args = parser.parse_args()
    result = evaluate_model(args.model, args.config, counts=QUICK if args.quick else FULL, workers=args.workers)
    for name, (summary, _) in result.items():
        print(line(name, summary))
    if args.json:
        args.json.write_text(json.dumps({k: dict(summary=s, episodes=e) for k, (s, e) in result.items()}, indent=2))


if __name__ == '__main__':
    main()
