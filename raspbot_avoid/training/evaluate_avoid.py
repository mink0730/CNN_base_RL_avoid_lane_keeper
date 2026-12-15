"""O-7 evaluation of an obstacle-avoidance policy on fixed episode sets.

Groups (configs/avoid_env.json; obstacles drawn once from a fixed seed, so every model sees
the same episodes):
  visible   one obstacle, camera-visible (box/cylinder or model car, cue or no cue as drawn)
  hidden    one obstacle hidden from the camera; only obstacles with the sonar cue
            (ObstacleCourse.sonar_cue), like training with hide_requires_cue
  free      no obstacle (plain lane driving)
Starts alternate directions and spread over the track (training.baselines.episode_starts).
Each set runs nominal (no camera/dynamics/sonar randomization) and randomized (Step 9 camera
and dynamics + O-6 sonar randomization; one seeded draw per episode).

Per episode: success (obstacle: reached the time limit with every obstacle passed, no
collision / off road / wrong way; free: reached the time limit), end reason, minimum
clearance, swerve gap (obstacle gap when the chassis first crosses the yellow line), return
delay (s from passing the obstacle until back in the outer lane for good), inner-lane time
(free episodes: the unnecessary-swerve habit; inner_after_curve: inner-lane entries within
0.5 m after leaving a curve), lane rms cte while in the outer lane (free episodes).

    python -m training.evaluate_avoid runs/<name>/model.zip [--sets nominal,randomized] [--workers 10]
writes <model>.avoid_eval.json next to the model.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/avoid_env.json'
SEED = 7070
FULL = dict(visible=32, hidden=16, free=16)
QUICK = dict(visible=8, hidden=4, free=4)
SETS = ('nominal', 'randomized')
DT_FRAME = 1/30
MAX_REDRAWS = 200
CURVE_K = .5          # |curvature| (1/m) above which the lane counts as a curve
AFTER_CURVE_M = .5


def set_config(config, name):
    """Copy of the avoid config for one evaluation set."""
    cfg = json.loads(json.dumps(config))
    randomized = name == 'randomized'
    cfg.setdefault('randomization', {})['enabled'] = randomized
    cfg.setdefault('sonar_randomization', {})['enabled'] = randomized
    return cfg


def episode_set(task, counts=FULL, seed=SEED):
    """[(group, start)]: start = dict(seed, options) for task.reset, obstacles fixed."""
    from rlenv.obstacle_course import ObstacleCourse
    from training.baselines import episode_starts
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
                    if group == 'visible' or all(ObstacleCourse.sonar_cue(track, o, **getattr(task, "cue_kw", {})) for o in lane):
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
    lanes, ctes, actions, rewards, offsets = [], [], [], [], []
    swerve_gap, passed_frame = None, None
    last_curve, after_curve = -math.inf, 0
    while True:
        a = float(np.clip(policy(obs, info, task), -1, 1))
        actions.append(a)
        obs, reward, terminated, truncated, info = task.step([a])
        rewards.append(reward)
        if abs(info['curvature']) > CURVE_K:
            last_curve = info['distance']
        if info['lane'] == 'inner' and (not lanes or lanes[-1] != 'inner') \
                and info['distance']-last_curve < AFTER_CURVE_M:
            after_curve += 1
        lanes.append(info['lane'])
        offsets.append(info['cte']*(1. if info['direction'] == 'ccw' else -1.))   # + = toward the yellow line
        if info['lane'] == 'outer':
            ctes.append(info['cte'])
        if obstacles and swerve_gap is None and info['lane'] == 'inner' and not info['passed']:
            swerve_gap = float(info['obstacles'][0]['gap_ahead'])
        if obstacles and passed_frame is None and info['passed'] == len(obstacles):
            passed_frame = len(lanes)
        if terminated or truncated:
            break
    lanes = np.array(lanes)
    inner = lanes == 'inner'
    # info['passed'] uses the signed station gap, so more than half a lap later the obstacle
    # reads as ahead again: count it passed once it was passed at any frame.
    passed = len(obstacles) if passed_frame is not None else int(info['passed']) if obstacles else 0
    completed = bool(truncated)
    success = completed and passed == len(obstacles)
    return_delay = None
    if passed_frame is not None and completed:
        outer_after = np.flatnonzero(~inner[passed_frame:])
        back = [k for k in outer_after if not inner[passed_frame+k:].any()]
        return_delay = float(back[0]*DT_FRAME) if back else None
    # O-8 return strength: steering toward the outer lane (+ = toward it) from the pass until
    # back in the outer lane (or 2 s; curves bias it: the lane curvature needs steering too);
    # return_shift_1s_m: lateral move toward the outer lane in the 1 s after the pass (lane
    # relative, so curves do not bias it); early returns: inner -> outer changes before the pass
    side = 1. if info['direction'] == 'ccw' else -1.      # yellow (inner lane) side, + = left
    toward_outer = -side*np.asarray(actions)
    return_steer = None
    if passed_frame is not None:
        end = passed_frame+int(np.argmax(~inner[passed_frame:])) if (~inner[passed_frame:]).any() else len(lanes)
        segment = toward_outer[passed_frame:max(end, passed_frame+1)][:60]
        if inner[passed_frame:end].any() and len(segment):
            return_steer = (float(segment.mean()), float(segment.max()))
    return_shift = None
    if passed_frame is not None and inner[passed_frame:passed_frame+1].any() and passed_frame+30 < len(offsets):
        return_shift = float(offsets[passed_frame]-offsets[passed_frame+30])
    first_pass = passed_frame if passed_frame is not None else len(lanes)
    early_returns = int(np.sum(inner[:first_pass-1] & ~inner[1:first_pass])) if obstacles else 0
    realism = getattr(task, 'realism', None)
    steer_response = (realism.gain, *realism.blend) if realism is not None and realism.enabled else None
    entries = np.flatnonzero(inner[1:] & ~inner[:-1])+1
    if inner[0]:
        entries = np.r_[0, entries]
    o = obstacles[0] if obstacles else None
    return dict(group=group, direction=info['direction'], success=bool(success), completed=completed,
                end_reason=info['end_reason'] or 'time_limit', frames=len(lanes),
                shape=o.world.shape if o else None, cue=bool(info['sonar_cue']) if o else None,
                hidden=bool(info['hidden']), passed=passed,
                min_clearance=float(info['min_clearance']) if o else None,
                swerve_gap_m=swerve_gap, return_delay_s=return_delay,
                return_steer_mean=return_steer[0] if return_steer else None,
                return_steer_max=return_steer[1] if return_steer else None,
                early_returns=early_returns, return_shift_1s_m=return_shift, steer_response=steer_response,
                inner_fraction=float(inner.mean()), inner_entries=int(len(entries)), inner_after_curve=after_curve,
                outer_rms_cte_m=float(np.sqrt(np.mean(np.square(ctes)))) if ctes else None,
                mean_abs_action_change=float(np.mean(np.abs(np.diff(actions)))) if len(actions) > 1 else 0.,
                episode_return=float(np.sum(rewards)))


def _median(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def summarize(episodes):
    def block(eps):
        reasons = {}
        for e in eps:
            reasons[e['end_reason']] = reasons.get(e['end_reason'], 0)+1
        return dict(episodes=len(eps), success=sum(e['success'] for e in eps), end_reasons=reasons,
                    episode_return=float(np.mean([e['episode_return'] for e in eps])) if eps else None)
    out = {}
    for group in ('visible', 'hidden', 'free'):
        eps = [e for e in episodes if e['group'] == group]
        if not eps:
            continue
        row = block(eps)
        if group == 'free':
            row.update(inner_fraction=float(np.mean([e['inner_fraction'] for e in eps])),
                       inner_entries=int(sum(e['inner_entries'] for e in eps)),
                       inner_after_curve=int(sum(e['inner_after_curve'] for e in eps)),
                       outer_rms_cte_m=_median([e['outer_rms_cte_m'] for e in eps]))
        else:
            row.update(min_clearance_m=_median([e['min_clearance'] for e in eps]),
                       swerve_gap_m=_median([e['swerve_gap_m'] for e in eps]),
                       return_delay_s=_median([e['return_delay_s'] for e in eps]))
            for key, pick in (('car', lambda e: e['shape'] == 'car'), ('box', lambda e: e['shape'] != 'car'),
                              ('cue', lambda e: e['cue']), ('no_cue', lambda e: not e['cue'])):
                part = [e for e in eps if pick(e)]
                if part:
                    row[key] = f"{sum(e['success'] for e in part)}/{len(part)}"
        out[group] = row
    return out


def line(name, summary):
    parts = []
    for group, row in summary.items():
        text = f"{group} {row['success']}/{row['episodes']}"
        if group == 'free':
            text += f" (inner {row['inner_fraction']:.1%}, cte {row['outer_rms_cte_m'] or 0:.3f})"
        else:
            extra = ' '.join(f"{k} {row[k]}" for k in ('car', 'box', 'cue', 'no_cue') if k in row)
            hit = row['end_reasons'].get('collision', 0)
            text += f" (hit {hit}; {extra})"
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
    from rlenv.lane_env import LaneTask
    if _W['policy'] is None:
        from stable_baselines3 import PPO
        from training.train import SB3Policy
        _W['policy'] = SB3Policy(PPO.load(_W['model_path'], device='cpu'))
    if name not in _W['tasks']:
        _W['tasks'][name] = LaneTask(_W['configs'][name])
    return dict(run_episode(_W['tasks'][name], _W['policy'], group, start), set=name)


def evaluate_model(model_path, config=CONFIG, sets=SETS, counts=FULL, seed=SEED, workers=10):
    """Full evaluation of a saved model in worker processes: {set: (summary, episodes)}."""
    from rlenv.lane_env import LaneTask, load_config
    base = load_config(Path(config)) if not isinstance(config, dict) else config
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
    parser.add_argument('model')
    parser.add_argument('--config', default=str(CONFIG))
    parser.add_argument('--sets', default=','.join(SETS))
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--quick', action='store_true', help='the small in-training episode set')
    args = parser.parse_args()
    t0 = time.time()
    result = evaluate_model(args.model, args.config, tuple(args.sets.split(',')), QUICK if args.quick else FULL,
                            workers=args.workers)
    path = Path(args.model).with_suffix('.avoid_eval.json')
    path.write_text(json.dumps({k: dict(summary=s, episodes=e) for k, (s, e) in result.items()}, indent=2))
    for name, (summary, _) in result.items():
        print(line(name, summary))
    print(f'{time.time()-t0:.0f} s -> {path}')


if __name__ == '__main__':
    main()
