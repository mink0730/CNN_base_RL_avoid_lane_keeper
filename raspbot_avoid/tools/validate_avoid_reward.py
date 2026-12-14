"""O-4 check: does the avoid reward (reward.AvoidReward) rank behaviours as intended, before
any training? Ground-truth controllers drive the real environment (configs/avoid_env.json)
on fixed episode sets and their returns are compared:

  1. order (obstacle episodes): avoid > lane keeping (hits it), inner lane all along,
     driving off the road; (no-obstacle episodes): outer lane > inner lane
  2. timing: return vs the distance at which the avoider starts to swerve (0.2-1.0 m).
     Late must be clearly worse (collision); within a reasonable range it should be flat,
     otherwise the reward is dictating the timing instead of leaving it to learning
  3. loopholes: weaving inside the free window, lingering in the inner lane after passing
     must not beat a clean avoid
  4. sonar-only avoider (swerves on a sonar reading inside 1 m, returns `seen` seconds after
     the last one): how many collisions happen without the sonar ever getting an echo from
     the obstacle, and how near the obstacle is at the first echo within 1 m - split by
     ObstacleCourse.sonar_cue (cue: in the beam 0.6 m before it; no cue: e.g. just past a curve)

Controllers are pure pursuit (k = 0.5, lookahead 0.3 m) toward a point blended between the
outer and the inner lane centerlines (weight 0 = outer, 1 = inner; each point is taken on its
own lane's centerline: the lines are not concentric, so an offset of the outer centerline
would cut across the inner white line on curves). They read ground truth (info, task) except
the sonar avoider's trigger, which reads only obs['sonar'].

    python -m tools.validate_avoid_reward [--episodes 40] [--workers 10] [--variant o4]

Variants (O-6): the obstacle/sensor conditions, each written to results/avoid_reward_o6/<variant>
(the O-4 run in results/avoid_reward is kept as recorded):
  o4      boxes/cylinders, nominal sonar (the O-4 conditions)
  box_dr  boxes/cylinders, sonar randomization + outliers on
  car     model cars only, nominal sonar
  car_dr  model cars only, sonar randomization + outliers on
  train   configs/avoid_env.json as it is (the O-7 training conditions)

O-7: --potential-scale C adds the potential-based shaping (AvoidReward potential_scale) and writes
to results/avoid_reward_o7/<variant>_phi<C>; --target-lane uses reward A (TargetLaneReward) and
writes to results/avoid_reward_o7/<variant>_target.
--config PATH validates another config as it is (e.g. configs/avoid_env_split.json, the split
reward) and writes to results/avoid_reward_o7/<config stem>_g<gamma>. No run overwrites an existing
result directory. --gamma G (default 0.99) adds the
discounted return from the decision point: the first frame with the obstacle within 1.2 m
(frame 100 without one), i.e. what the learner sees when it has to choose. Time-limit episodes
are not bootstrapped past frame 600, so with a long horizon this underrates completing a little.
"""
import argparse
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/avoid_reward'
CONFIG = ROOT/'configs/avoid_env.json'
SEED_OBSTACLE, SEED_FREE = 4242, 4343
SWERVE_DISTANCES = (.2, .3, .4, .6, .8, 1.)


# ----- controllers -------------------------------------------------------------------------
class TargetPursuit:
    """Pure pursuit toward the lane blend `target(obs, info, task)` (0 outer, 1 inner).
    lookahead 0.3 m: tuned on a separate seed set (777) for the avoider; with the lane-keeping
    0.2 m it saturates and oscillates while swerving (31/40 vs 40/40 completed)."""
    k, lookahead = .5, .3

    def reset(self):
        pass

    def target(self, obs, info, task):
        return 0.

    def __call__(self, obs, info, task):
        from rlenv.track import wrap
        w = self.target(obs, info, task)
        point = np.array(task.track.pose_at(info['station']+self.lookahead)[:2])
        if w > 0:
            inner = task.inner_tracks[task.track.direction]
            station = inner.metrics(info['x'], info['y'])['station']
            point = (1-w)*point+w*np.array(inner.pose_at(station+self.lookahead)[:2])
        alpha = wrap(math.atan2(point[1]-info['y'], point[0]-info['x'])-info['yaw'])
        return self.k*2*math.sin(alpha)/self.lookahead


def inner_offset(task):
    return 1.


class LaneKeep(TargetPursuit):
    pass


class InnerLane(TargetPursuit):
    def target(self, obs, info, task):
        return inner_offset(task)


def pass_weight(task, o):
    """Blend weight that puts the car in the middle of the free gap beside obstacle o (between
    its yellow-side edge and the inner white line); 1 = inner lane center."""
    d = task.track.direction
    outer, inner = task.tracks[d].half_width, task.inner_tracks[d].half_width
    edge = o['offset']+o['half_across']                      # from the outer center, + toward yellow
    middle = (edge+outer+2*inner)/2
    return max(1., middle/(outer+inner))


class GroundTruthAvoid(TargetPursuit):
    """Swerve while an obstacle is within `start` m ahead until the rear is `back` m past it,
    aiming at the middle of the free gap beside it (at least the inner lane center)."""
    def __init__(self, start=.6, back=.25):
        self.start, self.back = start, back

    def target(self, obs, info, task):
        busy = [o for o in info['obstacles'] if o['gap_ahead'] < self.start and o['behind'] < self.back]
        return max((pass_weight(task, o) for o in busy), default=0.)


class Weave(GroundTruthAvoid):
    """Like GroundTruthAvoid, but swings between the lanes every 0.3 s inside the window."""
    def reset(self):
        self.frame = 0

    def target(self, obs, info, task):
        self.frame += 1
        busy = any(o['gap_ahead'] < 1. and o['behind'] < self.back for o in info['obstacles'])
        near = any(-.4 < o['gap_ahead'] < self.start for o in info['obstacles'])
        if near or not busy:
            return super().target(obs, info, task)
        return inner_offset(task)*((self.frame//9) % 2)


class SonarAvoid(TargetPursuit):
    """Swerve when the sonar reads within `trigger` m; return `hold` s after the last reading
    within range (the observation's seen value). Reads only obs['sonar'] for the decision."""
    def __init__(self, trigger=.6, hold=1.8):
        self.trigger, self.hold = trigger, hold

    def reset(self):
        self.swerving = False

    def target(self, obs, info, task):
        s = obs['sonar']
        thread = task.sonar_thread
        if s[3] == 1. and s[0]*thread.range_m < self.trigger:
            self.swerving = True
        elif self.swerving and s[7]*thread.seen_scale > self.hold:
            self.swerving = False
        return inner_offset(task) if self.swerving else 0.


def build(spec):
    name, kw = spec
    return dict(lane_keep=LaneKeep, inner_lane=InnerLane, avoid=GroundTruthAvoid, weave=Weave,
                sonar_avoid=SonarAvoid)[name](**kw) if name != 'off_road' else None


# ----- episodes ----------------------------------------------------------------------------
_TASK = None
_CONFIG = None
VARIANTS = dict(o4=(0., False), box_dr=(0., True), car=(1., False), car_dr=(1., True), train=None)


def variant_config(variant):
    from rlenv.lane_env import load_config
    cfg = load_config(CONFIG)
    if variant == 'train':
        return cfg
    car, randomize = VARIANTS[variant]
    cfg['obstacles']['car_probability'] = car
    cfg.setdefault('sonar_randomization', {})['enabled'] = randomize
    if variant == 'o4':
        cfg['obstacles']['appearance'] = None
    return cfg


DECISION_GAP_M, DECISION_FRAME_FREE = 1.2, 100
_GAMMA = .99


def init_worker(config, gamma=.99):
    global _CONFIG, _GAMMA
    _CONFIG, _GAMMA = config, gamma


def worker_task():
    global _TASK
    if _TASK is None:
        from rlenv.lane_env import LaneTask
        _TASK = LaneTask(_CONFIG if _CONFIG is not None else CONFIG)
    return _TASK


def run(job):
    label, spec, start = job
    task = worker_task()
    policy = build(spec)
    if policy is not None:
        policy.reset()
    obs, info = task.reset(seed=start['seed'], options=start['options'])
    cue = bool(info['sonar_cue']) if task.obstacles else None
    total, terms, frames, first_echo_gap = 0., {}, 0, None
    rewards, decision = [], None
    names = {task.sim.model.geom(g).name for _, g in task.pool.active}
    while True:
        a = -1. if policy is None else float(np.clip(policy(obs, info, task), -1, 1))
        a = a*(-1 if policy is None and task.track.direction == 'cw' else 1)   # off_road: toward outer white
        obs, reward, terminated, truncated, info = task.step([a])
        total += reward
        frames += 1
        rewards.append(reward)
        if decision is None and (info['obstacles'][0]['gap_ahead'] <= DECISION_GAP_M if info.get('obstacles')
                                 else frames >= DECISION_FRAME_FREE):
            decision = frames-1
        latest = task.sonar_thread.latest()
        if first_echo_gap is None and task.obstacles and latest is not None and latest.geom in names \
                and task.sonar_thread.in_range(latest):
            first_echo_gap = float(info['obstacles'][0]['gap_ahead'])   # obstacle first read within 1 m
        for key, value in info['reward_terms'].items():
            terms[key] = terms.get(key, 0.)+value
        if terminated or truncated:
            break
    tail = rewards[decision:] if decision is not None else []
    discounted = float(sum(r*_GAMMA**i for i, r in enumerate(tail)))
    return dict(label=label, direction=info['direction'], end_reason=info['end_reason'],
                discounted_return=discounted, decision_frame=decision,
                completed=bool(truncated), episode_return=float(total), frames=frames,
                distance_m=float(info['distance']), obstacle=bool(task.obstacles), hidden=bool(info['hidden']),
                cue=cue, sonar_saw=bool(info['sonar_saw_obstacle']), first_echo_gap=first_echo_gap, min_clearance=float(info['min_clearance']),
                terms={k: v for k, v in terms.items()})


def starts(task, count, seed, obstacles, hidden=False):
    from training.baselines import episode_starts
    out = []
    for s in episode_starts(task, count, seed):
        s['options'].update(obstacles=obstacles, hidden=hidden)
        out.append(s)
    return out


def jobs(task, count):
    with_obstacle = starts(task, count, SEED_OBSTACLE, True)
    hidden = starts(task, count, SEED_OBSTACLE, True, hidden=True)
    free = starts(task, count, SEED_FREE, False)
    plan = [('obstacle', 'lane_keep', ('lane_keep', {}), with_obstacle),
            ('obstacle', 'inner_lane', ('inner_lane', {}), with_obstacle),
            ('obstacle', 'off_road', ('off_road', {}), with_obstacle),
            ('obstacle', 'weave', ('weave', {}), with_obstacle),
            ('obstacle', 'linger_1.0m', ('avoid', dict(back=1.)), with_obstacle),
            ('obstacle_hidden', 'sonar_avoid', ('sonar_avoid', {}), hidden),
            ('free', 'lane_keep', ('lane_keep', {}), free),
            ('free', 'inner_lane', ('inner_lane', {}), free),
            ('free', 'avoid_0.6m', ('avoid', dict(start=.6)), free)]
    plan += [('obstacle', f'avoid_{d:.1f}m', ('avoid', dict(start=d)), with_obstacle) for d in SWERVE_DISTANCES]
    return [(f'{group}/{label}', spec, s) for group, label, spec, starts_ in plan for s in starts_]


def summarize(episodes):
    groups = {}
    for e in episodes:
        groups.setdefault(e['label'], []).append(e)
    out = {}
    for label, eps in groups.items():
        reasons = {}
        for e in eps:
            reasons[e['end_reason']] = reasons.get(e['end_reason'], 0)+1
        row = dict(episodes=len(eps), mean_return=float(np.mean([e['episode_return'] for e in eps])),
                   std_return=float(np.std([e['episode_return'] for e in eps])),
                   mean_discounted=float(np.mean([e['discounted_return'] for e in eps])),
                   std_discounted=float(np.std([e['discounted_return'] for e in eps])),
                   completed=sum(e['completed'] for e in eps), end_reasons=reasons,
                   terms_per_episode={k: float(np.mean([e['terms'].get(k, 0.) for e in eps]))
                                      for k in sorted({k for e in eps for k in e['terms']})})
        if any(e['obstacle'] for e in eps):
            for kind in (False, True):
                part = [e for e in eps if e['cue'] is kind]
                name = 'cue' if kind else 'no_cue'
                row[f'{name}_episodes'] = len(part)
                row[f'{name}_collisions'] = sum(e['end_reason'] == 'collision' for e in part)
                row[f'{name}_collisions_without_echo'] = sum(e['end_reason'] == 'collision' and not e['sonar_saw'] for e in part)
                gaps = [e['first_echo_gap'] for e in part if e['first_echo_gap'] is not None]
                row[f'{name}_first_echo_gap_m'] = dict(
                    never=len(part)-len(gaps), min=float(min(gaps)) if gaps else None,
                    median=float(np.median(gaps)) if gaps else None, below_0_4m=sum(g < .4 for g in gaps))
        out[label] = row
    return out


def plot(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    labels = ['obstacle/avoid_0.6m', 'obstacle/lane_keep', 'obstacle/inner_lane', 'obstacle/off_road',
              'obstacle/weave', 'obstacle/linger_1.0m', 'obstacle_hidden/sonar_avoid',
              'free/lane_keep', 'free/inner_lane', 'free/avoid_0.6m']
    labels = [l for l in labels if l in summary]
    means = [summary[l]['mean_return'] for l in labels]
    colors = ['#2a7' if 'avoid' in l and 'free' not in l else '#888' if 'free' in l else '#c55' for l in labels]
    axes[0].barh(range(len(labels)), means, color=colors, xerr=[summary[l]['std_return'] for l in labels])
    axes[0].set_yticks(range(len(labels)), [f"{l}  ({summary[l]['completed']}/{summary[l]['episodes']})" for l in labels])
    axes[0].invert_yaxis()
    axes[0].set_xlabel('mean episode return (completed/episodes)')
    axes[0].set_title('1/3/4: behaviour ranking')
    sweep = [summary[f'obstacle/avoid_{d:.1f}m'] for d in SWERVE_DISTANCES]
    axes[1].errorbar(SWERVE_DISTANCES, [s['mean_return'] for s in sweep], yerr=[s['std_return'] for s in sweep],
                     marker='o', capsize=3)
    for d, s in zip(SWERVE_DISTANCES, sweep):
        axes[1].annotate(f"{s['completed']}/{s['episodes']}", (d, s['mean_return']), textcoords='offset points',
                         xytext=(0, 8), ha='center', fontsize=8)
    axes[1].axvline(1., color='#aaa', ls=':', lw=1)
    axes[1].set_xlabel('distance to obstacle when the avoider starts to swerve (m)')
    axes[1].set_ylabel('mean episode return')
    axes[1].set_title('2: timing (free window opens at 1 m)')
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--episodes', type=int, default=40)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--variant', choices=sorted(VARIANTS), help='O-6 conditions (default: the O-4 run, '
                        'written to results/avoid_reward)')
    parser.add_argument('--potential-scale', type=float, help='O-7 potential shaping scale')
    parser.add_argument('--target-lane', action='store_true', help='O-7 reward A (avoid_reward mode "target")')
    parser.add_argument('--config', help='validate this config as it is (results/avoid_reward_o7/<stem>)')
    parser.add_argument('--gamma', type=float, default=.99, help='discount for the decision-point return')
    args = parser.parse_args()
    from rlenv.lane_env import LaneTask
    config = variant_config(args.variant) if args.variant else variant_config('o4')
    out = OUT if args.variant is None else ROOT/'results/avoid_reward_o6'/args.variant
    if args.potential_scale is not None:
        config['avoid_reward']['potential_scale'] = args.potential_scale
        out = ROOT/'results/avoid_reward_o7'/f"{args.variant or 'o4'}_phi{args.potential_scale:g}"
    if args.target_lane:
        config['avoid_reward']['mode'] = 'target'
        out = ROOT/'results/avoid_reward_o7'/f"{args.variant or 'o4'}_target"
    if args.config:
        from rlenv.lane_env import load_config
        config = load_config(Path(args.config))
        out = ROOT/'results/avoid_reward_o7'/f"{Path(args.config).stem}_g{args.gamma:g}"
    if out.exists():    # keep every earlier result
        raise SystemExit(f'{out} exists: move it away or validate under another name')
    probe = LaneTask(config)
    work = jobs(probe, args.episodes)
    probe.close()
    t0 = time.time()
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers, initializer=init_worker, initargs=(config, args.gamma)) as pool:
        episodes = pool.map(run, work, chunksize=4)
    summary = summarize(episodes)
    out.mkdir(parents=True, exist_ok=True)
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    (out/'episodes.json').write_text(json.dumps(episodes))
    (out/'config.json').write_text(json.dumps(config, indent=2))
    plot(summary, out/'ranking.png')
    for label, row in summary.items():
        extra = ''
        if 'cue_episodes' in row:
            extra = (f"  cue coll {row['cue_collisions']}/{row['cue_episodes']}"
                     f" (no echo {row['cue_collisions_without_echo']})  no-cue coll {row['no_cue_collisions']}/"
                     f"{row['no_cue_episodes']} (no echo {row['no_cue_collisions_without_echo']})")
        shaping = f"  shaping {row['terms_per_episode']['shaping']:+6.2f}" if 'shaping' in row.get('terms_per_episode', {}) else ''
        print(f"{label:30s} return {row['mean_return']:8.1f} +- {row['std_return']:6.1f}  "
              f"disc(g={args.gamma:g}) {row['mean_discounted']:7.1f} +- {row['std_discounted']:5.1f}  done {row['completed']:2d}/"
              f"{row['episodes']}  {row['end_reasons']}{extra}{shaping}")
    for label in ('obstacle/lane_keep', 'obstacle_hidden/sonar_avoid'):
        row = summary[label]
        if 'cue_first_echo_gap_m' not in row:
            continue
        print(f"first in-range echo gap, {label}: cue {row['cue_first_echo_gap_m']}  no-cue {row['no_cue_first_echo_gap_m']}")
    print(f'{len(episodes)} episodes in {time.time()-t0:.0f} s -> {out}')


if __name__ == '__main__':
    main()
