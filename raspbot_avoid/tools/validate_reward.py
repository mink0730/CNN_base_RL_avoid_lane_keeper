"""Step 7 check: does the reward rank behaviours the way we intend, before any training?

Runs ground-truth controllers through the real environment (fixed Step 6 evaluation set,
reward = reward.LaneReward) and compares episode returns:
  1. good drivers > straight / random            (the reward measures lane following)
  2. centered > offset 10 cm                    (centering is rewarded, not just survival)
  3. smooth > dithered (+-0.4 every frame)       (bang-bang steering costs something)
  4. ccw ~ cw for the same controller            (direction symmetry)
and reports the per-term breakdown so no term silently dominates.
"""
import json
import math
from pathlib import Path

import numpy as np

from training.baselines import EVAL_EPISODES, Constant, LanePD, PurePursuit, Random, evaluate
from rlenv.lane_env import LaneTask
from rlenv.track import wrap

OUT = Path(__file__).resolve().parents[1]/'results/reward_validation'


class OffsetPursuit(PurePursuit):
    """Pure pursuit that tracks a line `offset` m left of the lane center."""
    def __init__(self, offset, **kw):
        super().__init__(**kw)
        self.offset = offset

    def __call__(self, obs, info, task):
        tx, ty, _ = task.track.pose_at(info['station']+self.lookahead, self.offset)
        alpha = wrap(math.atan2(ty-info['y'], tx-info['x'])-info['yaw'])
        return self.k*2*math.sin(alpha)/self.lookahead


class Dithered:
    def __init__(self, base, amplitude=.4):
        self.base, self.amplitude = base, amplitude
        self.reset()

    def reset(self):
        self.sign = 1.
        if hasattr(self.base, 'reset'):
            self.base.reset()

    def __call__(self, obs, info, task):
        self.sign = -self.sign
        return self.base(obs, info, task)+self.sign*self.amplitude


def main():
    controllers = {
        'pure_pursuit': PurePursuit(.5, .2),
        'lane_pd': LanePD(20., 5., .5),
        'pursuit_offset_+10cm': OffsetPursuit(.10, k=.5, lookahead=.2),
        'pursuit_offset_-10cm': OffsetPursuit(-.10, k=.5, lookahead=.2),
        'pursuit_dithered': Dithered(PurePursuit(.5, .2)),
        'straight': Constant(0.),
        'random': Random(0),
    }
    task = LaneTask()
    results = {}
    try:
        for name, policy in controllers.items():
            summary, episodes = evaluate(task, policy)
            by_dir = {d: float(np.mean([e['episode_return'] for e in episodes if e['direction'] == d])) for d in ('ccw', 'cw')}
            terms = {k: float(np.mean([e['reward_terms_per_step'][k] for e in episodes]))
                     for k in episodes[0]['reward_terms_per_step']}
            results[name] = dict(completed=summary['completed'], mean_return=summary['episode_return'],
                                 reward_per_step=summary['reward_per_step'], return_ccw=by_dir['ccw'],
                                 return_cw=by_dir['cw'], rms_cte_m=summary['rms_cte_m'],
                                 mean_abs_action_change=summary['mean_abs_action_change'], terms_per_step=terms)
            r = results[name]
            print(f"{name:22s} {r['completed']:2d}/{EVAL_EPISODES} return {r['mean_return']:7.1f} "
                  f"(ccw {r['return_ccw']:6.1f} cw {r['return_cw']:6.1f}) per step {r['reward_per_step']:.3f} "
                  f"rms cte {r['rms_cte_m']:.3f} terms " + ' '.join(f'{k} {v:.3f}' for k, v in terms.items()), flush=True)
    finally:
        task.close()
    R = {k: v['mean_return'] for k, v in results.items()}
    checks = {
        'good_drivers_beat_straight_and_random': min(R['pure_pursuit'], R['lane_pd']) > max(R['straight'], R['random']),
        'centered_beats_offset': R['pure_pursuit'] > max(R['pursuit_offset_+10cm'], R['pursuit_offset_-10cm']),
        'smooth_beats_dithered': R['pure_pursuit'] > R['pursuit_dithered'],
        'pursuit_beats_pd': R['pure_pursuit'] > R['lane_pd'],
        'direction_symmetry_within_5pct': abs(results['pure_pursuit']['return_ccw']-results['pure_pursuit']['return_cw'])
                                          < .05*R['pure_pursuit'],
    }
    for k, v in checks.items():
        print(f'{k}: {v}')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'summary.json').write_text(json.dumps(dict(results=results, checks=checks), indent=2))


if __name__ == '__main__':
    main()
