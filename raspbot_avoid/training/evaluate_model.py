"""Evaluate a saved SB3 model (e.g. a checkpoint) on the Step 6 protocol, nominal and randomized.

    python -m training.evaluate_model runs/ppo_dr_2m/checkpoints/model_600000_steps.zip

Writes <model>.eval.json (and .eval_randomized.json) next to the model and prints one line per set.
The randomized set uses the same 40 starts with seeded Conditions draws, as train.py does.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('model')
    parser.add_argument('--episodes', type=int, default=None, help='default: the full 40-episode protocol')
    parser.add_argument('--sets', default='nominal,randomized')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    from stable_baselines3 import PPO
    from training.baselines import EVAL_EPISODES, evaluate
    from rlenv.lane_env import LaneTask
    from training.train import SB3Policy

    model = PPO.load(args.model, device=args.device)
    config = json.loads((ROOT/'configs/rl_env.json').read_text())
    path = Path(args.model)
    for name in args.sets.split(','):
        cfg = json.loads(json.dumps(config))
        cfg.setdefault('randomization', {})['enabled'] = name == 'randomized'
        task = LaneTask(cfg)
        try:
            summary, episodes = evaluate(task, SB3Policy(model), count=args.episodes or EVAL_EPISODES)
        finally:
            task.close()
        out = path.with_suffix('.eval.json' if name == 'nominal' else '.eval_randomized.json')
        out.write_text(json.dumps(dict(summary=summary, episodes=episodes), indent=2))
        fails = {}
        for e in episodes:
            if not e['completed'] and e.get('end_reason'):
                fails[e['end_reason']] = fails.get(e['end_reason'], 0)+1
        print(f"{name}: {summary['completed']}/{summary['episodes']} completed (ccw {summary['completed_ccw']}, "
              f"cw {summary['completed_cw']}), rms cte {summary['rms_cte_m']:.4f} m, worst |cte| "
              f"{summary['worst_abs_cte_m']:.3f} m, |da| {summary['mean_abs_action_change']:.3f}, "
              f"return {summary['episode_return']:.1f}, failures {fails or '-'} -> {out.name}", flush=True)


if __name__ == '__main__':
    main()
