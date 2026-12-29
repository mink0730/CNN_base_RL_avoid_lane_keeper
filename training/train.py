"""PPO training (Stable-Baselines3) on RaspbotLane.

The defaults are the hyperparameters of the released model; scripts/train.sh runs its four
training stages. Outputs in runs/<name>/:
    args.json, config.json      arguments and the effective environment config
    progress.csv, eval.csv      SB3 logger, evaluation on the quick episode sets
    checkpoints/, model.zip     models
    final_eval.json             full evaluation (training/evaluate.py)

    python -m training.train --name base --config configs/stage1_base.json --steps 8000000
    python -m training.train --name smoke --steps 20000 --workers 4      # quick check
"""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnvWrapper, VecMonitor

from rlenv.lane_env import CONFIG, LaneTask, load_config
from rlenv.vec_env import make_env
from training import evaluate
from training.policy_net import NormalizedSDEPolicy, policy_kwargs
from training.symmetric_ppo import AssistRolloutBuffer, SymmetricPPO

ROOT = Path(__file__).resolve().parents[1]


class ScaleReward(VecEnvWrapper):
    """Scales the rewards the learner sees (applied after VecMonitor, so logged returns stay raw)."""
    def __init__(self, venv, scale):
        super().__init__(venv)
        self.scale = scale

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, reward, done, infos = self.venv.step_wait()
        return obs, reward*self.scale, done, infos


def format_time(seconds):
    seconds = int(max(seconds, 0))
    return f'{seconds//3600}:{seconds//60%60:02d}:{seconds%60:02d}'


class Progress(BaseCallback):
    """Prints progress, runs the periodic evaluation and ramps the smoothness weight."""
    def __init__(self, args, run, config):
        super().__init__()
        self.args, self.run = args, run
        self.smooth_target = config['reward']['smooth_weight']
        self.smooth = None
        self.tasks = {name: LaneTask(evaluate.set_config(config, name)) for name in evaluate.SETS}
        self.next_eval, self.next_print = args.eval_every, args.print_every
        self.window = Counter()          # end reasons of the episodes since the last line
        (run/'eval.csv').write_text('steps,set,visible_success,visible,hidden_success,hidden,free_success,free,'
                                    'collisions,free_inner_fraction,free_rms_cte_m\n')

    def _on_training_start(self):
        self.start = time.time()

    def smooth_weight(self, n):
        if not self.args.smooth_ramp:
            return self.smooth_target
        start, end = self.args.smooth_ramp
        f = min(max((n-start)/max(end-start, 1), 0.), 1.)
        return self.args.smooth_from+(self.smooth_target-self.args.smooth_from)*f

    def _on_rollout_start(self):
        weight = round(self.smooth_weight(self.num_timesteps), 4)
        if weight != self.smooth:
            self.training_env.env_method('set_smooth_weight', weight)
            self.smooth = weight
        self.logger.record('train/smooth_weight', self.smooth)

    def _on_step(self):
        for done, info in zip(self.locals['dones'], self.locals['infos']):
            if done:
                self.window[info['end_reason']] += 1
        if self.num_timesteps >= self.next_print:
            self.next_print += self.args.print_every
            self.print_progress()
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.args.eval_every
            self.evaluate()
        return True

    def print_progress(self):
        n, total, w = self.num_timesteps, self.args.steps, self.window
        elapsed = time.time()-self.start
        rate = n/elapsed
        buffer = self.model.ep_info_buffer
        mean = np.mean([e['r'] for e in buffer]) if buffer else float('nan')
        print(f'[{min(100, 100*n/total):5.1f}%] {n:>9,} steps | {format_time(elapsed)} / '
              f'{format_time((total-n)/rate)} left | {rate:4.0f}/s | done {w["time_limit"]:3d}  '
              f'collision {w["collision"]:3d}  off road {w["off_road"]:3d}  wrong way {w["wrong_way"]:2d} | '
              f'return {mean:6.1f}', flush=True)
        self.window = Counter()

    def evaluate(self):
        for name, task in self.tasks.items():
            summary, _ = evaluate.evaluate(task, evaluate.SB3Policy(self.model))
            v, h, f = (summary[g] for g in evaluate.GROUPS)
            collisions = sum(g['end_reasons'].get('collision', 0) for g in (v, h))
            with open(self.run/'eval.csv', 'a') as out:
                out.write(f"{self.num_timesteps},{name},{v['success']},{v['episodes']},{h['success']},{h['episodes']},"
                          f"{f['success']},{f['episodes']},{collisions},{f['inner_fraction']:.4f},{f['rms_cte_m'] or 0:.4f}\n")
            print(f'  eval @ {self.num_timesteps:,} ', evaluate.line(name, summary), flush=True)

    def close(self):
        for task in self.tasks.values():
            task.close()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--name', required=True, help='output folder runs/<name>')
    p.add_argument('--config', default=str(CONFIG), help='environment config')
    p.add_argument('--init', help='continue from this model.zip')
    p.add_argument('--steps', type=int, default=1_000_000)
    p.add_argument('--workers', type=int, default=8, help='parallel environments')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='auto')
    p.add_argument('--no-randomize', action='store_true', help='train without domain randomization')
    g = p.add_argument_group('PPO')
    g.add_argument('--lr', type=float, default=1e-4, help='initial learning rate, decays linearly to 0')
    g.add_argument('--n-steps', type=int, default=1024, help='steps per worker per update')
    g.add_argument('--batch', type=int, default=128)
    g.add_argument('--epochs', type=int, default=10)
    g.add_argument('--gamma', type=float, default=.999)
    g.add_argument('--ent-coef', type=float, default=.01)
    g.add_argument('--target-kl', type=float, default=.03, help='stop an update once approx. KL > 1.5x this')
    g.add_argument('--log-std-init', type=float, default=-.5)
    g.add_argument('--reward-scale', type=float, default=.02, help='reward factor seen by the learner; with gamma '
                   '0.999 the raw values (~1000) would swamp the policy gradient in the shared extractor')
    g = p.add_argument_group('auxiliary losses and curriculum')
    g.add_argument('--sym-coef', type=float, default=1., help='mirror-symmetry loss weight')
    g.add_argument('--assist-coef', type=float, default=0., help='return-assist imitation weight at the start')
    g.add_argument('--assist-until', type=float, default=1., help='training fraction at which it would reach 0')
    g.add_argument('--assist-floor', type=float, default=0., help='lower bound of the imitation weight')
    g.add_argument('--smooth-ramp', type=int, nargs=2, metavar=('START', 'END'),
                   help='raise the smoothness weight linearly from --smooth-from (until START) to the config value (END)')
    g.add_argument('--smooth-from', type=float, default=.2)
    g = p.add_argument_group('output')
    g.add_argument('--checkpoint', type=int, default=250_000)
    g.add_argument('--eval-every', type=int, default=500_000)
    g.add_argument('--print-every', type=int, default=20_000)
    return p.parse_args()


def build_model(args, venv):
    def learning_rate(remaining):
        return args.lr*remaining

    hyper = dict(target_kl=args.target_kl, n_steps=args.n_steps, batch_size=args.batch, n_epochs=args.epochs,
                 gamma=args.gamma, gae_lambda=.95, clip_range=.2, clip_range_vf=None, ent_coef=args.ent_coef,
                 vf_coef=.5, max_grad_norm=.5, use_sde=True, sde_sample_freq=-1, seed=args.seed, device=args.device)
    extra = dict(sym_coef=args.sym_coef, assist_coef=args.assist_coef, assist_until=args.assist_until,
                 assist_floor=args.assist_floor)
    if not args.init:
        return SymmetricPPO(NormalizedSDEPolicy, venv, learning_rate=learning_rate,
                            policy_kwargs=policy_kwargs(args.log_std_init), **hyper, **extra)
    if args.assist_coef:
        extra['rollout_buffer_class'] = AssistRolloutBuffer
    return SymmetricPPO.load(args.init, env=venv, custom_objects=dict(learning_rate=learning_rate), **hyper, **extra)


def main():
    args = parse_args()
    run = ROOT/'runs'/args.name
    run.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    config['randomization']['enabled'] = not args.no_randomize
    (run/'args.json').write_text(json.dumps(vars(args), indent=2))
    (run/'config.json').write_text(json.dumps(config, indent=2))

    venv = ScaleReward(VecMonitor(SubprocVecEnv([make_env(i, args.seed, config) for i in range(args.workers)],
                                                start_method='spawn')), args.reward_scale)
    progress = Progress(args, run, config)
    try:
        model = build_model(args, venv)
        model.set_logger(configure(str(run), ['csv']))
        checkpoints = CheckpointCallback(max(1, args.checkpoint//args.workers), str(run/'checkpoints'), 'model')
        model.learn(args.steps, callback=CallbackList([checkpoints, progress]))
        model.save(run/'model')
    finally:
        venv.close()
        progress.close()
    result = evaluate.evaluate_model(run/'model.zip', config, workers=args.workers+2)
    (run/'final_eval.json').write_text(json.dumps({k: dict(summary=s, episodes=e) for k, (s, e) in result.items()}, indent=2))
    for name, (summary, _) in result.items():
        print('final eval', evaluate.line(name, summary), flush=True)


if __name__ == '__main__':
    main()
