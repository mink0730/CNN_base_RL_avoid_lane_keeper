"""PPO training (Stable-Baselines3) on RaspbotLane; first run: no domain randomization.

Hyperparameters start from Kalapos et al.'s RLlib config (gamma 0.99, GAE lambda 0.95, clip
0.2, value clip 0.2, vf coef 0.5, entropy 0, grad clip 0.5, batch 4096, minibatch 128) with
SB3's NatureCNN, which is the Mnih et al. network the paper uses. Changes and why:
- lr 1e-4 (paper 5e-5 with RLlib's 30 SGD epochs; SB3 runs 10 epochs per batch);
- log_std_init -0.5 (initial steering std 0.61 instead of 1.0: with std 1 most samples
  saturate at +-1, i.e. near bang-bang exploration; see results/demo/untrained_policy.mp4).

Outputs in runs/<name>/: progress.csv (SB3 logger), checkpoints every --checkpoint steps,
eval.csv (fixed Step 6 evaluation subset during training), model.zip, final_eval.json.
Training never renders anything besides the 84x84 observation.

    python -m training.train --name ppo_nodr_1m --steps 1000000
    python -m training.train --name ppo_dr_2m_kl --steps 2000000 --randomize --target-kl 0.03 --lr-schedule linear
    python -m training.train --name ppo_dr_tau_ramp --steps 2000000 --randomize --target-kl 0.03 --lr-schedule linear \
        --smooth-ramp 300000 800000 --smooth-from 0.2

Step 9-4: ppo_dr_2m (no KL limit, constant lr) learned well up to 600k steps, then updates with
approx KL 0.4-5 pushed the steering mean past +-1 and it never recovered; --target-kl and
--lr-schedule linear guard against that.
ppo_dr_tau_s1 (smooth_weight 1.0 from the start) never learned: the exploration noise alone
(std ~0.6) cost ~0.7/step, so ending the episode at once was optimal. --smooth-ramp starts at
--smooth-from and raises the weight linearly to the config value between two step counts.

O-5 (obstacle avoidance): --config configs/avoid_env.json gives a Dict observation (image +
sonar); the policy is then MultiInputPolicy with training.policy_net.SonarFusionExtractor.
--init-cnn copies the CNN of a trained lane policy into it (the rest starts fresh).
    python -m training.train --config configs/avoid_env.json --name avoid_smoke --steps 20000 --workers 4
"""
import argparse
from collections import Counter
import json
import os
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class SB3Policy:
    """Adapter: SB3 model -> baselines.evaluate policy (obs, info, task) -> a."""
    def __init__(self, model, deterministic=True):
        self.model, self.deterministic = model, deterministic

    def __call__(self, obs, info, task):
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return float(action[0])


def fmt_time(seconds):
    seconds = int(max(seconds, 0))
    return f'{seconds//3600}:{seconds//60%60:02d}:{seconds%60:02d}'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--name', default='ppo_nodr')
    parser.add_argument('--config', default=str(ROOT/'configs/rl_env.json'),
                        help='environment config (configs/avoid_env.json for obstacle avoidance)')
    parser.add_argument('--init-cnn', help='copy the CNN of this lane-following model.zip into the multimodal policy')
    parser.add_argument('--steps', type=int, default=1_000_000)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--n-steps', type=int, default=512, help='steps per worker per update (8 x 512 = 4096)')
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--target-kl', type=float, default=None,
                        help='stop the epochs of an update once approx KL > 1.5x this (SB3); e.g. 0.03')
    parser.add_argument('--lr-schedule', choices=['constant', 'linear'], default='constant',
                        help='linear: lr decays to 0 over training')
    parser.add_argument('--log-std-init', type=float, default=-.5)
    parser.add_argument('--gamma', type=float, default=.99, help='discount factor')
    parser.add_argument('--ent-coef', type=float, default=0., help='entropy bonus coefficient')
    parser.add_argument('--sym-coef', type=float, default=0.,
                        help='mirror-symmetry loss weight (training/symmetric_ppo.py; needs the sonar config)')
    parser.add_argument('--assist-coef', type=float, default=0.,
                        help='return-assist imitation weight (training/symmetric_ppo.py; needs --sym-coef and a config '
                             'with return_assist enabled)')
    parser.add_argument('--assist-until', type=float, default=.6,
                        help='fraction of the training at which the assist weight has fallen linearly to 0')
    parser.add_argument('--assist-floor', type=float, default=0.,
                        help='assist weight kept to the end of the training (0: falls to 0 at --assist-until)')
    parser.add_argument('--clip-vf', type=float, default=.2,
                        help='value clip range in return units (0: off). SB3 clips the change of the value '
                             'prediction by this absolute amount, too tight once returns are in the hundreds')
    parser.add_argument('--reward-scale', type=float, default=1.,
                        help='multiply the rewards the learner sees by this (after VecMonitor, so logged '
                             'returns stay raw). Keeps the value loss from swamping the policy gradient in '
                             'the shared extractor when returns are large (gamma 0.999: values ~1000)')
    parser.add_argument('--sde', action='store_true',
                        help='gSDE exploration: noise = latent features x a random matrix, so it stays '
                             'consistent over consecutive frames (a sustained swerve) instead of white noise')
    parser.add_argument('--sde-sample-freq', type=int, default=-1,
                        help='redraw the gSDE noise matrix every N steps (-1: once per rollout)')
    parser.add_argument('--checkpoint', type=int, default=100_000)
    parser.add_argument('--eval-every', type=int, default=200_000)
    parser.add_argument('--eval-episodes', type=int, default=10)
    parser.add_argument('--randomize', action='store_true', help='Step 9 domain randomization (rl_env.json ranges)')
    parser.add_argument('--init', help='start from this model.zip instead of a random policy')
    parser.add_argument('--init-widen', help='start from this model.zip trained without the direction input '
                        '(observation.direction_input): its weights, zeros for the new input, fresh optimizer')
    parser.add_argument('--smooth-ramp', type=int, nargs=2, metavar=('START', 'END'),
                        help='raise the reward smoothness weight linearly from --smooth-from (until START) '
                             'to the config value (at END)')
    parser.add_argument('--smooth-from', type=float, default=.2)
    parser.add_argument('--print-every', type=int, default=20_000, help='progress line interval (steps)')
    args = parser.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    from training.baselines import EVAL_EPISODES, evaluate
    from rlenv.lane_env import LaneTask, load_config
    from rlenv.vec_env import make_env

    run = ROOT/'runs'/args.name
    run.mkdir(parents=True, exist_ok=True)
    (run/'args.json').write_text(json.dumps(vars(args), indent=2))
    config = load_config(Path(args.config))
    config.setdefault('randomization', {})['enabled'] = bool(args.randomize)
    (run/'rl_env.json').write_text(json.dumps(config, indent=2))   # effective config snapshot
    nominal_config = json.loads(json.dumps(config))
    nominal_config['randomization']['enabled'] = False
    if 'sonar_randomization' in nominal_config:     # O-6: nominal sensor in the nominal evaluation
        nominal_config['sonar_randomization']['enabled'] = False

    venv = VecMonitor(SubprocVecEnv([make_env(i, args.seed, config, record_stats=False) for i in range(args.workers)],
                                    start_method='spawn'))
    if args.reward_scale != 1.:
        from stable_baselines3.common.vec_env import VecEnvWrapper

        class ScaleReward(VecEnvWrapper):
            def reset(self):
                return self.venv.reset()

            def step_wait(self):
                obs, reward, done, infos = self.venv.step_wait()
                return obs, reward*args.reward_scale, done, infos

        venv = ScaleReward(venv)
    lr = args.lr if args.lr_schedule == 'constant' else (lambda remaining: args.lr*remaining)
    hyper = dict(learning_rate=lr, target_kl=args.target_kl, n_steps=args.n_steps, batch_size=args.batch, n_epochs=args.epochs,
                 gamma=args.gamma, gae_lambda=.95, clip_range=.2, clip_range_vf=args.clip_vf or None, ent_coef=args.ent_coef, vf_coef=.5,
                 max_grad_norm=.5, seed=args.seed, device='cuda', verbose=0)
    if args.sde:
        hyper.update(use_sde=True, sde_sample_freq=args.sde_sample_freq)
    if args.sym_coef:
        if not config.get('sonar', {}).get('enabled'):
            parser.error('--sym-coef needs a config with the sonar enabled')
        from training.symmetric_ppo import SymmetricPPO
        Algo = SymmetricPPO
    else:
        Algo = PPO
    direction_input = bool(config.get('observation', {}).get('direction_input', False))
    assist = {}
    if args.assist_coef:
        if not args.sym_coef:
            parser.error('--assist-coef needs --sym-coef (SymmetricPPO)')
        if not config.get('return_assist', {}).get('enabled'):
            parser.error('--assist-coef needs a config with return_assist enabled')
        from training.symmetric_ppo import AssistRolloutBuffer
        assist = dict(assist_coef=args.assist_coef, assist_until=args.assist_until, assist_floor=args.assist_floor)
    if args.init and args.init_widen:
        parser.error('use --init or --init-widen, not both')
    if args.init_widen and not direction_input:
        parser.error('--init-widen needs a config with observation.direction_input')
    if args.init:   # continue from a trained policy (same network); optimizer state is reloaded too
        model = Algo.load(args.init, env=venv, custom_objects=dict(learning_rate=lr), **{k: v for k, v in hyper.items() if k != 'learning_rate'},
                          **(dict(assist, rollout_buffer_class=AssistRolloutBuffer) if assist else {}))
        if args.sym_coef:
            model.sym_coef = args.sym_coef
            model.direction_input = direction_input
        if not assist and getattr(model, 'assist_coef', 0.):
            model.assist_coef = 0.   # a saved assist model would otherwise restart its imitation schedule at full weight
            print('loaded model had assist_coef; imitation off for this run (pass --assist-coef to keep it)', flush=True)
    elif config.get('sonar', {}).get('enabled'):
        from training.policy_net import load_lane_cnn, policy_kwargs
        from training.policy_net import NormalizedSDEPolicy
        model = Algo(NormalizedSDEPolicy if args.sde else 'MultiInputPolicy', venv,
                     policy_kwargs=policy_kwargs(args.log_std_init), **hyper,
                     **(dict(sym_coef=args.sym_coef, direction_input=direction_input, **assist) if args.sym_coef else {}))
        if args.init_widen:
            from training.policy_net import load_widened
            print('widened for the direction input:', ', '.join(load_widened(model.policy, args.init_widen)), flush=True)
        if args.init_cnn:
            print('copied lane CNN tensors:', ', '.join(load_lane_cnn(model.policy, args.init_cnn)), flush=True)
    else:
        if args.init_cnn:
            parser.error('--init-cnn needs a config with the sonar enabled')
        model = PPO('CnnPolicy', venv, policy_kwargs=dict(log_std_init=args.log_std_init), **hyper)
    model.set_logger(configure(str(run), ['csv']))
    avoid = bool(config.get('obstacles', {}).get('enabled'))
    if avoid:   # O-7: obstacle-avoidance evaluation sets (training/evaluate_avoid.py)
        from training import evaluate_avoid
        eval_task = LaneTask(evaluate_avoid.set_config(config, 'nominal'))
        eval_task_dr = LaneTask(evaluate_avoid.set_config(config, 'randomized'))
    else:
        eval_task = LaneTask(nominal_config)
        # Randomized evaluation: the same 40 starts, each with a fixed Conditions draw (seeded).
        eval_task_dr = LaneTask(config) if args.randomize else None

    smooth_target = config['reward']['smooth_weight']

    def smooth_weight(n):
        if not args.smooth_ramp:
            return smooth_target
        start, end = args.smooth_ramp
        f = min(max((n-start)/max(end-start, 1), 0.), 1.)
        return args.smooth_from+(smooth_target-args.smooth_from)*f

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.smooth = None
            self.start = time.time()
            self.next_eval = args.eval_every
            self.next_print = args.print_every
            self.window = Counter()          # end reasons of episodes finished since the last line
            self.episodes = 0
            print(f'training {args.name}: {args.steps:,} steps, {args.workers} workers; '
                  f'columns: progress | elapsed / remaining | speed | episodes finished in window: '
                  f'completed (time limit) / left lane / right lane / wrong way | mean return, length '
                  f'(last 100 episodes)', flush=True)
            if avoid:
                (run/'eval.csv').write_text('steps,set,visible_success,visible,hidden_success,hidden,free_success,free,'
                                            'collisions,free_inner_fraction,free_outer_rms_cte_m,visible_return\n')
            else:
                (run/'eval.csv').write_text('steps,set,completed,episodes,distance_m,rms_cte_m,mean_abs_action_change,'
                                            'saturated_fraction,episode_return\n')

        def _on_rollout_start(self):
            w = round(smooth_weight(self.num_timesteps), 4)
            if w != self.smooth:
                got = self.training_env.env_method('set_smooth_weight', w)
                assert all(abs(g-w) < 1e-9 for g in got), got
                self.smooth = w
            self.logger.record('train/smooth_weight', self.smooth)

        def _on_step(self):
            n = self.num_timesteps
            if assist:   # share of frames in the go-back state (info['assist'])
                self.window['_assist'] += sum(i.get('assist', 0.) for i in self.locals['infos'])
                self.window['_frames'] += len(self.locals['infos'])
            for done, info in zip(self.locals['dones'], self.locals['infos']):
                if done:
                    self.window[info.get('end_reason') or 'time_limit'] += 1
                    self.episodes += 1
            if n >= self.next_print:
                self.next_print += args.print_every
                buf = self.model.ep_info_buffer
                mean_r = np.mean([e['r'] for e in buf]) if buf else float('nan')
                mean_l = np.mean([e['l'] for e in buf]) if buf else float('nan')
                elapsed = time.time()-self.start
                rate = n/elapsed
                w = self.window
                total = sum(v for k, v in w.items() if not k.startswith('_'))
                assist_text = (f' | assist {100*w["_assist"]/max(1, w["_frames"]):4.1f}% of frames, w {self.model.assist_weight():.2f}'
                               if assist else '')
                if 'collision' in w or 'off_road' in w or config.get('obstacles', {}).get('enabled'):
                    ends = (f'{w["time_limit"]:3d} done / {w["collision"]:3d} hit / {w["off_road"]:3d} off / '
                            f'{w["wrong_way"]:2d} WW')
                else:
                    ends = (f'{w["time_limit"]:3d} done / {w["left_lane"]:3d} L / {w["right_lane"]:3d} R / '
                            f'{w["wrong_way"]:2d} WW')
                print(f'[{min(100, 100*n/args.steps):5.1f}%] {n:>9,} steps | {fmt_time(elapsed)} / {fmt_time((args.steps-n)/rate)} left '
                      f'| {rate:4.0f}/s | {total:3d} ep: {ends} | return {mean_r:6.1f}, length {mean_l:5.1f} '
                      f'| total episodes {self.episodes:,} | smooth w {self.smooth:.2f}{assist_text}', flush=True)
                self.window = Counter()
            if n >= self.next_eval:
                self.next_eval += args.eval_every
                for name, task in (('nominal', eval_task), ('randomized', eval_task_dr)):
                    if task is None:
                        continue
                    if avoid:
                        summary, _ = evaluate_avoid.evaluate(task, SB3Policy(self.model))
                        v, h, fr = summary['visible'], summary['hidden'], summary['free']
                        hits = sum(summary[g]['end_reasons'].get('collision', 0) for g in ('visible', 'hidden'))
                        with open(run/'eval.csv', 'a') as f:
                            f.write(f"{n},{name},{v['success']},{v['episodes']},{h['success']},{h['episodes']},"
                                    f"{fr['success']},{fr['episodes']},{hits},{fr['inner_fraction']:.4f},"
                                    f"{fr['outer_rms_cte_m'] or 0:.4f},{v['episode_return']:.1f}\n")
                        print(f'  eval @ {n} ', evaluate_avoid.line(name, summary), flush=True)
                        continue
                    summary, _ = evaluate(task, SB3Policy(self.model), count=args.eval_episodes)
                    with open(run/'eval.csv', 'a') as f:
                        f.write(f"{n},{name},{summary['completed']},{summary['episodes']},{summary['distance_m']:.3f},"
                                f"{summary['rms_cte_m']:.4f},{summary['mean_abs_action_change']:.4f},"
                                f"{summary['saturated_fraction']:.3f},{summary['episode_return']:.1f}\n")
                    print(f'  eval @ {n} ({name}): {summary["completed"]}/{summary["episodes"]} completed, '
                          f'distance {summary["distance_m"]:.2f} m, rms cte {summary["rms_cte_m"]:.3f}, '
                          f'|da| {summary["mean_abs_action_change"]:.3f}', flush=True)
            return True

    callbacks = CallbackList([CheckpointCallback(max(1, args.checkpoint//args.workers), str(run/'checkpoints'), 'model'),
                              Progress()])
    try:
        model.learn(args.steps, callback=callbacks)
        model.save(run/'model')
        if avoid:   # full sets in worker processes, after the training workers are gone
            venv.close()
            result = evaluate_avoid.evaluate_model(run/'model.zip', config, workers=args.workers+2)
            (run/'final_avoid_eval.json').write_text(json.dumps(
                {k: dict(summary=sm, episodes=ep) for k, (sm, ep) in result.items()}, indent=2))
            for name, (summary, _) in result.items():
                print('final eval', evaluate_avoid.line(name, summary), flush=True)
        for name, task in (() if avoid else (('nominal', eval_task), ('randomized', eval_task_dr))):
            if task is None:
                continue
            summary, episodes = evaluate(task, SB3Policy(model), count=EVAL_EPISODES)
            path = run/('final_eval.json' if name == 'nominal' else 'final_eval_randomized.json')
            path.write_text(json.dumps(dict(summary=summary, episodes=episodes), indent=2))
            print(f"final eval {name} ({summary['episodes']} episodes): {summary['completed']} completed "
                  f"(ccw {summary['completed_ccw']}, cw {summary['completed_cw']}), rms cte {summary['rms_cte_m']:.3f} m, "
                  f"worst |cte| {summary['worst_abs_cte_m']:.3f} m, return {summary['episode_return']:.1f} -> {path}", flush=True)
    finally:
        venv.close()
        eval_task.close()
        if eval_task_dr is not None:
            eval_task_dr.close()


if __name__ == '__main__':
    main()
