"""Watch a policy drive: offline video of a few episodes (not used during training).

Training renders only the 84x84 policy input, offscreen, and never shows anything. This
script is the separate, on-demand way to look at a policy. Each video frame shows:
  left   front camera as the policy's camera sees it (wide lens + NoIR color, full 960x540)
  middle the policy input: newest of the three stacked 84x84 frames (enlarged x4)
  right  top view of the course with the trajectory so far
  text   direction, time, steering a, PWM, reward, return, cte, end reason

    python -m training.demo_policy                                  # untrained (random-init) PPO policy
    python -m training.demo_policy --model runs/x/model.zip         # a trained SB3 model
"""
import argparse
import os
import subprocess
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import cv2
import numpy as np

from training.baselines import episode_starts
from rlenv.lane_env import RaspbotLaneEnv
from rlenv.track import LINES_PX, rounded_rectangle

ROOT = Path(__file__).resolve().parents[1]
LINE_COLORS = {'outer_white': (235, 235, 235), 'yellow': (40, 210, 240), 'inner_white': (235, 235, 235)}  # BGR


class TopView:
    def __init__(self, size=(420, 336), margin=14):
        self.w, self.h = size
        lines = {name: rounded_rectangle(*params) for name, params in LINES_PX.items()}
        allp = np.vstack(list(lines.values()))
        lo, hi = allp.min(0), allp.max(0)
        self.scale = min((self.w-2*margin)/(hi[0]-lo[0]), (self.h-2*margin)/(hi[1]-lo[1]))
        self.offset = np.array([self.w, self.h])/2-(lo+hi)/2*self.scale*np.array([1, -1])
        self.base = np.full((self.h, self.w, 3), 30, np.uint8)
        for name, pts in lines.items():
            cv2.polylines(self.base, [self.px(pts)], True, LINE_COLORS[name], 2, cv2.LINE_AA)

    def px(self, xy):
        xy = np.atleast_2d(xy)
        return np.round(np.column_stack((xy[:, 0]*self.scale, -xy[:, 1]*self.scale))+self.offset).astype(np.int32)

    def draw(self, trail, yaw):
        img = self.base.copy()
        if len(trail) > 1:
            cv2.polylines(img, [self.px(np.array(trail))], False, (80, 120, 255), 2, cv2.LINE_AA)
        p = self.px(trail[-1])[0]
        tip = self.px(np.array(trail[-1])+.12*np.array([np.cos(yaw), np.sin(yaw)]))[0]
        cv2.circle(img, tuple(int(v) for v in p), 5, (60, 60, 255), -1)
        cv2.arrowedLine(img, tuple(int(v) for v in p), tuple(int(v) for v in tip), (60, 60, 255), 2, tipLength=.4)
        return img


def put(img, lines, x=10, y=24, scale=.55):
    for i, text in enumerate(lines):
        cv2.putText(img, text, (x, y+i*22), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (x, y+i*22), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def conditions_line(c):
    return (f'randomized: exposure {c.exposure:.2f}  gamma {c.gamma:.2f}  gain {"/".join(f"{g:.2f}" for g in c.channel_gain)}  '
            f'pitch {c.pitch_deg:+.1f} deg  torque x{c.torque:.2f}  dead zone {c.dead_zone*255:.0f}  latency {c.latency_s*1000:.0f} ms')


def compose(env, obs, info, ret, reward, a, episode, top, trail, label):
    camera = cv2.cvtColor(cv2.resize(env.render(), (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
    small = cv2.cvtColor(cv2.resize(obs[..., 6:9], (336, 336), interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR)
    view = top.draw(trail, info['yaw'])
    canvas = np.zeros((360+150, 640+336+420, 3), np.uint8)
    canvas[:360, :640] = camera
    canvas[12:348, 640:976] = small
    canvas[12:348, 976:1396] = view
    put(canvas, ['front camera (960x540, wide lens, NoIR)'], 10, 24)
    put(canvas, ['policy input 84x84 (newest)'], 650, 36)
    put(canvas, ['top view'], 986, 36)
    pwm = info['pwm'] or (0, 0)
    end = info.get('end_reason') or ''
    put(canvas, [f'{label}   episode {episode}   direction {info["direction"]}   t {info["time"]:5.2f} s   frame {info["frame"]}',
                 f'steering a {a:+.2f}   PWM L {pwm[0]:3d} R {pwm[1]:3d}   cte {info["cte"]*100:+5.1f} cm   heading err {np.degrees(info["heading_error"]):+5.1f} deg',
                 f'reward {reward:+.3f}   return {ret:7.2f}   distance {info["distance"]:.2f} m   {end}']
        + ([conditions_line(env.task.conditions)] if env.task.conditions.changed() else []), 10, 392, .6)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--model', help='SB3 PPO model .zip; default: untrained policy')
    parser.add_argument('--episodes', type=int, default=4)
    parser.add_argument('--indices', type=int, nargs='+', help='evaluation-set episode indices (0-39) instead of the first N')
    parser.add_argument('--deterministic', action='store_true', help='use the mean action (default: sample, as in training)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--randomize', action='store_true', help='Step 9 randomized conditions (seeded per episode)')
    parser.add_argument('--out', default=str(ROOT/'results/demo/untrained_policy.mp4'))
    args = parser.parse_args()
    from stable_baselines3 import PPO
    import json
    from rlenv.lane_env import CONFIG
    config = json.loads(CONFIG.read_text())
    config['randomization']['enabled'] = bool(args.randomize)
    env = RaspbotLaneEnv(config, render_mode='rgb_array')
    if args.model:
        model, label = PPO.load(args.model, device='cpu'), Path(args.model).stem
    else:
        model, label = PPO('CnnPolicy', env, seed=args.seed, device='cpu'), 'untrained policy (random init)'
    label += ' (mean action)' if args.deterministic else ' (sampled)'
    top = TopView()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    width, height = 640+336+420, 360+150
    ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                               '-s', f'{width}x{height}', '-r', '30', '-i', '-', '-c:v', 'libx264',
                               '-pix_fmt', 'yuv420p', '-crf', '23', str(out)], stdin=subprocess.PIPE)
    summary = []
    try:
        starts = episode_starts(env.task, 40, 2026)
        chosen = args.indices if args.indices else list(range(args.episodes))
        for episode, start in zip(chosen, (starts[i] for i in chosen)):
            obs, info = env.reset(seed=start['seed'], options=start['options'])
            trail, ret, reward, a = [(info['x'], info['y'])], 0., 0., 0.
            ffmpeg.stdin.write(compose(env, obs, info, ret, reward, a, episode, top, trail, label).tobytes())
            while True:
                action, _ = model.predict(obs, deterministic=args.deterministic)
                a = float(np.clip(action[0], -1, 1))
                obs, reward, terminated, truncated, info = env.step(action)
                ret += reward
                trail.append((info['x'], info['y']))
                ffmpeg.stdin.write(compose(env, obs, info, ret, reward, a, episode, top, trail, label).tobytes())
                if terminated or truncated:
                    break
            for _ in range(30):                                   # hold the last frame 1 s
                ffmpeg.stdin.write(compose(env, obs, info, ret, reward, a, episode, top, trail, label).tobytes())
            summary.append((info['direction'], round(info['time'], 2), round(info['distance'], 2), round(ret, 1), info['end_reason']))
            print(f'episode {episode}: {summary[-1]}', flush=True)
    finally:
        ffmpeg.stdin.close()
        ffmpeg.wait()
        env.close()
    print(f'video: {out}')


if __name__ == '__main__':
    main()
