"""O-8: watch a training run improve: the same two episodes driven by each 1M-step checkpoint.

For checkpoint model_<k>_steps.zip of runs/<name>/checkpoints this writes
results/progress/<name>/<k/1e6>M.mp4 with two fixed episodes (same seeds for every checkpoint,
so videos compare like for like), randomized conditions including the O-8 glare, sonar errors
and clutter (configs/avoid_env_o8.json), mean action. Each video frame shows:
  left    front camera (full frame, without the glare, which is drawn at 84x84 only)
  middle  top: the 84x84 frame with glare before HSV; bottom: the HSV policy input
  right   top view: trajectory, obstacles (red), roadside clutter (orange)
  text    checkpoint, episode, steering, sonar distance, end reason

    python -m training.progress_videos --run avoid_o8_hsv_8m --steps 1000000
    python -m training.progress_videos --run avoid_o8_hsv_8m --wait 2000000   # wait for it first
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import cv2
import numpy as np

import rlenv.lane_env as lane_env
from rlenv.lane_env import LaneTask
from training.demo_policy import TopView, put

ROOT = Path(__file__).resolve().parents[1]
# (seed, options): one ccw and one cw episode with an obstacle ahead, glare (2-3 tube lights, image
# bands) and roadside clutter; seeds picked once so every checkpoint drives the same episodes
EPISODES = [dict(seed=8102, options=dict(direction="ccw", station=2.3, lateral=0., heading=0., obstacles=True, hidden=False)),
            dict(seed=8103, options=dict(direction="cw", station=0.8, lateral=0., heading=0., obstacles=True, hidden=False))]


class Tap:
    """Keeps the last pre-HSV frame the env segmented."""
    def __init__(self, fn):
        self.fn, self.last = fn, None

    def __call__(self, rgb):
        self.last = rgb.copy()
        return self.fn(rgb)


def frame(task, tap, obs, info, a, top, trail, label, episode):
    camera = cv2.cvtColor(cv2.resize(task.camera_frame(), (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
    raw = cv2.cvtColor(cv2.resize(tap.last, (252, 252), interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(cv2.resize(obs['image'][..., 6:9], (252, 252), interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR)
    view = top.draw(trail, info['yaw'])
    for o in task.obstacles:
        cv2.circle(view, tuple(int(v) for v in top.px((o.world.x, o.world.y))[0]), 6, (40, 40, 230), -1)
    for c in (task.realism.clutter if task.realism is not None else []):
        cv2.circle(view, tuple(int(v) for v in top.px((c.x, c.y))[0]), 5, (0, 150, 255), -1)
    canvas = np.zeros((520, 640+262+420, 3), np.uint8)
    canvas[:360, :640] = camera
    canvas[4:256, 645:897] = raw
    canvas[262:514, 645:897] = hsv
    canvas[12:348, 902:1322] = view
    put(canvas, ['front camera'], 10, 24)
    put(canvas, ['84x84 with glare'], 650, 24, .5)
    put(canvas, ['policy input (HSV)'], 650, 282, .5)
    sonar = obs['sonar']
    d = f'{sonar[0]*task.sonar_thread.range_m*100:5.1f} cm' if sonar[3] > 0 else '  none '
    put(canvas, [f'{label}   episode {episode}   {info["direction"]}   t {info["time"]:5.2f} s',
                 f'steering {a:+.2f}   sonar {d}   lane {info.get("lane", "")}   cte {info["cte"]*100:+5.1f} cm',
                 f'distance {info["distance"]:.2f} m   {info.get("end_reason") or ""}'], 10, 392, .6)
    return canvas


def render(run, steps):
    from stable_baselines3 import PPO
    run_dir = ROOT/'runs'/run
    model = PPO.load(run_dir/'checkpoints'/f'model_{steps}_steps.zip', device='cpu')
    cfg = json.loads((run_dir/'rl_env.json').read_text())
    cfg['randomization']['enabled'] = True
    cfg['sonar_randomization']['enabled'] = True
    tap = Tap(lane_env.hsv_segment)
    lane_env.hsv_segment = tap
    task = LaneTask(cfg)
    top = TopView()
    out = ROOT/'results'/'progress'/run/f'{steps/1e6:g}M.mp4'
    out.parent.mkdir(parents=True, exist_ok=True)
    width, height = 640+262+420, 520
    ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                               '-s', f'{width}x{height}', '-r', '30', '-i', '-', '-c:v', 'libx264',
                               '-pix_fmt', 'yuv420p', '-crf', '26', str(out)], stdin=subprocess.PIPE)
    label = f'{run} @ {steps/1e6:g}M steps'
    results = []
    try:
        for k, start in enumerate(EPISODES, 1):
            obs, info = task.reset(seed=start['seed'], options=start['options'])
            trail, a = [(info['x'], info['y'])], 0.
            ffmpeg.stdin.write(frame(task, tap, obs, info, a, top, trail, label, k).tobytes())
            while True:
                action, _ = model.predict(obs, deterministic=True)
                a = float(np.clip(action[0], -1, 1))
                obs, _, terminated, truncated, info = task.step(action)
                trail.append((info['x'], info['y']))
                ffmpeg.stdin.write(frame(task, tap, obs, info, a, top, trail, label, k).tobytes())
                if terminated or truncated:
                    break
            last = frame(task, tap, obs, info, a, top, trail, label, k).tobytes()
            for _ in range(45):
                ffmpeg.stdin.write(last)
            results.append(f'episode {k} ({info["direction"]}): {info["end_reason"]}, {info["distance"]:.2f} m, '
                           f'passed {info.get("passed", 0)}/{len(task.obstacles)}')
    finally:
        ffmpeg.stdin.close()
        ffmpeg.wait()
        task.close()
    print(f'video: {out}')
    for line in results:
        print(line)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', required=True)
    p.add_argument('--steps', type=int, help='render this checkpoint')
    p.add_argument('--wait', type=int, help='wait until this checkpoint exists, then render it')
    args = p.parse_args()
    steps = args.wait or args.steps
    path = ROOT/'runs'/args.run/'checkpoints'/f'model_{steps}_steps.zip'
    while args.wait and not path.exists():
        time.sleep(30)
    time.sleep(5 if args.wait else 0)     # let the checkpoint finish writing
    render(args.run, steps)


if __name__ == '__main__':
    main()
