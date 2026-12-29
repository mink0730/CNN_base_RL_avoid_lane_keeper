"""Record a policy driving: front camera, policy input and top view side by side.

Two fixed episodes (one per driving direction) with an obstacle ahead, by default with domain
randomization, glare and roadside clutter. Needs ffmpeg.

    python -m training.record_video models/avoid.zip --out demo.mp4 [--nominal] [--hidden]
"""
import argparse
import os
import subprocess

os.environ.setdefault('MUJOCO_GL', 'egl')

import cv2
import numpy as np

from rlenv.lane_env import CONFIG, LaneTask, load_config
from rlenv.track import LINES_PX, rounded_rectangle
from training.evaluate import SB3Policy, set_config

EPISODES = [dict(seed=8102, options=dict(direction='ccw', station=2.3, lateral=0., heading=0., obstacles=True)),
            dict(seed=8103, options=dict(direction='cw', station=.8, lateral=0., heading=0., obstacles=True))]
WIDTH, HEIGHT = 1396, 470
LINE_COLORS = {'outer_white': (235, 235, 235), 'yellow': (40, 210, 240), 'inner_white': (235, 235, 235)}  # BGR


class TopView:
    """Course from above with the driven path, obstacles (red) and roadside objects (orange)."""
    def __init__(self, size=(420, 336), margin=14):
        self.w, self.h = size
        lines = {name: rounded_rectangle(*params) for name, params in LINES_PX.items()}
        points = np.vstack(list(lines.values()))
        lo, hi = points.min(0), points.max(0)
        self.scale = min((self.w-2*margin)/(hi[0]-lo[0]), (self.h-2*margin)/(hi[1]-lo[1]))
        self.offset = np.array([self.w, self.h])/2-(lo+hi)/2*self.scale*np.array([1, -1])
        self.base = np.full((self.h, self.w, 3), 30, np.uint8)
        for name, pts in lines.items():
            cv2.polylines(self.base, [self.px(pts)], True, LINE_COLORS[name], 2, cv2.LINE_AA)

    def px(self, xy):
        xy = np.atleast_2d(xy)
        return np.round(np.column_stack((xy[:, 0]*self.scale, -xy[:, 1]*self.scale))+self.offset).astype(np.int32)

    def dot(self, img, x, y, radius, color):
        cv2.circle(img, tuple(int(v) for v in self.px((x, y))[0]), radius, color, -1, cv2.LINE_AA)

    def draw(self, trail, yaw, task):
        img = self.base.copy()
        cv2.polylines(img, [self.px(np.array(trail))], False, (80, 120, 255), 2, cv2.LINE_AA)
        for o in task.obstacles:
            self.dot(img, o.world.x, o.world.y, 6, (40, 40, 230))
        for c in task.realism.clutter if task.realism is not None else []:
            self.dot(img, c.x, c.y, 5, (0, 150, 255))
        x, y = trail[-1]
        tip = self.px((x+.12*np.cos(yaw), y+.12*np.sin(yaw)))[0]
        self.dot(img, x, y, 5, (255, 180, 60))
        cv2.arrowedLine(img, tuple(int(v) for v in self.px((x, y))[0]), tuple(int(v) for v in tip), (255, 180, 60), 2,
                        tipLength=.4)
        return img


def put(img, lines, x, y, scale=.55):
    for i, text in enumerate(lines):
        for color, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(img, text, (x, y+i*26), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def compose(task, obs, info, action, top, trail):
    def bgr(rgb, size, interpolation):
        return cv2.cvtColor(cv2.resize(rgb, size, interpolation=interpolation), cv2.COLOR_RGB2BGR)
    canvas = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    canvas[:360, :640] = bgr(task.camera_frame(), (640, 360), cv2.INTER_AREA)
    canvas[12:348, 640:976] = bgr(obs['image'][..., 6:9], (336, 336), cv2.INTER_NEAREST)
    canvas[12:348, 976:1396] = top.draw(trail, info['yaw'], task)
    put(canvas, ['front camera'], 10, 24)
    put(canvas, ['policy input 84x84'], 650, 36)
    put(canvas, ['top view'], 986, 36)
    sonar = obs['sonar']
    distance = f'{sonar[0]*task.sonar_thread.range_m*100:.0f} cm' if sonar[3] > 0 else 'none'
    put(canvas, [f'{info["direction"]}   t {info["time"]:5.2f} s   steering {action:+.2f}   sonar {distance}',
                 f'lane {info["lane"]}   lateral error {info["cte"]*100:+5.1f} cm   distance {info["distance"]:.2f} m   '
                 f'{info["end_reason"] or ""}'], 10, 400, .65)
    return canvas


def record(policy, task, path, hidden=False):
    ffmpeg = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s',
                               f'{WIDTH}x{HEIGHT}', '-r', '30', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                               '-crf', '26', str(path)], stdin=subprocess.PIPE)
    top = TopView()
    try:
        for start in EPISODES:
            obs, info = task.reset(seed=start['seed'], options=dict(start['options'], hidden=hidden))
            trail, done, passed = [(info['x'], info['y'])], False, 0
            while not done:
                a = policy(obs, info, task)
                obs, _, terminated, truncated, info = task.step([a])
                trail.append((info['x'], info['y']))
                passed = max(passed, info['passed'])        # an obstacle counts as ahead again after half a lap
                done = terminated or truncated
                frame = compose(task, obs, info, a, top, trail).tobytes()
                ffmpeg.stdin.write(frame)
            for _ in range(30):
                ffmpeg.stdin.write(frame)
            print(f'{info["direction"]}: {info["end_reason"]}, {info["distance"]:.2f} m, obstacles passed {passed}')
    finally:
        ffmpeg.stdin.close()
        ffmpeg.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('model', help='SB3 model .zip')
    parser.add_argument('--config', default=str(CONFIG))
    parser.add_argument('--out', default='demo.mp4')
    parser.add_argument('--nominal', action='store_true', help='no randomization')
    parser.add_argument('--hidden', action='store_true', help='obstacles invisible to the camera (sonar only)')
    args = parser.parse_args()
    from stable_baselines3 import PPO
    policy = SB3Policy(PPO.load(args.model, device='cpu'))
    task = LaneTask(set_config(load_config(args.config), 'nominal' if args.nominal else 'randomized'))
    try:
        record(policy, task, args.out, args.hidden)
    finally:
        task.close()
    print('wrote', args.out)


if __name__ == '__main__':
    main()
