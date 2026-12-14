"""O-1 check: where obstacles land, how big they are, and what the camera and sonar see.

    python -m tools.preview_obstacles [--samples 2000] [--frames 8] [--seed 0] [--config configs/avoid_env.json]

Writes results/obstacles/ (with --config: results/obstacles_<config name>/):
  placement.png   top view: lane lines and the footprints of 300 sampled obstacles (both directions)
  frames.png      camera frames (policy crop boxed) at episode start, with the sonar reading
  stats.json      size/offset statistics, rejection rate, how often an obstacle crosses a line
"""
import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import cv2
import numpy as np

from rlenv.lane_env import CONFIG, CROP_REGION, load_config
from rlenv.obstacle_course import ObstacleCourse, YELLOW_SIDE
from rlenv.track import DIRECTIONS, Track
from simulator.obstacles import ObstaclePool
from simulator.raspbot_core import RaspbotSim
from simulator.ultrasonic import Ultrasonic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/obstacles'
SCALE = 300          # px per m in the top view
MARGIN = 40


def to_px(points, origin):
    p = (np.asarray(points)-origin)*[SCALE, -SCALE]
    return np.round(p+[MARGIN, MARGIN]).astype(np.int32)


def footprint(world):
    if world.shape == 'cylinder':
        a = np.linspace(0, 2*math.pi, 24, endpoint=False)
        return np.column_stack((world.x+world.size[0]/2*np.cos(a), world.y+world.size[0]/2*np.sin(a)))
    c, s = math.cos(world.yaw), math.sin(world.yaw)
    hx, hy = world.size[0]/2, world.size[1]/2
    corners = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    return corners@np.array([[c, s], [-s, c]])+[world.x, world.y]


def placement(course, tracks, rng, samples):
    lines = tracks['ccw'].lines
    allpts = np.vstack(list(lines.values()))
    origin = np.array([allpts[:, 0].min(), allpts[:, 1].max()])-[.1, -.1]
    size = to_px(allpts, origin).max(0)+MARGIN+20
    img = np.full((size[1], size[0], 3), 40, np.uint8)
    for name, pts in lines.items():
        color = (0, 220, 255) if name == 'yellow' else (235, 235, 235)
        cv2.polylines(img, [to_px(pts, origin)], True, color, 2, cv2.LINE_AA)
    rows = []
    for i in range(samples):
        track = tracks[DIRECTIONS[i % 2]]
        lane = course.sample(rng, track, rng.uniform(0, track.length))[0]
        rows.append(lane)
        if i >= 300:          # statistics use every sample; the picture only the first 300
            continue
        color = (80, 80, 255) if track.direction == 'ccw' else (255, 140, 60)
        cv2.polylines(img, [to_px(footprint(lane.world), origin)], True, color, 1, cv2.LINE_AA)
    return img, rows


def stats(rows, course):
    across = np.array([r.half_across for r in rows])
    offset = np.array([r.offset for r in rows])
    width = np.array([r.world.size[1] for r in rows])
    hw = .138
    return dict(samples=len(rows), rejected_draws=course.rejected,
                cylinder_fraction=float(np.mean([r.world.shape == 'cylinder' for r in rows])),
                car_fraction=float(np.mean([r.world.shape == 'car' for r in rows])),
                width_m=[float(width.min()), float(np.median(width)), float(width.max())],
                offset_m=[float(offset.min()), float(offset.max())],
                crosses_yellow=float(np.mean(offset+across > hw)),
                crosses_outer_white=float(np.mean(offset-across < -hw)),
                blocks_lane_center=float(np.mean(np.abs(offset) < across)),
                pass_gap_m=[float(min(r.pass_gap for r in rows)), float(np.median([r.pass_gap for r in rows]))])


def frames(course, tracks, rng, count):
    sim = RaspbotSim()
    pool, sonar = ObstaclePool(sim), Ultrasonic(sim, seed=0)
    tiles = []
    try:
        for i in range(count):
            track = tracks[DIRECTIONS[i % 2]]
            start = rng.uniform(0, track.length)
            lane = course.sample(rng, track, start)
            pool.place([o.world for o in lane])
            sim.reset(*track.pose_at(start))
            gap = course.metrics(track, track.metrics(*sim.pose())['station'], lane)[0]['gap_ahead']
            frame = sim.render()[:, :, ::-1].copy()
            top, bottom, left, right = CROP_REGION
            cv2.rectangle(frame, (left, top), (right-1, bottom-1), (0, 255, 0), 2)
            o = lane[0]
            text = [f'{track.direction} {o.world.shape} w {o.world.size[1]*100:.0f} cm h {o.world.size[2]*100:.0f} cm '
                    f'offset {o.offset*100:+.0f} cm', f'gap {gap*100:.0f} cm  sonar {sonar.measure().text()}']
            for j, line in enumerate(text):
                cv2.putText(frame, line, (12, 34+36*j), cv2.FONT_HERSHEY_SIMPLEX, .9, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, line, (12, 34+36*j), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(cv2.resize(frame, (480, 270)))
    finally:
        sim.close()
    rows = [np.hstack(tiles[i:i+2]) for i in range(0, len(tiles), 2)]
    return np.vstack(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--samples', type=int, default=2000)
    parser.add_argument('--frames', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--config', help='environment config (default: configs/rl_env.json)')
    args = parser.parse_args()
    global OUT
    if args.config:
        OUT = ROOT/f'results/obstacles_{Path(args.config).stem}'
    cfg = load_config(Path(args.config or CONFIG))['obstacles']
    tracks = {d: Track(d) for d in DIRECTIONS}
    inner = {d: Track(d, 'inner') for d in DIRECTIONS}
    course = ObstacleCourse(cfg, tracks, inner)
    rng = np.random.default_rng(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    img, rows = placement(course, tracks, rng, args.samples)
    cv2.imwrite(str(OUT/'placement.png'), img)
    summary = stats(rows, course)
    (OUT/'stats.json').write_text(json.dumps(summary, indent=2)+'\n')
    cv2.imwrite(str(OUT/'frames.png'), frames(course, tracks, rng, args.frames))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
