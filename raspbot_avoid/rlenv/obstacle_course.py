"""Obstacles placed relative to the driving lane, and their ground-truth lane metrics.

Placement (config 'obstacles' in configs/rl_env.json), per obstacle:
- station: ahead_m ahead of the car's start along the lane being driven (curves included).
- lateral: obstacle center offset from the lane center, lateral_offset_m, positive toward
  the yellow line (the side of the inner lane the car swerves into), any direction.
- size: width across the lane width_m (up to about a lane width), depth along it depth_m,
  height height_m; a cylinder (probability cylinder_probability) has diameter = width.
- yaw: lane tangent + uniform jitter of +-yaw_jitter_deg.
- model car (O-6, probability car_probability): a stopped Raspbot-like car, car_scale x our
  car (wheels, wheelbase, track, chassis, deck, board, camera mast, front sonar board; each
  piece size +-car_part_jitter), facing along the lane or backwards (car_reverse_probability).
  Its footprint is the bounding box of the pieces; its sizes ignore width_m/depth_m/height_m.
- appearance (O-6, optional 'appearance' block): with like_color_probability a color close to
  the road (dark floor art, white line, yellow line), else uniform rgb; with
  texture_probability a textured look (simulator.obstacles.LOOKS); random specular/shininess.
So obstacles may stick out over the yellow line or the outer white line. The only rule:
the free gap between the obstacle's yellow-side edge and the inner white line (the inside
edge of the road) is at least min_pass_gap_m, so passing through the inner lane stays
possible. Draws that break it are redrawn (counted in `rejected`).

Ground truth (never given to the policy): per obstacle the lane-frame extent, the distance
from the car's front to the obstacle's near face along the lane, whether the car's rear has
passed its far face, plus clearance/collisions from the simulator pool.
"""
import math
from dataclasses import dataclass

import numpy as np

from simulator.obstacles import LOOKS, Look, Obstacle, Part
from simulator.vehicle_parameters import CAMERA, ULTRASONIC, VEHICLE
from rlenv.track import wrap

YELLOW_SIDE = {'ccw': 1., 'cw': -1.}   # cte sign of the yellow line (cte + = left)
MAX_DRAWS = 100
# Car extent along its heading from the chassis origin (colliding geoms: chassis box, camera
# proxy box, wheels).
CAR_FRONT_M = max(VEHICLE['chassis_half_size_m_assumed'][0], CAMERA['position_body_m'][0]-.015+.012,
                  VEHICLE['wheelbase_m']/2+VEHICLE['wheel_radius_m'])
CAR_REAR_M = max(VEHICLE['chassis_half_size_m_assumed'][0], VEHICLE['wheelbase_m']/2+VEHICLE['wheel_radius_m'])
CAR_WIDTH_M = VEHICLE['track_width_m']+VEHICLE['wheel_width_m']

DEFAULTS = dict(count=1, ahead_m=[1.0, 2.5], lateral_offset_m=[-.08, .08], width_m=[.06, .30],
                depth_m=[.05, .245], height_m=[.08, .25], cylinder_probability=.3, yaw_jitter_deg=15.,
                min_pass_gap_m=.22, min_spacing_m=1.2, rgb=[.08, .92],
                car_probability=0., car_scale=[1., 1.2], car_part_jitter=.05, car_reverse_probability=.5,
                appearance=None)
APPEARANCE_DEFAULTS = dict(like_color_probability=.2, texture_probability=.5, specular=[0., .8], shininess=[.1, .9])
# Road colors (assets/course.png): floor art, white line, yellow line.
ROAD_COLORS = ((.03, .03, .03), (.97, .97, .97), (.97, .91, .03))
LIKE_COLOR_JITTER = .06
WHEEL_RGB = (.06, .16)      # dark rubber


def car_parts(rng, scale, jitter, colors):
    """Pieces of a Raspbot-like model car (car frame, scaled), from our car's dimensions:
    wheels (radius, width, wheelbase, track from configs/vehicle.json), a chassis box
    (0.18 x 0.105 m, 3.0-6.0 cm above the floor, the height the front sonar reads), the
    electronics board, the upper deck, the camera mast and the front sonar board.
    colors(rng) gives (rgba, Look) per non-wheel piece."""
    j = lambda v: v*scale*rng.uniform(1-jitter, 1+jitter)
    r, w = j(VEHICLE['wheel_radius_m']), j(VEHICLE['wheel_width_m'])
    wb, track = j(VEHICLE['wheelbase_m']), j(VEHICLE['track_width_m'])
    parts = []
    tire = rng.uniform(*WHEEL_RGB)
    for sx in (1, -1):
        for sy in (1, -1):
            parts.append(Part('wheel', (sx*wb/2, sy*track/2, r), (2*r, 2*r, w), (tire, tire, tire, 1.),
                              Look(specular=.1, shininess=.2)))
    bottom, top = j(.030), j(.060)
    length, width = j(.18), min(j(.105), track-w)
    parts.append(Part('box', (0., 0., (bottom+top)/2), (length, width, top-bottom), *colors(rng)))
    board_h = j(.025)
    parts.append(Part('box', (-j(.01), 0., top+board_h/2), (j(.09), j(.07), board_h), *colors(rng)))
    deck_z = top+board_h+j(.004)/2
    deck = (j(.15), j(.12), j(.004))
    parts.append(Part('box', (0., 0., deck_z), deck, *colors(rng)))
    mast = (j(.02), j(.035), j(.045))
    parts.append(Part('box', (deck[0]/2-mast[0]/2, 0., deck_z+deck[2]/2+mast[2]/2), mast, *colors(rng)))
    sonar = (j(.012), j(.045), j(.02))
    parts.append(Part('box', (length/2+sonar[0]/2, 0., bottom+sonar[2]/2), sonar, *colors(rng)))
    return tuple(parts)


def car_extent(parts):
    """Symmetric bounding box (length, width, height) of the pieces around the car origin."""
    half_x = max(abs(p.pos[0])+p.size[0]/2 for p in parts)
    half_y = max(abs(p.pos[1])+(p.size[2] if p.shape == 'wheel' else p.size[1])/2 for p in parts)
    top = max(p.pos[2]+p.size[2]/2 if p.shape == 'box' else p.pos[2]+p.size[0]/2 for p in parts)
    return (2*half_x, 2*half_y, top)


@dataclass(frozen=True)
class LaneObstacle:
    world: Obstacle
    station: float          # lane station of the obstacle center
    offset: float           # center offset from lane center, + toward yellow
    half_along: float       # half extent along the lane
    half_across: float      # half extent across the lane
    pass_gap: float         # free width between its yellow-side edge and the inner white line


def _range(cfg, key):
    low, high = (float(v) for v in cfg[key])
    if not (math.isfinite(low) and math.isfinite(high) and low <= high):
        raise ValueError(f'obstacles.{key} must be [low, high] with low <= high')
    return low, high


class ObstacleCourse:
    def __init__(self, config, tracks, inner_tracks):
        self.cfg = dict(DEFAULTS, **(config or {}))
        for key in ('ahead_m', 'lateral_offset_m', 'width_m', 'depth_m', 'height_m', 'rgb', 'car_scale'):
            _range(self.cfg, key)
        for key in ('car_probability', 'car_reverse_probability'):
            if not 0 <= float(self.cfg[key]) <= 1:
                raise ValueError(f'obstacles.{key} must be in [0, 1]')
        if not (0 < self.cfg['car_scale'][0] and 0 <= self.cfg['car_part_jitter'] < .5):
            raise ValueError('obstacles.car_scale must be positive, car_part_jitter in [0, 0.5)')
        self.look = None
        if self.cfg['appearance'] is not None:
            self.look = dict(APPEARANCE_DEFAULTS, **self.cfg['appearance'])
            for key in ('specular', 'shininess'):
                _range(self.look, key)
            for key in ('like_color_probability', 'texture_probability'):
                if not 0 <= float(self.look[key]) <= 1:
                    raise ValueError(f'obstacles.appearance.{key} must be in [0, 1]')
        if min(self.cfg['width_m'][0], self.cfg['depth_m'][0], self.cfg['height_m'][0]) <= 0:
            raise ValueError('obstacle sizes must be positive')
        if self.cfg['min_pass_gap_m'] < CAR_WIDTH_M:
            raise ValueError('min_pass_gap_m must be at least the car width')
        if not 0 <= int(self.cfg['count']) <= 3:
            raise ValueError('obstacles.count must be 0..3')
        self.tracks, self.inner_tracks = tracks, inner_tracks
        self.rejected = 0

    def describe(self, track, world):
        """Lane-frame extent of a world obstacle on `track`."""
        m = track.metrics(world.x, world.y, world.yaw)
        side = YELLOW_SIDE[track.direction]
        psi = m['heading_error']
        depth, width = world.size[0], world.size[1]
        if world.shape == 'cylinder':
            half_along = half_across = width/2
        else:
            half_along = abs(depth/2*math.cos(psi))+abs(width/2*math.sin(psi))
            half_across = abs(width/2*math.cos(psi))+abs(depth/2*math.sin(psi))
        offset = side*m['cte']
        inner = self.inner_tracks[track.direction].metrics(world.x, world.y)
        gap = (m['half_width']-(offset+half_across))+2*inner['half_width']
        return LaneObstacle(world, float(m['station']), float(offset), float(half_along),
                            float(half_across), float(gap))

    def colors(self, rng):
        """(rgba, Look) of one obstacle (piece): the config rgb range without 'appearance'."""
        c, a = self.cfg, self.look
        if a is None:
            return tuple(rng.uniform(*c['rgb'], 3))+(1.,), Look()
        if rng.random() < a['like_color_probability']:
            base = np.array(ROAD_COLORS[rng.integers(len(ROAD_COLORS))])
            rgb = np.clip(base+rng.uniform(-LIKE_COLOR_JITTER, LIKE_COLOR_JITTER, 3), 0., 1.)
        else:
            rgb = rng.uniform(*c['rgb'], 3)
        texture = 'plain'
        if rng.random() < a['texture_probability']:
            texture = LOOKS[1+rng.integers(len(LOOKS)-1)]
        look = Look(texture, float(rng.uniform(*a['specular'])), float(rng.uniform(*a['shininess'])))
        return tuple(float(v) for v in rgb)+(1.,), look

    def sample(self, rng, track, start_station):
        """Obstacles for one episode on `track`, the first ahead_m ahead of start_station."""
        c = self.cfg
        side = YELLOW_SIDE[track.direction]
        placed = []
        ahead = rng.uniform(*c['ahead_m'])
        for _ in range(int(c['count'])):
            for _ in range(MAX_DRAWS):
                station = (start_station+ahead) % track.length
                offset = rng.uniform(*c['lateral_offset_m'])
                if c['car_probability'] > 0 and rng.random() < c['car_probability']:
                    parts = car_parts(rng, rng.uniform(*c['car_scale']), c['car_part_jitter'], self.colors)
                    jitter = math.radians(rng.uniform(-c['yaw_jitter_deg'], c['yaw_jitter_deg']))
                    if rng.random() < c['car_reverse_probability']:
                        jitter += math.pi
                    x, y, yaw = track.pose_at(station, side*offset, jitter)
                    world = Obstacle('car', float(x), float(y), float(wrap(yaw)), car_extent(parts),
                                     parts[4].rgba, parts=parts)
                    lane = self.describe(track, world)
                    if lane.pass_gap >= c['min_pass_gap_m']:
                        placed.append(lane)
                        break
                    self.rejected += 1
                    continue
                cylinder = rng.random() < c['cylinder_probability']
                width = rng.uniform(*c['width_m'])
                depth = width if cylinder else rng.uniform(*c['depth_m'])
                height = rng.uniform(*c['height_m'])
                jitter = 0. if cylinder else math.radians(rng.uniform(-c['yaw_jitter_deg'], c['yaw_jitter_deg']))
                rgba, look = self.colors(rng)
                x, y, yaw = track.pose_at(station, side*offset, jitter)
                world = Obstacle('cylinder' if cylinder else 'box', float(x), float(y), float(yaw),
                                 (depth, width, height), rgba, look=look)
                lane = self.describe(track, world)
                if lane.pass_gap >= c['min_pass_gap_m']:
                    placed.append(lane)
                    break
                self.rejected += 1
            else:
                raise RuntimeError('could not place an obstacle with the required pass gap')
            ahead += rng.uniform(c['min_spacing_m'], c['min_spacing_m']+1.)
        return placed

    @staticmethod
    def sonar_cue(track, o, gap=.6, half_angle_deg=10., range_m=1.):
        """Can the sonar see obstacle o in time? With the car on the lane center `gap` m before
        its near face, some of its width must lie inside a cone of half_angle_deg around the
        sensor axis, within range_m. False typically when the obstacle sits just past a curve
        the car has not entered yet: the beam points off the road, the first echo comes at
        ~0.25-0.35 m, too late to swerve. 10 deg = the low end of the beam randomization (O-6).
        Only these obstacles are hidden from the camera (lane_env), so no episode is left
        without any cue."""
        x, y, yaw = track.pose_at(o.station-o.half_along-CAR_FRONT_M-gap)
        mount = ULTRASONIC['position_body_m_assumed'][0]
        sx, sy = x+mount*math.cos(yaw), y+mount*math.sin(yaw)
        dx, dy = o.world.x-sx, o.world.y-sy
        distance = math.hypot(dx, dy)
        angle = abs(wrap(math.atan2(dy, dx)-yaw))
        return bool(distance-o.half_along <= range_m and
                    angle-math.atan2(o.half_across, distance) <= math.radians(half_angle_deg))

    @staticmethod
    def metrics(track, car_station, lane_obstacles):
        """Per obstacle: gap from the car front to the near face along the lane (negative once
        the front reaches it), how far the car's rear is past the far face (behind, negative
        before), and whether it is past (passed)."""
        out = []
        for o in lane_obstacles:
            ahead = track.station_delta(car_station, o.station)   # center ahead of car origin
            behind = -(ahead+o.half_along+CAR_REAR_M)              # rear past the far face
            out.append(dict(gap_ahead=float(ahead-o.half_along-CAR_FRONT_M), behind=float(behind),
                            passed=bool(behind > 0),
                            offset=o.offset, half_across=o.half_across))
        return out
