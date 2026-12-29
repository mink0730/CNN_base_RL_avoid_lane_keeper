"""Lane keeping + obstacle avoidance environment (Gymnasium API).

One environment step = one camera frame (30 FPS), exactly as on the car:

    observation_k  ->  policy  ->  steering a_k in [-1, 1]
    a_k -> integer PWM (ActionMapping) -> written at the next 50 Hz motor tick (+ latency)
    physics runs to frame k+1 -> camera (wide lens, NoIR color, noise) -> preprocess -> stack

Observation (Dict)
    image  uint8 84x84x9     three latest RGB frames, oldest first (rlenv/observation.py)
    sonar  float32 (9,)      8 ultrasonic values (rlenv/sonar_thread.py) + driving direction
                             (+1 ccw, -1 cw)
Action     float32 (1,)      steering, + = left; the forward speed is fixed

Episode
    Start: random station, lateral offset and heading in either driving direction. Some episodes
    start in the inner lane on a free road (inner starts, and recovery starts with a large heading
    error), so the policy practices going back to the outer lane.
    Obstacles: with episode_probability one is placed ahead (rlenv/obstacle_course.py), always
    where the sonar can see it in time. With hidden_probability it is invisible to the camera
    only, so avoiding it requires the sonar.
    End: collision, chassis center past a white line (the yellow line may be crossed), wrong
    way; truncation at max_frames.

Ground truth (pose, margins, obstacle gaps, ...) is reported in `info` for the reward and the
evaluation and is never part of the observation.

LaneTask holds all logic with plain numpy; RaspbotLaneEnv wraps it as a gymnasium.Env
(registered as 'RaspbotLane-v0').
"""
import json
import math
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rlenv import sonar_rand
from rlenv.action_mapping import ActionMapping
from rlenv.control_timing import ControlTiming, MultiRateDriver
from rlenv.domain_rand import Conditions, DomainApplier, sample, validate_ranges
from rlenv.hsv_segment import segment as hsv_segment
from rlenv.observation import (BLOCK_COLS, BLOCK_ROWS, CROP_BOTTOM, CROP_LEFT, CROP_RIGHT, CROP_TOP,
                               OBSERVATION_SHAPE, FrameStack, preprocess_crop)
from rlenv.obstacle_course import YELLOW_SIDE, ObstacleCourse
from rlenv.realism import Realism
from rlenv.reward import DrivingReward
from rlenv.sonar_thread import SonarThread, sonar_size
from rlenv.track import DIRECTIONS, Track
from simulator.camera_model import NoirColor
from simulator.camera_noise import CameraNoise
from simulator.obstacles import ObstaclePool
from simulator.raspbot_core import SETTLE_S, RaspbotSim
from simulator.ultrasonic import Ultrasonic

CONFIG = Path(__file__).resolve().parents[1]/'configs/avoid.json'
CROP_REGION = (CROP_TOP, CROP_BOTTOM, CROP_LEFT, CROP_RIGHT)
DIRECTION_SIGN = dict(ccw=1., cw=-1.)
LEAN_INFO_KEYS = ('direction', 'cte', 'distance', 'end_reason', 'assist', 'teacher')
MAX_CUE_DRAWS = 200


def merge(base, override):
    out = dict(base)
    for key, value in override.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load_config(config=CONFIG):
    """A config dict, or a JSON file. A file may name another with "extends" (path relative to
    it); its other keys then override that file's, nested dicts merged key by key."""
    if isinstance(config, dict):
        return config
    path = Path(config)
    cfg = json.loads(path.read_text())
    parent = cfg.pop('extends', None)
    return merge(load_config(path.parent/parent), cfg) if parent else cfg


def _probability(section, key):
    value = float(section[key])
    if not 0 <= value <= 1:
        raise ValueError(f'{key} must be in [0, 1]')
    return value


class LaneTask:
    def __init__(self, config=CONFIG, reward_fn=None, sim=None, lean_info=False):
        self.cfg = cfg = load_config(config)
        self.lean_info = lean_info   # training: few info keys (vector envs copy every key per step)
        self._read_episode(cfg['episode'])
        self.tracks = {d: Track(d) for d in DIRECTIONS}
        self.inner_tracks = {d: Track(d, 'inner') for d in DIRECTIONS}
        if self.start_lateral >= min(t.half_width_range[0] for t in self.tracks.values()):
            raise ValueError('start_lateral_m must keep the car inside the lane')
        self.track = None
        self.sim = RaspbotSim() if sim is None else sim
        # control loop
        self.mapping = ActionMapping(**cfg['action'])
        self.timing = ControlTiming(**cfg['timing'])
        self.driver = MultiRateDriver(self.sim, self.timing)
        # camera
        if cfg['camera']['color'] not in ('noir', 'none'):
            raise ValueError("camera.color must be 'noir' or 'none'")
        self.color = NoirColor() if cfg['camera']['color'] == 'noir' else None
        self.noise_strength = float(cfg['camera']['noise_strength'])
        self.noise = CameraNoise(self.noise_strength, None)
        self.use_hsv = bool(cfg['observation']['hsv'])
        self.stack = FrameStack()
        # sonar: its own periodic thread beside the camera/motor loop
        self.sonar = Ultrasonic(self.sim)
        self.sonar_thread = SonarThread.from_config(self.sonar, cfg['sonar'])
        self.driver.tasks.append(self.sonar_thread)
        self.sonar_ranges = dict(cfg['sonar_randomization'])
        sonar_rand.validate_ranges(self.sonar_ranges)
        self.sonar_randomize = bool(self.sonar_ranges['enabled'])
        self.sonar_conditions = sonar_rand.SonarConditions()
        # obstacles: a pool of mocap bodies, placed per episode by the lane-relative course
        self.obstacle_cfg = cfg['obstacles']
        self.obstacle_probability = _probability(self.obstacle_cfg, 'episode_probability')
        self.hidden_probability = _probability(self.obstacle_cfg, 'hidden_probability')
        self.pool = ObstaclePool(self.sim)
        self.course = ObstacleCourse(self.obstacle_cfg, self.tracks, self.inner_tracks)
        self.obstacles, self.hidden = [], False
        self.cue_kw = dict(range_m=self.sonar_thread.range_m, gap=min(.6, self.sonar_thread.range_m-.1))
        # reward and training-time return assist
        self.reward_fn = DrivingReward.from_config(cfg) if reward_fn is None else reward_fn
        self.assist_cfg = cfg['return_assist']
        # domain randomization: one Conditions draw per episode
        self.ranges = dict(cfg['randomization'])
        validate_ranges(self.ranges)
        self.randomize = bool(self.ranges['enabled'])
        self.applier = DomainApplier(self) if self.randomize else None
        self.conditions = Conditions()
        self.realism = Realism(self, cfg['realism']) if cfg['realism']['enabled'] else None
        if self.realism is not None:
            self.sonar_thread.filter = self.realism.sonar
        self.rng = np.random.default_rng()

    def _read_episode(self, episode):
        self.max_frames = int(episode['max_frames'])
        self.directions = tuple(episode['directions'])
        if not self.directions or any(d not in DIRECTIONS for d in self.directions):
            raise ValueError('episode.directions must be a non-empty subset of ccw, cw')
        self.start_lateral = float(episode['start_lateral_m'])
        self.start_heading = float(episode['start_heading_rad'])
        self.exit_margin = float(episode['lane_exit_margin_m'])
        self.max_heading_error = float(episode['max_heading_error_rad'])
        self.inner_start = _probability(episode, 'inner_start_probability')
        self.recovery_start = _probability(episode, 'recovery_start_probability')
        self.recovery_heading = float(episode['recovery_heading_rad'])
        if self.inner_start+self.recovery_start > 1:
            raise ValueError('inner and recovery start probabilities must sum to at most 1')

    # ----- observation -------------------------------------------------------------------
    def camera_frame(self, region=None):
        """960x540 RGB as the car's camera adapter would deliver it, without sensor noise.

        region=CROP_REGION gives only the part the policy sees (identical pixels, faster).
        """
        frame = self.sim.render(region=region)
        return self.color.apply(frame) if self.color is not None else frame

    def policy_frame(self):
        """84x84x3 policy frame of the current state."""
        small = preprocess_crop(self.camera_frame(CROP_REGION))
        if self.realism is not None:
            small = self.realism.frame(small)
        if self.noise_strength > 0:
            small = self.noise.apply_block_average(small, BLOCK_ROWS*BLOCK_COLS)
        return hsv_segment(small) if self.use_hsv else small

    def observation(self):
        sonar = np.append(self.sonar_thread.observation(self.driver.capture), DIRECTION_SIGN[self.track.direction])
        return {'image': self.stack.observation(), 'sonar': sonar.astype(np.float32)}

    # ----- episode -----------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        """New episode. Everything not fixed in `options` is drawn at random:

        direction, station, lateral, heading     start pose
        obstacles                                True: draw some, False: none, or a list of
                                                 obstacle_course.LaneObstacle
        hidden                                   hide the obstacles from the camera
        conditions, sonar_conditions             domain_rand.Conditions, sonar_rand.SonarConditions

        Clears all state; the car then waits SETTLE_S at rest, like the real car before its
        first command.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = dict(options or {})
        self.noise.rng = self._child_rng()
        pose = self._draw_start(options)
        if self.realism is not None:
            self.realism.reset(self._child_rng(), self.randomize)
        self._apply_conditions(options)
        self._place_obstacles(options)
        self.sim.reset(*pose, settle_s=SETTLE_S)
        self.driver.reset()
        self._reset_sonar(options)
        if hasattr(self.reward_fn, 'reset'):
            self.reward_fn.reset()
        self.frame, self.distance = 0, 0.
        self.sonar_saw_obstacle, self.min_clearance = False, math.inf
        self.stack.reset(self.policy_frame())
        self.state = self._state()
        info = self._info(None, 0.)
        return self.observation(), self._report(info)

    def _child_rng(self):
        """Independent stream, so the number of draws in one part never shifts another."""
        return np.random.default_rng(self.rng.integers(2**63))

    def _draw_start(self, options):
        """Start pose (x, y, yaw); inner and recovery starts also switch the obstacles off."""
        direction = options.get('direction', self.directions[self.rng.integers(len(self.directions))])
        self.track = self.tracks[direction]
        station = options.get('station', self.rng.uniform(0, self.track.length))
        lateral = options.get('lateral', self.rng.uniform(-self.start_lateral, self.start_lateral))
        inner = recovery = False
        if 'lateral' not in options:
            inner = self.inner_start > 0 and bool(self.rng.random() < self.inner_start)
            recovery = (not inner and self.recovery_start > 0
                        and bool(self.rng.random() < self.recovery_start/(1-self.inner_start)))
        if inner or recovery:
            lateral -= self.inner_tracks[direction].metrics(*self.track.pose_at(station))['cte']
            options.setdefault('obstacles', False)
        limit = self.recovery_heading if recovery else self.start_heading
        heading = options.get('heading', self.rng.uniform(-limit, limit))
        self.start_station = station
        self.start = dict(direction=direction, station=float(station), lateral=float(lateral),
                          heading=float(heading), inner_start=inner, recovery_start=recovery)
        return self.track.pose_at(station, lateral, heading)

    def _apply_conditions(self, options):
        conditions = options.get('conditions')
        if conditions is None and self.randomize:
            conditions = sample(self._child_rng(), self.ranges)
        if conditions is None and self.conditions != Conditions():
            conditions = Conditions()             # undo a fixed condition of an earlier reset
        if conditions is not None:
            if self.applier is None:
                self.applier = DomainApplier(self)
            self.conditions = self.applier.apply(conditions)
            self.driver.rng = self._child_rng()

    def _reset_sonar(self, options):
        conditions = options.get('sonar_conditions')
        if conditions is None and self.sonar_randomize:
            conditions = sonar_rand.sample(self._child_rng(), self.sonar_ranges)
        if conditions is None and self.sonar_conditions != sonar_rand.SonarConditions():
            conditions = sonar_rand.SonarConditions()
        if conditions is not None:
            self.sonar_conditions = sonar_rand.apply(self.sonar, conditions)
        self.sonar.rng = self._child_rng()
        self.sonar_thread.reset(0, self._child_rng())

    def _has_cue(self, obstacles):
        """Every obstacle is visible to the sonar early enough to swerve."""
        return all(ObstacleCourse.sonar_cue(self.track, o, **self.cue_kw) for o in obstacles)

    def _place_obstacles(self, options):
        rng = self._child_rng()
        want = options.get('obstacles')
        if want is None:
            want = bool(rng.random() < self.obstacle_probability)
        hidden = bool(options.get('hidden', rng.random() < self.hidden_probability))
        if want is True:
            for _ in range(MAX_CUE_DRAWS):
                want = self.course.sample(rng, self.track, self.start_station)
                if self._has_cue(want):
                    break
            else:
                want = []       # no suitable layout from this start: an obstacle-free episode
        self.obstacles = list(want or [])
        self.sonar_cue = self._has_cue(self.obstacles)
        # an obstacle the sonar cannot see in time stays visible unless `hidden` was requested
        self.hidden = hidden and bool(self.obstacles) and (self.sonar_cue or 'hidden' in options)
        clutter = self.realism.clutter if self.realism is not None else []
        self.pool.place([replace(o.world, camera_visible=not self.hidden) for o in self.obstacles]+clutter)

    def step(self, action):
        if self.track is None:
            raise RuntimeError('call reset() first')
        a = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
        if not math.isfinite(a):
            raise ValueError('action must be finite')
        pwm = self.mapping.to_pwm(self.realism.steer(a) if self.realism is not None else a)
        self.driver.act(pwm[0]/255, pwm[1]/255)
        self.frame += 1
        previous_station = self.state['station']
        self.state = self._state()
        progress = self.track.station_delta(previous_station, self.state['station'])
        self.distance += progress
        self.stack.push(self.policy_frame())
        reason = self._failure()
        terminated = reason is not None
        truncated = not terminated and self.frame >= self.max_frames
        info = self._info(pwm, progress, 'time_limit' if truncated else reason)
        info['action'] = min(1., max(-1., a))
        reward = float(self.reward_fn(info))
        info['reward_terms'] = dict(getattr(self.reward_fn, 'terms', {}))
        return self.observation(), reward, terminated, truncated, self._report(info)

    # ----- ground truth ------------------------------------------------------------------
    def _state(self):
        """Pose, outer-lane metrics and two-lane road state. yellow_offset: chassis center past
        the yellow line (m, + = in the inner lane); road_margin: distance to the nearer white line."""
        x, y, yaw = self.sim.pose()
        forward, lateral, yaw_rate = self.sim.velocity()
        state = self.track.metrics(x, y, yaw)
        state.update(x=x, y=y, yaw=yaw, speed=forward, lateral_speed=lateral, yaw_rate=yaw_rate)
        inner = self.inner_tracks[self.track.direction].metrics(x, y, yaw)
        yellow_side, white_side = (('left_margin', 'right_margin') if YELLOW_SIDE[self.track.direction] > 0
                                   else ('right_margin', 'left_margin'))
        yellow, outer_white, inner_white = state[yellow_side], state[white_side], inner[yellow_side]
        clearance = self.pool.clearance() if self.obstacles else math.inf
        self.min_clearance = min(self.min_clearance, clearance)
        obstacles = ObstacleCourse.metrics(self.track, state['station'], self.obstacles)
        state.update(lane='inner' if yellow < 0 else 'outer', yellow_offset=-yellow,
                     outer_white_margin=outer_white, inner_white_margin=inner_white,
                     road_margin=min(outer_white, inner_white),
                     collision=bool(self.obstacles and self.pool.collisions()), clearance=clearance,
                     gap_ahead=min((o['gap_ahead'] for o in obstacles if not o['passed']), default=math.inf),
                     passed=sum(o['passed'] for o in obstacles), obstacles=obstacles)
        return state

    def _failure(self):
        s = self.state
        if s['collision']:
            return 'collision'
        if s['road_margin'] < self.exit_margin:
            return 'off_road'
        if abs(s['heading_error']) > self.max_heading_error:
            return 'wrong_way'
        return None

    def assist(self):
        """Return assist (training only): `assist` = 1 while it is time to go back (inner lane,
        every obstacle passed by behind_m or farther than gap_m), `teacher` = ground-truth
        steering back to the outer lane. The reward charges inner_penalty there and SymmetricPPO
        imitates the teacher there."""
        c, s = self.assist_cfg, self.state
        clear = all(o['behind'] > c['behind_m'] if o['passed'] else o['gap_ahead'] > c['gap_m'] for o in s['obstacles'])
        cte = max(-c['cte_cap_m'], min(c['cte_cap_m'], s['cte']))
        teacher = max(-1., min(1., -c['kp']*cte-c['kh']*s['heading_error']))
        return dict(assist=float(s['lane'] == 'inner' and clear), teacher=float(teacher))

    def _info(self, pwm, progress, end=None):
        latest = self.sonar_thread.latest()
        distance_cm = None if latest is None or latest.distance_cm is None else float(latest.distance_cm)
        if distance_cm is not None:
            obstacle_geoms = {self.sim.model.geom(g).name for _, g in self.pool.active}
            self.sonar_saw_obstacle |= latest.geom in obstacle_geoms
        info = {k: v if isinstance(v, (str, bool, int, list)) else float(v) for k, v in self.state.items()}
        info.update(direction=self.track.direction, frame=self.frame, time=self.sim.time, pwm=pwm,
                    applied=self.driver.applied, progress=float(progress), distance=float(self.distance),
                    end_reason=end, sonar_cm=distance_cm, sonar_saw_obstacle=bool(self.sonar_saw_obstacle),
                    obstacle_count=len(self.obstacles), hidden=self.hidden, sonar_cue=self.sonar_cue,
                    min_clearance=float(self.min_clearance), **self.assist())
        return info

    def _report(self, info):
        return {k: info[k] for k in LEAN_INFO_KEYS} if self.lean_info else info

    def close(self):
        self.sim.close()


class RaspbotLaneEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 30}

    def __init__(self, config=CONFIG, reward_fn=None, render_mode=None, lean_info=False):
        super().__init__()
        self.task = LaneTask(config, reward_fn, lean_info=lean_info)
        self.render_mode = render_mode
        n = sonar_size(self.task.sonar_thread.history_size)
        self.observation_space = spaces.Dict(
            image=spaces.Box(0, 255, OBSERVATION_SHAPE, np.uint8),
            sonar=spaces.Box(np.array([0.]*n+[-1.], np.float32), np.ones(n+1, np.float32), dtype=np.float32))
        self.action_space = spaces.Box(-1., 1., (1,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.task.reset(seed=int(self.np_random.integers(2**63)), options=options)

    def step(self, action):
        return self.task.step(action)

    def set_smooth_weight(self, weight):
        """Change the reward's steering-smoothness weight during training (train.py --smooth-ramp)."""
        self.task.reward_fn.smooth_weight = float(weight)
        return self.task.reward_fn.smooth_weight

    def render(self):
        return self.task.camera_frame()        # full 960x540 frame

    def close(self):
        self.task.close()


# Truncation (episode.max_frames) is handled inside LaneTask, so no TimeLimit wrapper.
if 'RaspbotLane-v0' not in gym.registry:
    gym.register(id='RaspbotLane-v0', entry_point='rlenv.lane_env:RaspbotLaneEnv')
