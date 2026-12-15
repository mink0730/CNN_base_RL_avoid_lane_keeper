"""Step 5: the lane-following RL environment (Gymnasium API).

One environment step = one camera frame (30 FPS), exactly as on the car:

    observation_k (stack of frames k-2..k)  ->  policy  ->  steering a_k in [-1, 1]
    a_k -> integer PWM (ActionMapping) -> written at the next 50 Hz motor tick (+ latency)
    physics runs to frame k+1 -> camera (wide lens, NoIR color, noise) -> preprocess -> stack

Modelled on Kalapos et al. 2020 (arXiv:2012.07461) and its code (kaland313/Duckietown-RL):
84x84 RGB, 3-frame stack on the channel axis, 1-D steering biased to full forward speed,
episode ends when the robot leaves its lane. Differences (each justified in
docs/RL_ENVIRONMENT.md): fixed speed PWM 70 instead of full speed, multi-rate timing of the
real car, both driving directions and uniformly random start points, a modelled wide lens.

LaneTask holds all logic with plain numpy and no Gymnasium dependency (unit-testable, reusable
by the ground-truth baseline). RaspbotLaneEnv wraps it as a gymnasium.Env when Gymnasium is
installed. The reward is reward.LaneReward (Step 7); its per-term breakdown is in info.

O-3 obstacle scenario (config 'obstacles' enabled, see docs/OBSTACLE_AVOIDANCE.md):
- per episode, with probability episode_probability the course places obstacles ahead
  (ObstacleCourse), otherwise none; with probability hidden_probability those obstacles are
  hidden from the camera only (sonar and contacts still see them); with hide_requires_cue
  only if the sonar can see them in time (ObstacleCourse.sonar_cue).
- termination: collision with an obstacle, chassis center past either white line (the road,
  both lanes; the yellow line may be crossed), wrong way, plus the time limit.
- ground truth in info (never in the observation): lane occupied, road margins, per-obstacle
  gap/passed, clearance, whether the sonar ever got an echo from an obstacle.
"""
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from rlenv.action_mapping import ActionMapping
from simulator.camera_model import NoirColor
from simulator.camera_noise import CameraNoise
from rlenv.control_timing import ControlTiming, MultiRateDriver
from rlenv.domain_rand import Conditions, DomainApplier, sample, validate_ranges
from rlenv.observation import (BLOCK_COLS, BLOCK_ROWS, CROP_BOTTOM, CROP_LEFT, CROP_RIGHT, CROP_TOP,
                         OBSERVATION_SHAPE, FrameStack, preprocess_crop)
from simulator.raspbot_core import SETTLE_S, RaspbotSim
from simulator.ultrasonic import Ultrasonic
from rlenv.reward import AvoidReward, LaneReward
from rlenv.sonar_thread import DEFAULTS as SONAR_DEFAULTS, SonarThread, sonar_size
from rlenv import sonar_rand
from rlenv.track import DIRECTIONS, Track
from rlenv.obstacle_course import YELLOW_SIDE, ObstacleCourse
from rlenv.hsv_segment import segment as hsv_segment
from rlenv.realism import Realism
from simulator.obstacles import ObstaclePool

CONFIG = Path(__file__).resolve().parents[1]/'configs/rl_env.json'
CROP_REGION = (CROP_TOP, CROP_BOTTOM, CROP_LEFT, CROP_RIGHT)
DIRECTION_SIGN = dict(ccw=1., cw=-1.)   # observation.direction_input value
LEAN_INFO_KEYS = ('direction', 'cte', 'distance', 'end_reason')
ASSIST_DEFAULTS = dict(enabled=False, gap_m=1.2, behind_m=.05, seen_min=0., kp=10., kh=3., cte_cap_m=.1)
OBSTACLE_DEFAULTS = dict(enabled=False, episode_probability=.7, hidden_probability=.5, hide_requires_cue=False,
                         require_cue=False)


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


class LaneTask:
    def __init__(self, config=CONFIG, reward_fn=None, sim=None, lean_info=False):
        cfg = load_config(config)
        self.cfg = cfg
        episode = cfg['episode']
        self.max_frames = int(episode['max_frames'])
        self.directions = tuple(episode['directions'])
        if not self.directions or any(d not in DIRECTIONS for d in self.directions):
            raise ValueError('episode.directions must be a non-empty subset of ccw, cw')
        self.start_lateral = float(episode['start_lateral_m'])
        self.start_heading = float(episode['start_heading_rad'])
        self.exit_margin = float(episode['lane_exit_margin_m'])
        self.max_heading_error = float(episode['max_heading_error_rad'])
        # O-7 return curriculum: this share of episodes starts in the inner lane on a free road,
        # so the policy gets to practice going back to the outer lane (docs/OBSTACLE_AVOIDANCE.md).
        self.inner_start = float(episode.get('inner_start_probability', 0.))
        if not 0 <= self.inner_start <= 1:
            raise ValueError('episode.inner_start_probability must be in [0, 1]')
        # O-8 recovery starts: like inner starts, but with a large heading error (up to
        # recovery_heading_rad), so the policy practices getting back from bad poses.
        self.recovery_start = float(episode.get('recovery_start_probability', 0.))
        self.recovery_heading = float(episode.get('recovery_heading_rad', .7))
        if not 0 <= self.recovery_start <= 1 or self.inner_start+self.recovery_start > 1:
            raise ValueError('episode.recovery_start_probability must be in [0, 1 - inner_start_probability]')
        self.tracks = {d: Track(d) for d in DIRECTIONS}
        if self.start_lateral >= min(t.half_width_range[0] for t in self.tracks.values()):
            raise ValueError('start_lateral_m must keep the car inside the lane')
        self.mapping = ActionMapping(**cfg['action'])
        self.timing = ControlTiming(**cfg['timing'])
        camera = cfg['camera']
        if camera['color'] not in ('noir', 'none'):
            raise ValueError("camera.color must be 'noir' or 'none'")
        self.color = NoirColor() if camera['color'] == 'noir' else None
        self.noise_strength = float(camera['noise_strength'])
        # Step 7 reward by default; any callable reward_fn(info) (optional reset()) may replace it.
        self.lean_info = lean_info   # training: few info keys (vector envs aggregate every key per step)
        if reward_fn is None:   # O-4 avoid reward when the config has an avoid_reward section
            reward_fn = AvoidReward.from_config(cfg) if 'avoid_reward' in cfg else LaneReward.from_config(cfg)
        self.reward_fn = reward_fn
        self.sim = RaspbotSim() if sim is None else sim
        self.driver = MultiRateDriver(self.sim, self.timing)
        # O-2 ultrasonic: its own periodic thread beside the camera/motor loop (sonar_thread.py).
        sonar = dict(SONAR_DEFAULTS, **cfg.get('sonar', {}))
        self.use_sonar = bool(sonar['enabled'])
        if self.use_sonar:
            self.sonar = Ultrasonic(self.sim)
            self.sonar_thread = SonarThread.from_config(self.sonar, sonar)
            self.driver.tasks.append(self.sonar_thread)
        # O-6 sonar randomization: a SonarConditions draw per episode when enabled.
        self.sonar_ranges = dict(cfg.get('sonar_randomization', {}))
        sonar_rand.validate_ranges(self.sonar_ranges)
        self.sonar_randomize = self.use_sonar and bool(self.sonar_ranges.get('enabled', False))
        self.sonar_conditions = sonar_rand.SonarConditions()
        # O-7 direction input: append the driving direction (+1 ccw, -1 cw) to the sonar vector.
        # On a straight the ccw outer lane and the cw inner lane look the same (yellow left, white
        # right), so without it the policy cannot tell which lane is the outer one there
        # (docs/OBSTACLE_AVOIDANCE.md). The real car knows which way it is driving.
        self.direction_input = bool(cfg.get('observation', {}).get('direction_input', False))
        if self.direction_input and not self.use_sonar:
            raise ValueError('observation.direction_input needs the sonar enabled')
        # O-3 obstacles: a pool of mocap bodies, placed per episode by the lane-relative course.
        self.obstacle_cfg = dict(OBSTACLE_DEFAULTS, **cfg.get('obstacles', {}))
        self.use_obstacles = bool(self.obstacle_cfg['enabled'])
        for key in ('episode_probability', 'hidden_probability'):
            if not 0 <= float(self.obstacle_cfg[key]) <= 1:
                raise ValueError(f'obstacles.{key} must be in [0, 1]')
        self.inner_tracks = {d: Track(d, 'inner') for d in DIRECTIONS}
        self.obstacles, self.hidden = [], False
        if self.use_obstacles:
            self.pool = ObstaclePool(self.sim)
            self.course = ObstacleCourse(self.obstacle_cfg, self.tracks, self.inner_tracks)
        # O-7 return assist (docs/OBSTACLE_AVOIDANCE.md): in the "go back" state (inner lane, every
        # obstacle passed by behind_m or farther than gap_m; optional sonar 'seen' >= seen_min, off by
        # default: the sonar reads a ~50 cm echo right after every start, so seen < 1 for 3 s)
        # info['assist'] = 1 and info['teacher'] = a ground-truth steering back to the outer lane.
        # The split reward subtracts its inner_penalty there; SymmetricPPO --assist-coef imitates
        # the teacher there. Training-time only: the policy's inputs do not change.
        self.assist_cfg = dict(ASSIST_DEFAULTS, **cfg.get('return_assist', {}))
        self.use_assist = bool(self.assist_cfg['enabled'])
        if self.use_assist and not (self.use_sonar and self.use_obstacles):
            raise ValueError('return_assist needs the sonar and obstacles enabled')
        self.stack = FrameStack()
        self.rng = np.random.default_rng()
        self.noise = CameraNoise(self.noise_strength, None)
        # Step 9 domain randomization: a Conditions draw per episode when enabled.
        self.ranges = dict(cfg.get('randomization', {}))
        validate_ranges(self.ranges)
        self.randomize = bool(self.ranges.get('enabled', False))
        self.applier = DomainApplier(self) if self.randomize else None
        self.conditions = Conditions()
        self.track = None
        # O-8: HSV label image as the policy frame (rlenv/hsv_segment.py), and the real-car
        # additions of rlenv/realism.py (only together with domain randomization).
        self.use_hsv = bool(cfg.get('observation', {}).get('hsv', False))
        realism = cfg.get('realism', {})
        self.realism = Realism(self, realism) if realism.get('enabled', False) else None
        if self.realism is not None and self.use_sonar:
            self.sonar_thread.filter = self.realism.sonar
        self.cue_kw = dict(range_m=self.sonar_thread.range_m, gap=min(.6, self.sonar_thread.range_m-.1)) \
            if self.use_sonar else {}

    # ----- camera ------------------------------------------------------------------------
    def camera_frame(self, region=None):
        """960x540 RGB as the car's camera adapter would deliver it, without sensor noise.

        region=CROP_REGION gives only the part the policy sees (identical pixels, faster).
        """
        frame = self.sim.render(region=region)
        return self.color.apply(frame) if self.color is not None else frame

    def policy_frame(self):
        """84x84x3 policy frame of the current state; sensor noise is added at block-average
        level (see CameraNoise). Only the crop region is rendered."""
        small = preprocess_crop(self.camera_frame(CROP_REGION))
        if self.realism is not None:
            small = self.realism.frame(small)
        if self.noise_strength > 0:
            small = self.noise.apply_block_average(small, BLOCK_ROWS*BLOCK_COLS)
        if self.use_hsv:
            small = hsv_segment(small)
        return small

    # ----- episode -----------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        """New episode. options may fix 'direction', 'station', 'lateral', 'heading',
        'conditions' (domain_rand.Conditions; otherwise drawn when randomization is enabled),
        with the sonar 'sonar_conditions' (sonar_rand.SonarConditions; otherwise drawn when
        sonar_randomization is enabled),
        and with obstacles enabled 'obstacles' (True: draw some, False: none, or a list of
        obstacle_course.LaneObstacle) and 'hidden' (bool).

        Clears every piece of internal state: vehicle pose and velocity, motor activation,
        held command, pending (not yet written) actions, frame stack, counters. The car
        then waits SETTLE_S at rest like the real car's 1 s stop before the first command.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.noise.rng = np.random.default_rng(self.rng.integers(2**63))
        options = options or {}
        direction = options.get('direction', self.directions[self.rng.integers(len(self.directions))])
        self.track = self.tracks[direction]
        station = options.get('station', self.rng.uniform(0, self.track.length))
        lateral = options.get('lateral', self.rng.uniform(-self.start_lateral, self.start_lateral))
        # drawn only when enabled, so the random streams of other configs are unchanged
        inner_start = 'lateral' not in options and self.inner_start > 0 and bool(self.rng.random() < self.inner_start)
        recovery = (not inner_start and 'lateral' not in options and self.recovery_start > 0
                    and bool(self.rng.random() < self.recovery_start/(1-self.inner_start)))
        if inner_start or recovery:     # inner lane center at this station (+ the usual start offset), no obstacles
            x, y, yaw = self.track.pose_at(station)
            lateral -= self.inner_tracks[direction].metrics(x, y, yaw)['cte']
            options = dict(options, obstacles=options.get('obstacles', False))
        limit = self.recovery_heading if recovery else self.start_heading
        heading = options.get('heading', self.rng.uniform(-limit, limit))
        self.start_station = station
        if self.realism is not None:
            self.realism.reset(np.random.default_rng(self.rng.integers(2**63)), self.randomize)
        conditions = options.get('conditions')
        if conditions is None and self.randomize:
            conditions = sample(np.random.default_rng(self.rng.integers(2**63)), self.ranges)
        if conditions is None and self.conditions != Conditions():
            conditions = Conditions()             # a fixed condition from an earlier reset
        if conditions is not None:
            if self.applier is None:
                self.applier = DomainApplier(self)
            self.conditions = self.applier.apply(conditions)
            self.driver.rng = np.random.default_rng(self.rng.integers(2**63))
        if self.use_obstacles:
            self._place_obstacles(options, station)
        self.sim.reset(*self.track.pose_at(station, lateral, heading), settle_s=SETTLE_S)
        self.driver.reset()
        if self.use_sonar:
            sonar_conditions = options.get('sonar_conditions')
            if sonar_conditions is None and self.sonar_randomize:
                sonar_conditions = sonar_rand.sample(np.random.default_rng(self.rng.integers(2**63)), self.sonar_ranges)
            if sonar_conditions is None and self.sonar_conditions != sonar_rand.SonarConditions():
                sonar_conditions = sonar_rand.SonarConditions()    # a fixed condition from an earlier reset
            if sonar_conditions is not None:
                self.sonar_conditions = sonar_rand.apply(self.sonar, sonar_conditions)
            self.sonar.rng = np.random.default_rng(self.rng.integers(2**63))
            self.sonar_thread.reset(0, np.random.default_rng(self.rng.integers(2**63)))
        if hasattr(self.reward_fn, 'reset'):
            self.reward_fn.reset()
        self.frame = 0
        self.distance = 0.
        self.sonar_saw_obstacle = False
        self.min_clearance = math.inf
        self.stack.reset(self.policy_frame())
        self.state = self._state()
        self.start = dict(direction=direction, station=float(station), lateral=float(lateral),
                          heading=float(heading), inner_start=inner_start, recovery_start=recovery)
        info = self._info(None, 0.)
        obs = self.observation()
        if self.use_assist:
            info.update(self.assist(obs))
        if self.lean_info:
            info = {k: info[k] for k in self.lean_keys()}
        return obs, info

    def lean_keys(self):
        return LEAN_INFO_KEYS+(('assist', 'teacher') if self.use_assist else ())

    def assist(self, obs):
        """Return-assist gate and teacher action for the current state (see __init__)."""
        c, s = self.assist_cfg, self.state
        seen = float(obs['sonar'][2*self.sonar_thread.history_size+1])   # d.., v.., age, seen[, direction]
        # each obstacle: passed by more than behind_m, or not yet near (gap > gap_m)
        clear = all(o['behind'] > c['behind_m'] if o['passed'] else o['gap_ahead'] > c['gap_m']
                    for o in s['obstacles'])
        gate = s['lane'] == 'inner' and clear and seen >= c['seen_min']
        cte = max(-c['cte_cap_m'], min(c['cte_cap_m'], s['cte']))
        teacher = max(-1., min(1., -c['kp']*cte-c['kh']*s['heading_error']))
        return dict(assist=float(gate), teacher=float(teacher))

    def _place_obstacles(self, options, station):
        """Episode draw (own child rng, so obstacle draws never shift the other draws)."""
        rng = np.random.default_rng(self.rng.integers(2**63))
        want = options.get('obstacles')
        if want is None:
            want = bool(rng.random() < self.obstacle_cfg['episode_probability'])
        hidden = bool(options.get('hidden', rng.random() < self.obstacle_cfg['hidden_probability']))
        if want is True:
            want = self.course.sample(rng, self.track, station)
            # require_cue (O-7 curriculum): redraw until every obstacle has the sonar cue, so
            # each obstacle episode is avoidable from the sonar alone (~45 % of draws have it).
            if self.obstacle_cfg['require_cue']:
                for _ in range(200):
                    if all(ObstacleCourse.sonar_cue(self.track, o, **self.cue_kw) for o in want):
                        break
                    want = self.course.sample(rng, self.track, station)
                else:
                    want = []   # no cue layout from this start: an obstacle-free episode
        self.obstacles = list(want or [])
        # hide_requires_cue: hide only obstacles the sonar can see in time (ObstacleCourse.
        # sonar_cue); hidden ones without the cue leave the policy no cue until ~0.3 m, a
        # situation that does not exist on the car (the camera does see them). On in
        # configs/avoid_env.json (decision 2026-12-12).
        self.sonar_cue = all(ObstacleCourse.sonar_cue(self.track, o, **self.cue_kw) for o in self.obstacles)
        restrict = bool(self.obstacle_cfg['hide_requires_cue']) and 'hidden' not in options
        self.hidden = hidden and bool(self.obstacles) and (self.sonar_cue or not restrict)
        clutter = self.realism.clutter if self.realism is not None else []
        self.pool.place([replace(o.world, camera_visible=not self.hidden) for o in self.obstacles]+clutter)

    def observation(self):
        """Frame stack, or {'image': stack, 'sonar': vector} with the sonar enabled."""
        image = self.stack.observation()
        if not self.use_sonar:
            return image
        sonar = self.sonar_thread.observation(self.driver.capture)
        if self.direction_input:
            sonar = np.append(sonar, np.float32(DIRECTION_SIGN[self.track.direction])).astype(np.float32)
        return {'image': image, 'sonar': sonar}

    def step(self, action):
        if self.track is None:
            raise RuntimeError('call reset() first')
        a = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
        if not math.isfinite(a):
            raise ValueError('action must be finite')
        wheel = self.realism.steer(a) if self.realism is not None else a
        pwm = self.mapping.to_pwm(wheel)
        self.driver.act(pwm[0]/255, pwm[1]/255)
        self.frame += 1
        previous_station = self.state['station']
        self.state = self._state()
        progress = self.track.station_delta(previous_station, self.state['station'])
        self.distance += progress
        self.stack.push(self.policy_frame())
        terminated, reason = self._termination()
        truncated = not terminated and self.frame >= self.max_frames
        info = self._info(pwm, progress, reason if terminated else ('time_limit' if truncated else None))
        info['action'] = min(1., max(-1., a))
        obs = self.observation()
        if self.use_assist:
            info.update(self.assist(obs))
        reward = float(self.reward_fn(info))
        if self.lean_info:
            info = {k: info[k] for k in self.lean_keys()}
        else:
            info['reward_terms'] = dict(getattr(self.reward_fn, 'terms', {}))
        return obs, reward, terminated, truncated, info

    def _state(self):
        x, y, yaw = self.sim.pose()
        state = self.track.metrics(x, y, yaw)
        forward, lateral, yaw_rate = self.sim.velocity()
        state.update(x=x, y=y, yaw=yaw, speed=forward, lateral_speed=lateral, yaw_rate=yaw_rate)
        if self.use_obstacles:
            state.update(self._road_state(x, y, yaw, state))
        return state

    def _road_state(self, x, y, yaw, outer):
        """Two-lane road state. yellow_offset: chassis center past the yellow line toward the
        inner lane (m, + = in the inner lane). road_margin: distance to the nearer white line."""
        d = self.track.direction
        side = YELLOW_SIDE[d]
        inner = self.inner_tracks[d].metrics(x, y, yaw)
        outer_white = outer['right_margin'] if side > 0 else outer['left_margin']
        yellow = outer['left_margin'] if side > 0 else outer['right_margin']
        inner_white = inner['left_margin'] if side > 0 else inner['right_margin']
        hits = self.pool.collisions() if self.obstacles else []
        clearance = self.pool.clearance() if self.obstacles else math.inf
        self.min_clearance = min(getattr(self, 'min_clearance', math.inf), clearance)
        lane_metrics = ObstacleCourse.metrics(self.track, outer['station'], self.obstacles)
        ahead = [m['gap_ahead'] for m in lane_metrics if not m['passed']]
        return dict(lane='inner' if yellow < 0 else 'outer', yellow_offset=-yellow,
                    outer_white_margin=outer_white, inner_white_margin=inner_white,
                    road_margin=min(outer_white, inner_white), collision=bool(hits),
                    clearance=clearance, gap_ahead=min(ahead) if ahead else math.inf,
                    passed=sum(m['passed'] for m in lane_metrics), obstacles=lane_metrics)

    def _termination(self):
        s = self.state
        if self.use_obstacles:
            if s['collision']:
                return True, 'collision'
            if s['road_margin'] < self.exit_margin:
                return True, 'off_road'
            if abs(s['heading_error']) > self.max_heading_error:
                return True, 'wrong_way'
            return False, None
        if min(s['left_margin'], s['right_margin']) < self.exit_margin:
            return True, 'left_lane' if s['left_margin'] < s['right_margin'] else 'right_lane'
        if abs(s['heading_error']) > self.max_heading_error:
            return True, 'wrong_way'
        return False, None

    def _info(self, pwm, progress, end=None):
        info = {k: (v if isinstance(v, (str, bool, list)) else float(v) if not isinstance(v, (int, np.integer)) else int(v))
                for k, v in self.state.items()}
        info.update(direction=self.track.direction, frame=self.frame, time=self.sim.time,
                    pwm=pwm, applied=self.driver.applied, progress=float(progress),
                    distance=float(self.distance), end_reason=end)
        if self.use_sonar:
            latest = self.sonar_thread.latest()
            info['sonar_cm'] = None if latest is None or latest.distance_cm is None else float(latest.distance_cm)
            if self.use_obstacles and latest is not None and latest.distance_cm is not None:
                obstacle_geoms = {self.sim.model.geom(g).name for _, g in self.pool.active}
                self.sonar_saw_obstacle |= latest.geom in obstacle_geoms
        if self.use_obstacles:
            info.update(obstacle_count=len(self.obstacles), hidden=self.hidden, sonar_cue=bool(self.sonar_cue),
                        min_clearance=float(self.min_clearance),
                        sonar_saw_obstacle=bool(getattr(self, 'sonar_saw_obstacle', False)))
        return info

    def close(self):
        self.sim.close()


try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:          # LaneTask stays usable without Gymnasium
    gym = None

if gym is not None:
    class RaspbotLaneEnv(gym.Env):
        metadata = {'render_modes': ['rgb_array'], 'render_fps': 30}

        def __init__(self, config=CONFIG, reward_fn=None, render_mode=None, lean_info=False):
            super().__init__()
            self.task = LaneTask(config, reward_fn, lean_info=lean_info)
            self.render_mode = render_mode
            image = spaces.Box(0, 255, OBSERVATION_SHAPE, np.uint8)
            if self.task.use_sonar:
                n = sonar_size(self.task.sonar_thread.history_size)
                low, high = np.zeros(n, np.float32), np.ones(n, np.float32)
                if self.task.direction_input:      # last element: +1 ccw, -1 cw
                    low, high = np.append(low, np.float32(-1.)), np.append(high, np.float32(1.))
                self.observation_space = spaces.Dict(image=image, sonar=spaces.Box(low, high, dtype=np.float32))
            else:
                self.observation_space = image
            self.action_space = spaces.Box(-1., 1., (1,), np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return self.task.reset(seed=int(self.np_random.integers(2**63)), options=options)

        def step(self, action):
            return self.task.step(action)

        def set_smooth_weight(self, weight):
            """Change the reward's steering-smoothness weight mid-training (train.py --smooth-ramp)."""
            self.task.reward_fn.smooth_weight = float(weight)
            return self.task.reward_fn.smooth_weight

        def render(self):
            return self.task.camera_frame()        # full 960x540 frame, rendered on demand

        def close(self):
            self.task.close()

    # Truncation (episode.max_frames) is handled inside LaneTask, so no TimeLimit wrapper.
    if 'RaspbotLane-v0' not in gym.registry:
        gym.register(id='RaspbotLane-v0', entry_point='rlenv.lane_env:RaspbotLaneEnv')
