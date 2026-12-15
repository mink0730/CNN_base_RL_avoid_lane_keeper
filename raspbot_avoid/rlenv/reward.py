"""Step 7: lane-following reward.

    r_t = v+ * max(r_orient, 0) + min(r_orient, 0) + v-  -  w_s*(a_t - a_{t-1})^2
          - P                                       (extra, on lane exit / wrong way)

    v       = progress along the lane this frame / (v_ref * frame period), clipped to [-1, 1]
    v+, v-  = max(v, 0), min(v, 0)
    r_orient (Kalapos et al. 'posangle', scaled to this lane):
        psi_des = -clip(cte / cte_scale, -1, 1) * max_target_angle     (aim back to the center)
        e       = heading_error - psi_des
        r_orient = 0.5*L(e, narrow) + 0.5*L(e, wide)
        L(x, phi) = 0.5 + 0.5*cos(pi*x/phi)               if |x| < phi
                  = -0.025*(pi*|x|/phi - pi)               otherwise (leaky: keeps a gradient)

Why the forward gate: the positive orientation reward is paid only in proportion to real
forward progress, so a well-aligned car that is not moving (start transient, stall, pushing
against something) earns nothing; moving backwards along the lane is negative. Misalignment
(r_orient < 0) is penalized whether or not the car moves. The gate saturates at v_ref (the
steady straight speed at PWM 70), so there is no incentive to go faster than nominal.

Smoothness is squared: small corrections cost almost nothing (0.2*0.04^2 = 0.0003), frame-to-
frame flipping costs a lot (+-0.4 dither: 0.128/step, +-1 bang-bang: 0.8/step). Dither through
the steering dead band slightly improves tracking (~+0.03/step), so it must cost more than that.

All quantities are relative to the driving direction, so ccw and cw are symmetric.
Truncation at the time limit gets no penalty (the learner must bootstrap through it).
"""
import json
import math
from pathlib import Path

from rlenv.obstacle_course import CAR_WIDTH_M, YELLOW_SIDE

CONFIG = Path(__file__).resolve().parents[1]/'configs/rl_env.json'
FAILURES = ('left_lane', 'right_lane', 'wrong_way', 'collision', 'off_road')


def leaky_cosine_reward(x, phi):
    z = math.pi*abs(x)/phi
    return .5+.5*math.cos(z) if z < math.pi else -.025*(z-math.pi)


class LaneReward:
    def __init__(self, v_ref_mps=.33, frame_rate_hz=30., cte_scale_m=.07, max_target_angle_deg=30.,
                 narrow_deg=10., wide_deg=50., smooth_weight=.2, termination_penalty=10.):
        values = (v_ref_mps, frame_rate_hz, cte_scale_m, max_target_angle_deg, narrow_deg, wide_deg)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError('reward scales must be positive')
        if smooth_weight < 0 or termination_penalty < 0:
            raise ValueError('weights must be nonnegative')
        self.step_ref = v_ref_mps/frame_rate_hz
        self.cte_scale = cte_scale_m
        self.max_target = math.radians(max_target_angle_deg)
        self.narrow, self.wide = math.radians(narrow_deg), math.radians(wide_deg)
        self.smooth_weight, self.penalty = smooth_weight, termination_penalty
        self.reset()

    @classmethod
    def from_config(cls, path=CONFIG):
        cfg = json.loads(Path(path).read_text()) if not isinstance(path, dict) else path
        return cls(frame_rate_hz=cfg['timing']['camera_fps'], **cfg['reward'])

    def reset(self):
        self.previous_action = None
        self.terms = {}

    def orientation(self, cte, heading_error):
        target = -max(-1., min(1., cte/self.cte_scale))*self.max_target
        e = heading_error-target
        return .5*leaky_cosine_reward(e, self.narrow)+.5*leaky_cosine_reward(e, self.wide)

    def __call__(self, info):
        v = max(-1., min(1., info['progress']/self.step_ref))
        orient = self.orientation(info['cte'], info['heading_error'])
        drive = max(v, 0.)*max(orient, 0.)+min(orient, 0.)+min(v, 0.)
        a = info['action']
        smooth = 0. if self.previous_action is None else -self.smooth_weight*(a-self.previous_action)**2
        self.previous_action = a
        end = -self.penalty if info['end_reason'] in FAILURES else 0.
        self.terms = dict(orient=orient, speed_ratio=v, drive=drive, smooth=smooth, termination=end)
        return drive+smooth+end


class AvoidReward(LaneReward):
    """O-4: lane reward with a free window around each obstacle (docs/OBSTACLE_AVOIDANCE.md).

    lam in [0, 1] says how much the lane-keeping terms apply; per obstacle
        lam_i = 1                                   gap_ahead > free_distance (not perceivable yet)
              = 0                                   from there until the rear is return_after past it
              = clip((behind-return_after)/return_ramp, 0, 1)   afterwards (gentle return)
    lam = min over obstacles (1 with none). Then
        orient = lam*r_orient(cte, heading) + (1-lam)*L(heading_error, free_wide)
        inner  = -lam*inner_lane_penalty            while the chassis center is in the inner lane
        near   = -near_miss_penalty*clip(1-clearance/near_miss, 0, 1)
        r = v+ * max(orient, 0) + min(orient, 0) + v- + inner + near + smooth + termination
    Inside the window only progress along the lane and not pointing too far off it count, so
    when and how to swerve is left to learning; the window opens at the sonar input range.

    O-7 potential shaping (Ng, Harada & Russell 1999), off when potential_scale is 0:
        Phi(s) = potential_scale * (1-lam) * u,   u = lateral position, 0 at the outer lane center,
                                                  1 at the inner lane center (clipped)
        shaping = gamma*Phi(s') - Phi(s), with Phi = 0 at a failure end.
    It pays for moving toward the free lane while an obstacle is near and takes it back when the
    window closes, so it sums to Phi(end)-Phi(start) over an episode and leaves the optimal policy
    unchanged; it only gives B's exploration a direction.
    """
    def __init__(self, free_distance_m=1., return_after_m=.15, return_ramp_m=.5, inner_lane_penalty=1.,
                 near_miss_m=.05, near_miss_penalty=.2, free_wide_deg=50., potential_scale=0.,
                 potential_gamma=.99, **lane):
        super().__init__(**lane)
        if not (potential_scale >= 0 and 0 < potential_gamma <= 1):
            raise ValueError('potential_scale must be nonnegative, potential_gamma in (0, 1]')
        self.potential_scale, self.potential_gamma = float(potential_scale), float(potential_gamma)
        values = (free_distance_m, return_ramp_m, near_miss_m, free_wide_deg)
        if not all(math.isfinite(v) and v > 0 for v in values) or min(return_after_m, inner_lane_penalty, near_miss_penalty) < 0:
            raise ValueError('avoid reward scales must be positive, weights nonnegative')
        self.free_distance, self.return_after, self.return_ramp = free_distance_m, return_after_m, return_ramp_m
        self.inner_penalty, self.near_miss, self.near_penalty = inner_lane_penalty, near_miss_m, near_miss_penalty
        self.free_wide = math.radians(free_wide_deg)

    @classmethod
    def from_config(cls, path=CONFIG):
        cfg = json.loads(Path(path).read_text()) if not isinstance(path, dict) else path
        avoid = dict(cfg['avoid_reward'])
        mode = avoid.pop('mode', 'free')
        if mode not in ('free', 'target', 'split'):
            raise ValueError(f'unknown avoid_reward mode {mode!r}')
        if mode == 'split':     # only its own keys (avoid_reward.split); the free-window keys are ignored
            return SplitReward(frame_rate_hz=cfg['timing']['camera_fps'], **cfg['reward'], **avoid.get('split', {}))
        avoid.pop('split', None)
        if cls is AvoidReward and mode == 'target':
            cls = TargetLaneReward
        return cls(frame_rate_hz=cfg['timing']['camera_fps'], **cfg['reward'], **avoid)

    def lane_weight(self, obstacles):
        lam = 1.
        for o in obstacles:
            if o['gap_ahead'] > self.free_distance:
                continue
            lam = min(lam, max(0., min(1., (o['behind']-self.return_after)/self.return_ramp)))
        return lam

    def reset(self):
        super().reset()
        self.previous_potential = 0.

    @staticmethod
    def lateral_position(info):
        """0 at the outer lane center, 1 at the inner lane center, clipped (from the line margins)."""
        s = info['yellow_offset']
        outer_center = -(info['outer_white_margin']-s)/2
        inner_center = (info['inner_white_margin']+s)/2
        span = inner_center-outer_center
        return 0. if span <= 0 else max(0., min(1., (s-outer_center)/span))

    def potential(self, info, lam):
        if self.potential_scale == 0 or info['end_reason'] in FAILURES or 'yellow_offset' not in info:
            return 0.
        return self.potential_scale*(1-lam)*self.lateral_position(info)

    def __call__(self, info):
        v = max(-1., min(1., info['progress']/self.step_ref))
        lam = self.lane_weight(info.get('obstacles', []))
        lane = self.orientation(info['cte'], info['heading_error'])
        free = leaky_cosine_reward(info['heading_error'], self.free_wide)
        orient = lam*lane+(1-lam)*free
        drive = max(v, 0.)*max(orient, 0.)+min(orient, 0.)+min(v, 0.)
        inner = -lam*self.inner_penalty if info.get('lane') == 'inner' else 0.
        clearance = info.get('clearance')
        near = 0. if clearance is None or not math.isfinite(clearance) else \
            -self.near_penalty*max(0., min(1., 1-clearance/self.near_miss))
        a = info['action']
        smooth = 0. if self.previous_action is None else -self.smooth_weight*(a-self.previous_action)**2
        self.previous_action = a
        end = -self.penalty if info['end_reason'] in FAILURES else 0.
        phi = self.potential(info, lam)
        shaping = self.potential_gamma*phi-self.previous_potential if self.potential_scale else 0.
        self.previous_potential = phi
        self.terms = dict(orient=orient, speed_ratio=v, drive=drive, lane_weight=lam, inner=inner,
                          near=near, smooth=smooth, termination=end, shaping=shaping)
        return drive+inner+near+smooth+end+shaping


class TargetLaneReward(AvoidReward):
    """O-7 reward A (avoid_reward mode "target"): the lane reward follows a target line that moves
    to the inner lane while an obstacle is near (docs/OBSTACLE_AVOIDANCE.md).

    Per obstacle the target weight w (0 = outer lane center, 1 = inner lane center) is
        0                                        gap_ahead > target_start_m
        ramps 0 -> 1                             target_start_m .. target_full_m
        1                                        until the rear is return_after_m past the obstacle
        ramps 1 -> 0 over return_ramp_m          afterwards
    w = max over obstacles. Then cte is taken from the target line (both lane centers come from
    the line margins), and
        r = v+ * max(orient, 0) + min(orient, 0) + v- - (1-w)*inner_lane_penalty [inner lane]
            + near + smooth + termination
    With no obstacle near (w = 0) this is exactly the free-window reward outside its window.
    """
    def __init__(self, target_start_m=1., target_full_m=.6, **avoid):
        super().__init__(**avoid)
        if not (math.isfinite(target_start_m) and 0 < target_full_m < target_start_m):
            raise ValueError('need 0 < target_full_m < target_start_m')
        self.target_start, self.target_full = float(target_start_m), float(target_full_m)

    def target_weight(self, obstacles):
        w = 0.
        for o in obstacles:
            gap = o['gap_ahead']
            if gap > self.target_start:
                continue
            onset = max(0., min(1., (self.target_start-gap)/(self.target_start-self.target_full)))
            back = max(0., min(1., 1-(o['behind']-self.return_after)/self.return_ramp))
            w = max(w, min(onset, back))
        return w

    def target_cte(self, info, w):
        """cte (+ = left) measured from the target line."""
        if w == 0 or 'yellow_offset' not in info:
            return info['cte']
        s = info['yellow_offset']
        outer_center = -(info['outer_white_margin']-s)/2
        inner_center = (info['inner_white_margin']+s)/2
        side = 1. if info.get('direction', 'ccw') == 'ccw' else -1.   # cte sign toward the yellow line
        return info['cte']-side*w*(inner_center-outer_center)

    def __call__(self, info):
        v = max(-1., min(1., info['progress']/self.step_ref))
        obstacles = info.get('obstacles', [])
        w = self.target_weight(obstacles)
        lam = self.lane_weight(obstacles)
        orient = self.orientation(self.target_cte(info, w), info['heading_error'])
        drive = max(v, 0.)*max(orient, 0.)+min(orient, 0.)+min(v, 0.)
        inner = -(1-w)*self.inner_penalty if info.get('lane') == 'inner' else 0.
        clearance = info.get('clearance')
        near = 0. if clearance is None or not math.isfinite(clearance) else \
            -self.near_penalty*max(0., min(1., 1-clearance/self.near_miss))
        a = info['action']
        smooth = 0. if self.previous_action is None else -self.smooth_weight*(a-self.previous_action)**2
        self.previous_action = a
        end = -self.penalty if info['end_reason'] in FAILURES else 0.
        phi = self.potential(info, lam)
        shaping = self.potential_gamma*phi-self.previous_potential if self.potential_scale else 0.
        self.previous_potential = phi
        self.terms = dict(orient=orient, speed_ratio=v, drive=drive, target_weight=w, lane_weight=lam,
                          inner=inner, near=near, smooth=smooth, termination=end, shaping=shaping)
        return drive+inner+near+smooth+end+shaping


class SplitReward(LaneReward):
    """O-7 split reward (avoid_reward mode "split", docs/OBSTACLE_AVOIDANCE.md): two terms that
    each measure one thing, traded off by their weights (like Petryshyn et al. 2024, DeepRacer:
    lane x 1 + obstacle x 2), no free window.

        r = w_lane*R_lane + w_avoid*R_avoid - w_s*(a_t - a_{t-1})^2 - end
        R_lane  = the lane reward's drive term on the OUTER lane (forward progress x posangle
                  orientation toward the outer lane center); never looks at obstacles. In the
                  inner lane it falls by itself (~0.09 at the inner center), so there is no
                  separate inner-lane penalty.
        R_avoid = min over obstacles not yet passed of
                  1                                        path clear: |s - offset| >= half_across
                                                           + car_half_width + lateral_margin
                  clip((gap - avoid_end)/(avoid_start - avoid_end), 0, 1)   path blocked
                  (s = car lateral position toward the yellow line, offset = the obstacle's;
                  gap = car front to near face). 1 with no obstacle.
        end     = collision_penalty on a collision, termination_penalty on the other failures.
    Weights: with no obstacle both lanes have R_avoid = 1, so the outer lane wins by
    w_lane*(1 - R_lane(inner)); in front of an obstacle the inner lane wins when
    w_avoid > w_lane*(1 - R_lane(inner)). After the pass R_avoid is 1 again: go back.
        inner   = inner_penalty while info['assist'] (inner lane after the pass / on a free road;
                  return_assist config), 0 by default.
        center  = O-8 centering (avoid_o8_center): -center_penalty*clip((|cte| - center_deadband_m)
                  / (center_full_m - center_deadband_m), 0, 1) in the outer lane while no obstacle
                  is near (none ahead within center_clear_m, none passed by less than
                  center_clear_m); 0 by default. The O-8 models cut curves by ~4.5 cm toward the
                  yellow line; posangle alone tolerated it.
        curve   = O-8 curve inner-side term (avoid_o8_zoom_curve): -curve_inner_penalty*clip((s -
                  curve_inner_deadband_m)/(curve_inner_full_m - curve_inner_deadband_m), 0, 1) with s
                  the car's offset toward the yellow line, only in curves (|curvature| >
                  curve_min_curvature) and under the same outer-lane / no-obstacle gate as center;
                  0 by default. With the real-car lens zoom (x1.2) the models cut curves by 5-6 cm.
        outer   = O-8 outer-side term (avoid_o8_zc_outer): -outer_penalty*clip((-s - outer_deadband_m)
                  /(outer_full_m - outer_deadband_m), 0, 1), s as for curve (so -s = offset toward the
                  outer white line), on curves and straights, same gate as center; 0 by default. The
                  curve-term model ran onto the outer white line after curves on the real car.
    """
    def __init__(self, lane_weight=1., avoid_weight=2., avoid_start_m=1., avoid_end_m=.3,
                 lateral_margin_m=.03, collision_penalty=20., inner_penalty=0., center_penalty=0.,
                 center_deadband_m=.02, center_full_m=.06, center_clear_m=1., curve_inner_penalty=0.,
                 curve_inner_deadband_m=.01, curve_inner_full_m=.04, curve_min_curvature=.5,
                 outer_penalty=0., outer_deadband_m=.02, outer_full_m=.05, **lane):
        super().__init__(**lane)
        if not (outer_penalty >= 0 and 0 <= outer_deadband_m < outer_full_m):
            raise ValueError('need outer_penalty >= 0 and 0 <= outer_deadband_m < outer_full_m')
        self.outer_penalty, self.outer_deadband, self.outer_full = float(outer_penalty), float(outer_deadband_m), float(outer_full_m)
        if not (curve_inner_penalty >= 0 and 0 <= curve_inner_deadband_m < curve_inner_full_m and curve_min_curvature >= 0):
            raise ValueError('need curve_inner_penalty >= 0 and 0 <= curve_inner_deadband_m < curve_inner_full_m')
        self.curve_penalty, self.curve_deadband = float(curve_inner_penalty), float(curve_inner_deadband_m)
        self.curve_full, self.curve_min_k = float(curve_inner_full_m), float(curve_min_curvature)
        if not (center_penalty >= 0 and 0 <= center_deadband_m < center_full_m and center_clear_m >= 0):
            raise ValueError('need center_penalty >= 0 and 0 <= center_deadband_m < center_full_m')
        self.center_penalty, self.center_deadband = float(center_penalty), float(center_deadband_m)
        self.center_full, self.center_clear = float(center_full_m), float(center_clear_m)
        if not (lane_weight >= 0 and avoid_weight >= 0 and collision_penalty >= 0 and lateral_margin_m >= 0):
            raise ValueError('split reward weights and margins must be nonnegative')
        if not (math.isfinite(avoid_start_m) and 0 <= avoid_end_m < avoid_start_m):
            raise ValueError('need 0 <= avoid_end_m < avoid_start_m')
        self.w_lane, self.w_avoid = float(lane_weight), float(avoid_weight)
        self.avoid_start, self.avoid_end = float(avoid_start_m), float(avoid_end_m)
        self.margin, self.collision_penalty = float(lateral_margin_m), float(collision_penalty)
        # O-7 return assist: subtracted per frame while info['assist'] (inner lane, obstacles
        # passed or far, rlenv/lane_env.py LaneTask.assist). No time limit: every frame costs the
        # same, so going back sooner is always better and there is no deadline to learn.
        if not (math.isfinite(inner_penalty) and inner_penalty >= 0):
            raise ValueError('inner_penalty must be finite and nonnegative')
        self.inner_penalty = float(inner_penalty)

    def avoid_score(self, info):
        obstacles = info.get('obstacles', [])
        if not obstacles:
            return 1.
        s = YELLOW_SIDE[info.get('direction', 'ccw')]*info['cte']
        score = 1.
        for o in obstacles:
            if o['passed']:
                continue
            if abs(s-o['offset']) >= o['half_across']+CAR_WIDTH_M/2+self.margin:
                continue
            ramp = (o['gap_ahead']-self.avoid_end)/(self.avoid_start-self.avoid_end)
            score = min(score, max(0., min(1., ramp)))
        return score

    def __call__(self, info):
        v = max(-1., min(1., info['progress']/self.step_ref))
        orient = self.orientation(info['cte'], info['heading_error'])
        lane = max(v, 0.)*max(orient, 0.)+min(orient, 0.)+min(v, 0.)
        avoid = self.avoid_score(info)
        a = info['action']
        smooth = 0. if self.previous_action is None else -self.smooth_weight*(a-self.previous_action)**2
        self.previous_action = a
        reason = info['end_reason']
        end = -self.collision_penalty if reason == 'collision' else (-self.penalty if reason in FAILURES else 0.)
        inner = -self.inner_penalty*float(info.get('assist', 0.))
        center = curve = outer = 0.
        if (self.center_penalty or self.curve_penalty or self.outer_penalty) and info.get('lane') != 'inner' and all(
                (o['behind'] > self.center_clear) if o['passed'] else (o['gap_ahead'] > self.center_clear)
                for o in info.get('obstacles', [])):
            x = (abs(info['cte'])-self.center_deadband)/(self.center_full-self.center_deadband)
            center = -self.center_penalty*max(0., min(1., x))
            if self.curve_penalty and abs(info.get('curvature', 0.)) > self.curve_min_k:
                s = YELLOW_SIDE[info.get('direction', 'ccw')]*info['cte']
                x = (s-self.curve_deadband)/(self.curve_full-self.curve_deadband)
                curve = -self.curve_penalty*max(0., min(1., x))
            if self.outer_penalty:
                s = YELLOW_SIDE[info.get('direction', 'ccw')]*info['cte']
                x = (-s-self.outer_deadband)/(self.outer_full-self.outer_deadband)
                outer = -self.outer_penalty*max(0., min(1., x))
        self.terms = dict(orient=orient, speed_ratio=v, lane=lane, avoid=avoid, smooth=smooth, termination=end,
                          inner=inner, center=center, curve=curve, outer=outer)
        return self.w_lane*lane+self.w_avoid*avoid+smooth+end+inner+center+curve+outer
