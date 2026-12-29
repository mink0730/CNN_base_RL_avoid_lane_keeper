"""Reward: keep the outer lane, pass obstacles through the inner lane, come back.

    r = w_lane*R_lane + w_avoid*R_avoid - w_s*(a_t - a_{t-1})^2
        - inner - center - curve - rear - end

R_lane   v+ * max(o, 0) + min(o, 0) + v-      on the OUTER lane, never looks at obstacles
           v = progress along the lane this frame / (v_ref * frame period), clipped to [-1, 1]
           o = 0.5*L(e, narrow) + 0.5*L(e, wide),  e = heading_error - psi_des
           psi_des = -clip(cte/cte_scale, -1, 1) * max_target_angle       (aim back to the center)
           L(x, phi) = 0.5 + 0.5*cos(pi*x/phi) if |x| < phi, else -0.025*(pi*|x|/phi - pi)
         ('posangle' reward of Kalapos et al. 2020.) The positive part is paid only in
         proportion to forward progress, so a car that stands still earns nothing.
R_avoid  min over obstacles not yet passed of
           1                                                           path clear
           clip((gap - avoid_end)/(avoid_start - avoid_end), 0, 1)     path blocked
         "clear" means the lateral distance to the obstacle is at least its half width + the
         car's half width + lateral_margin. 1 when there is no obstacle.
smooth   squared steering change: small corrections are nearly free, flipping is expensive.
inner    inner_penalty per frame in the inner lane once it is time to go back (info['assist']).
center   center_penalty*clip((|cte| - deadband)/(full - deadband), 0, 1) on a free outer lane.
curve    the same form for the offset toward the inside of a curve (yellow line side).
rear     rear_penalty*lat*(1 - behind/rear_length) right behind a passed obstacle, where lat falls
         from 1 to 0 as the side gap grows to rear_side: every extra cm before swinging back pays.
end      collision_penalty on a collision, termination_penalty on the other failures. The time
         limit costs nothing (the learner bootstraps through it).

Without an obstacle both lanes have R_avoid = 1, so the outer lane wins; in front of an obstacle
the inner lane wins because w_avoid > w_lane*(1 - R_lane(inner lane)). All quantities are
relative to the driving direction, so ccw and cw are symmetric.
"""
import math

from rlenv.obstacle_course import CAR_WIDTH_M, YELLOW_SIDE

FAILURES = ('wrong_way', 'collision', 'off_road')


def leaky_cosine(x, phi):
    z = math.pi*abs(x)/phi
    return .5+.5*math.cos(z) if z < math.pi else -.025*(z-math.pi)


def ramp(x, low, high):
    """0 at low, 1 at high, linear in between, clipped."""
    return max(0., min(1., (x-low)/(high-low)))


class DrivingReward:
    def __init__(self, frame_rate_hz=30., v_ref_mps=.33, cte_scale_m=.07, max_target_angle_deg=30.,
                 narrow_deg=10., wide_deg=50., smooth_weight=1., termination_penalty=10.,
                 lane_weight=1., avoid_weight=1.5, avoid_start_m=.7, avoid_end_m=.3, lateral_margin_m=.03,
                 collision_penalty=20., inner_penalty=1.6,
                 center_penalty=.4, center_deadband_m=.02, center_full_m=.06, center_clear_m=1.,
                 curve_inner_penalty=2., curve_inner_deadband_m=.01, curve_inner_full_m=.04, curve_min_curvature=.5,
                 rear_penalty=4., rear_length_m=.25, rear_side_m=.06):
        scales = (frame_rate_hz, v_ref_mps, cte_scale_m, max_target_angle_deg, narrow_deg, wide_deg,
                  rear_length_m, rear_side_m)
        if not all(math.isfinite(v) and v > 0 for v in scales):
            raise ValueError('reward scales must be positive')
        weights = (smooth_weight, termination_penalty, lane_weight, avoid_weight, lateral_margin_m, collision_penalty,
                   inner_penalty, center_penalty, center_clear_m, curve_inner_penalty, curve_min_curvature, rear_penalty)
        if not all(math.isfinite(v) and v >= 0 for v in weights):
            raise ValueError('reward weights and margins must be nonnegative')
        for low, high, name in ((avoid_end_m, avoid_start_m, 'avoid'), (center_deadband_m, center_full_m, 'center'),
                                (curve_inner_deadband_m, curve_inner_full_m, 'curve')):
            if not 0 <= low < high:
                raise ValueError(f'{name} ramp needs 0 <= start < end')
        self.step_ref = v_ref_mps/frame_rate_hz
        self.cte_scale, self.max_target = cte_scale_m, math.radians(max_target_angle_deg)
        self.narrow, self.wide = math.radians(narrow_deg), math.radians(wide_deg)
        self.smooth_weight = smooth_weight
        self.termination_penalty, self.collision_penalty = termination_penalty, collision_penalty
        self.lane_weight, self.avoid_weight = lane_weight, avoid_weight
        self.avoid_start, self.avoid_end, self.margin = avoid_start_m, avoid_end_m, lateral_margin_m
        self.inner_penalty = inner_penalty
        self.center_penalty, self.center_clear = center_penalty, center_clear_m
        self.center_deadband, self.center_full = center_deadband_m, center_full_m
        self.curve_penalty, self.curve_min_curvature = curve_inner_penalty, curve_min_curvature
        self.curve_deadband, self.curve_full = curve_inner_deadband_m, curve_inner_full_m
        self.rear_penalty, self.rear_length, self.rear_side = rear_penalty, rear_length_m, rear_side_m
        self.reset()

    @classmethod
    def from_config(cls, cfg):
        return cls(frame_rate_hz=cfg['timing']['camera_fps'], **cfg['reward'])

    def reset(self):
        self.previous_action = None
        self.terms = {}

    # ----- terms -------------------------------------------------------------------------
    def orientation(self, cte, heading_error):
        target = -max(-1., min(1., cte/self.cte_scale))*self.max_target
        e = heading_error-target
        return .5*leaky_cosine(e, self.narrow)+.5*leaky_cosine(e, self.wide)

    def lane_term(self, info):
        v = max(-1., min(1., info['progress']/self.step_ref))
        o = self.orientation(info['cte'], info['heading_error'])
        return max(v, 0.)*max(o, 0.)+min(o, 0.)+min(v, 0.)

    @staticmethod
    def toward_yellow(info):
        """Car offset from the outer lane center, + toward the yellow line."""
        return YELLOW_SIDE[info['direction']]*info['cte']

    def avoid_term(self, info):
        s, score = self.toward_yellow(info), 1.
        for o in info['obstacles']:
            if o['passed'] or abs(s-o['offset']) >= o['half_across']+CAR_WIDTH_M/2+self.margin:
                continue
            score = min(score, ramp(o['gap_ahead'], self.avoid_end, self.avoid_start))
        return score

    def center_and_curve_terms(self, info):
        """Both apply in the outer lane while no obstacle is within center_clear."""
        near = any((o['behind'] if o['passed'] else o['gap_ahead']) <= self.center_clear for o in info['obstacles'])
        if info['lane'] == 'inner' or near:
            return 0., 0.
        center = -self.center_penalty*ramp(abs(info['cte']), self.center_deadband, self.center_full)
        curve = 0.
        if abs(info['curvature']) > self.curve_min_curvature:
            curve = -self.curve_penalty*ramp(self.toward_yellow(info), self.curve_deadband, self.curve_full)
        return center, curve

    def rear_term(self, info):
        s, worst = self.toward_yellow(info), 0.
        for o in info['obstacles']:
            if o['passed'] and o['behind'] < self.rear_length:
                side_gap = abs(s-o['offset'])-(o['half_across']+CAR_WIDTH_M/2)   # < 0: back in its path
                lateral = max(0., min(1., 1-side_gap/self.rear_side))
                worst = min(worst, -self.rear_penalty*lateral*(1-o['behind']/self.rear_length))
        return worst

    def __call__(self, info):
        a = info['action']
        smooth = 0. if self.previous_action is None else -self.smooth_weight*(a-self.previous_action)**2
        self.previous_action = a
        end = 0.
        if info['end_reason'] in FAILURES:
            end = -(self.collision_penalty if info['end_reason'] == 'collision' else self.termination_penalty)
        center, curve = self.center_and_curve_terms(info)
        self.terms = dict(lane=self.lane_weight*self.lane_term(info), avoid=self.avoid_weight*self.avoid_term(info),
                          smooth=smooth, inner=-self.inner_penalty*info['assist'], center=center, curve=curve,
                          rear=self.rear_term(info), termination=end)
        return sum(self.terms.values())
