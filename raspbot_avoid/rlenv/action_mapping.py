"""Policy action -> integer wheel PWM, defined so QNX C++ can reproduce it bit for bit.

Steering action a in [-1, 1] (positive = turn LEFT, matching the CCW-positive yaw convention;
the car drives both directions, so left and right curves both occur). With base speed B and steering gain G (both in PWM units):

    a       = clamp(a, -1, 1)                       (NaN is rejected, never clamped)
    left    = clamp(floor(B - G*a + 0.5), PMIN, PMAX)
    right   = clamp(floor(B + G*a + 0.5), PMIN, PMAX)

floor(x + 0.5) is used instead of Python's round() (banker's rounding) so that C++ gets the
same integer with std::floor(x + 0.5). The board receives these integers directly
([0x01, L_DIR, L_PWM, R_DIR, R_PWM]); the simulator receives PWM/255. Driving is
forward-only: lane following needs no reverse, and it keeps the action space minimal.
"""
import json
import math
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1]/'configs/rl_env.json'


class ActionMapping:
    def __init__(self, base_pwm=70, steer_gain_pwm=30, pwm_min=0, pwm_max=255):
        values = (base_pwm, steer_gain_pwm, pwm_min, pwm_max)
        if any(not math.isfinite(v) for v in values) or not 0 <= pwm_min <= pwm_max <= 255:
            raise ValueError('PWM limits must satisfy 0 <= pwm_min <= pwm_max <= 255')
        if steer_gain_pwm < 0 or not pwm_min <= base_pwm-steer_gain_pwm <= base_pwm+steer_gain_pwm <= pwm_max:
            raise ValueError('base +/- steering gain must stay inside the PWM limits')
        self.base = float(base_pwm)
        self.gain = float(steer_gain_pwm)
        self.pwm_min = int(pwm_min)
        self.pwm_max = int(pwm_max)

    @classmethod
    def from_config(cls, path=CONFIG):
        return cls(**json.loads(Path(path).read_text())['action'])

    def _pwm(self, value):
        return min(self.pwm_max, max(self.pwm_min, math.floor(value+.5)))

    def to_pwm(self, action):
        """Integer (left, right) PWM for one steering action."""
        a = float(action)
        if math.isnan(a):
            raise ValueError('action must not be NaN')
        a = min(1., max(-1., a))
        return self._pwm(self.base-self.gain*a), self._pwm(self.base+self.gain*a)

    def to_normalized(self, action):
        """(left, right) as the simulator's normalized command PWM/255."""
        left, right = self.to_pwm(action)
        return left/255, right/255
