"""First-order output-shaft torque model with an optional normalized PWM dead zone."""
import math
import numpy as np
from simulator.vehicle_parameters import MOTOR


class MotorModel:
    def __init__(self, torque=MOTOR['torque_coefficient_nm'],
                 response_time=MOTOR['response_time_s'],
                 dead_zone=MOTOR.get('dead_zone', 0.0)):
        if any(not math.isfinite(v) or v < 0 for v in (torque, response_time)):
            raise ValueError('Motor coefficients must be finite and nonnegative')
        if not math.isfinite(dead_zone) or not 0 <= dead_zone < 1:
            raise ValueError('Dead zone must be finite and in [0, 1)')
        self.dead_zone = dead_zone
        self.torque = torque
        self.response_time = response_time
        self.activation = np.zeros(4)

    def update(self, pwm, dt):
        command = np.asarray(pwm, dtype=float)
        if command.shape != (4,) or not np.all(np.isfinite(command)):
            raise ValueError('Expected four finite normalized PWM commands')
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Motor timestep must be positive')
        command = np.clip(command, -1, 1)
        command = np.sign(command)*np.maximum(np.abs(command)-self.dead_zone, 0)/(1-self.dead_zone)
        alpha = 1.0 if self.response_time == 0 else -math.expm1(-dt/self.response_time)
        self.activation += alpha*(command-self.activation)
        return self.torque*self.activation
