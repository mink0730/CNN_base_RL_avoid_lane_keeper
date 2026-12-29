"""Exercise the six measured PWM runs using the normal scene and motor entry points."""
import unittest

import mujoco
import numpy as np

from tools.calibrate_dynamics import CASES, DT, SETTLE, Replay, coefficients, signed_turn
from simulator.motor_model import MotorModel
from simulator.scene import scene
from simulator.vehicle_parameters import PARAMETERS


class MeasuredRuns(unittest.TestCase):
    def test_clockwise_full_turn_and_left_turn(self):
        for degrees in (-370, 360):
            half_angle = np.linspace(0, np.deg2rad(degrees)/2, 201)
            zero = np.zeros_like(half_angle)
            quaternion = np.column_stack((np.cos(half_angle), zero, zero, np.sin(half_angle)))
            self.assertAlmostEqual(signed_turn(quaternion), degrees)

    def test_replay_matches_direct_physics(self):
        model = mujoco.MjModel.from_xml_string(scene())
        predictions = Replay().measure(np.r_[coefficients(PARAMETERS), PARAMETERS['motor'].get('dead_zone', 0.)])
        for (left, right, duration, _), prediction in zip(CASES, predictions):
            with self.subTest(left=left, right=right):
                data = mujoco.MjData(model)
                motor = MotorModel()
                mujoco.mj_step(model, data, nstep=SETTLE)
                start = data.qpos[:2].copy()
                headings = [data.qpos[3:7].copy()]
                command = np.array([left,right,left,right]) / 255.
                for _ in range(round(duration / DT)):
                    data.ctrl[:] = motor.update(command, DT)
                    mujoco.mj_step(model, data)
                    headings.append(data.qpos[3:7].copy())
                actual = (np.linalg.norm(data.qpos[:2]-start) if left == right
                          else signed_turn(np.array(headings)))
                self.assertAlmostEqual(prediction, actual, places=5)
