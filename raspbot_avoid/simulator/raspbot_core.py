"""Reusable Raspbot physics core: reset to a pose, hold a wheel command, step, render.

This is the single place where the calibrated scene and motor model are combined, so the
interactive simulator (sim.py) and the reinforcement-learning environment share exactly the
same dynamics. It holds no track logic, control policy, UDP link or viewer.

Commands are normalized PWM in [-1, 1] (PWM/255), [left, right]; both wheels on a side
receive the same command, as on the real board ([0x01, L_DIR, L_PWM, R_DIR, R_PWM]).
"""
import math

import mujoco
import numpy as np

from simulator.camera_model import WideLens
from simulator.motor_model import MotorModel
from simulator.vehicle_parameters import CAMERA, MOTOR, VEHICLE

DT = .002
# The real car must sit stopped for 1 s before the first motor command; the measured runs
# used the same wait. Resetting with this settle time also lets the suspension-free
# chassis come to rest on its wheels (about 0.2 s) before any command is applied.
SETTLE_S = 1.


class RaspbotSim:
    def __init__(self, friction=None, damping=None, torque=None, response_time=None,
                 dead_zone=None, cone=None, left_scale=1., right_scale=1., extra_worldbody=''):
        from simulator.sim import scene  # scene XML stays in sim.py; imported lazily to avoid a cycle
        friction = VEHICLE['ground_friction'] if friction is None else friction
        damping = MOTOR['damping_nm_s_rad'] if damping is None else damping
        cone = VEHICLE.get('friction_cone', 'pyramidal') if cone is None else cone
        for name, value in (('left_scale', left_scale), ('right_scale', right_scale)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        self.model = mujoco.MjModel.from_xml_string(scene(friction, damping, cone, extra_worldbody))
        if abs(self.model.opt.timestep-DT) > 1e-12:
            raise ValueError('scene timestep differs from core DT')
        self.data = mujoco.MjData(self.model)
        self.motor = MotorModel(
            torque=MOTOR['torque_coefficient_nm'] if torque is None else torque,
            response_time=MOTOR['response_time_s'] if response_time is None else response_time,
            dead_zone=MOTOR.get('dead_zone', 0.) if dead_zone is None else dead_zone)
        self.scale = np.array([left_scale, right_scale])
        self.car = self.model.body('car').id
        self.spawn_height = float(self.model.body_pos[self.car, 2])
        self.command = np.zeros(2)
        self._renderers = {}
        self._lenses = {}

    # ----- state -------------------------------------------------------------------------
    def reset(self, x=None, y=None, yaw=None, settle_s=SETTLE_S):
        """Place the car at rest; None keeps the scene's start position or heading.

        Wheel angles, motor activation and the command are zeroed, and time restarts at 0
        after settling, so every episode begins like the real car after its 1 s stop.
        """
        mujoco.mj_resetData(self.model, self.data)
        if x is not None:
            self.data.qpos[0] = x
        if y is not None:
            self.data.qpos[1] = y
        if yaw is not None:
            self.data.qpos[3:7] = [math.cos(yaw/2), 0, 0, math.sin(yaw/2)]
        self.data.qpos[2] = self.spawn_height
        self.motor.activation[:] = 0
        self.command[:] = 0
        self.data.ctrl[:] = 0
        if settle_s > 0:
            mujoco.mj_step(self.model, self.data, nstep=round(settle_s/DT))
        self.data.time = 0.
        mujoco.mj_forward(self.model, self.data)

    def set_command(self, left, right):
        """Hold a normalized PWM command until changed; clipped to [-1, 1]."""
        command = np.array([left, right], dtype=float)
        if not np.all(np.isfinite(command)):
            raise ValueError('wheel command must be finite')
        self.command = np.clip(command*self.scale, -1, 1)

    def step(self, duration=DT):
        """Advance by duration (rounded to whole physics steps) with the held command."""
        steps = max(1, round(duration/DT))
        wheels = self.command[[0, 1, 0, 1]]
        for _ in range(steps):
            self.data.ctrl[:] = self.motor.update(wheels, DT)
            mujoco.mj_step(self.model, self.data)
        return steps

    # ----- ground truth (never available to the policy on the real car) ------------------
    @property
    def time(self):
        return float(self.data.time)

    def pose(self):
        """World (x, y, yaw) of the chassis frame; yaw counterclockwise from +x."""
        w, qx, qy, qz = self.data.qpos[3:7]
        yaw = math.atan2(2*(w*qz+qx*qy), 1-2*(qy*qy+qz*qz))
        return float(self.data.qpos[0]), float(self.data.qpos[1]), yaw

    def velocity(self):
        """Chassis-frame forward speed, leftward speed (m/s) and yaw rate (rad/s, CCW +).

        Free-joint qvel holds the origin's world linear velocity and the local angular
        velocity. (mj_objectVelocity's body-local frame is the principal-inertia frame,
        whose axes need not match the chassis axes, so it is not used here.)
        """
        w, qx, qy, qz = self.data.qpos[3:7]
        yaw = math.atan2(2*(w*qz+qx*qy), 1-2*(qy*qy+qz*qz))
        vx, vy = self.data.qvel[:2]
        c, s = math.cos(yaw), math.sin(yaw)
        return float(c*vx+s*vy), float(-s*vx+c*vy), float(self.data.qvel[5])

    # ----- camera ------------------------------------------------------------------------
    def render(self, width=CAMERA['width_px'], height=CAMERA['height_px'], region=None):
        """Front-camera RGB uint8 frame through the wide-lens model (no color/noise effects).

        The model camera is a pinhole whose fovy covers the lens; this renders it slightly
        larger and warps it with the barrel distortion (camera_model.WideLens). region=(top,
        bottom, left, right) returns only that part, identical to slicing the full frame.
        """
        key = (width, height)
        if key not in self._lenses:
            self._lenses[key] = WideLens.from_config(CAMERA, width, height)
        lens = self._lenses[key]
        return lens.apply(self.render_pinhole(lens.render_width, lens.render_height), region)

    def render_pinhole(self, width, height):
        """Undistorted render of the model camera (fovy = lens render_fovy)."""
        key = (width, height)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=height, width=width)
        renderer = self._renderers[key]
        mujoco.mj_forward(self.model, self.data)
        renderer.update_scene(self.data, camera='front')
        return renderer.render()

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
