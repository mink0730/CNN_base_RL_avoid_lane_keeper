"""Multi-rate timing of the real control loop, reproduced on the 2 ms physics grid.

Real car (measured by the team):
- camera frames arrive at about 30 FPS: frame k is captured at t = k/30 s;
- the policy computes one action per frame, ready `inference_latency_s` after capture
  (not measured yet: 0 by default, randomized later in Step 9);
- the motor command is written to the board at about 50 Hz (every 20 ms); each write sends
  the most recent ready action. Until a new action is written the wheels keep the old one.

So the delay from a frame to the wheels is the inference latency plus a wait of 0-20 ms for
the next motor tick, and a frame interval (33.3 ms) contains one or two motor ticks.

All times are integer physics-step indices (500 steps/s), so frame k is at step
floor(k*500/30) (16 or 17 steps apart) and motor tick m at step m*10: no float drift.
"""
import json
import math

import numpy as np
from pathlib import Path

from simulator.raspbot_core import DT

CONFIG = Path(__file__).resolve().parents[1]/'configs/rl_env.json'
PHYSICS_HZ = round(1/DT)


class ControlTiming:
    def __init__(self, camera_fps=30, motor_update_hz=50, inference_latency_s=0.):
        if not (math.isfinite(camera_fps) and 0 < camera_fps <= PHYSICS_HZ):
            raise ValueError('camera_fps must be in (0, physics rate]')
        if not (math.isfinite(motor_update_hz) and 0 < motor_update_hz <= PHYSICS_HZ):
            raise ValueError('motor_update_hz must be in (0, physics rate]')
        if not (math.isfinite(inference_latency_s) and inference_latency_s >= 0):
            raise ValueError('inference_latency_s must be finite and nonnegative')
        self.camera_fps = camera_fps
        self.motor_update_hz = motor_update_hz
        self.latency_steps = round(inference_latency_s*PHYSICS_HZ)

    @classmethod
    def from_config(cls, path=CONFIG):
        return cls(**json.loads(Path(path).read_text())['timing'])

    def frame_step(self, k):
        """Physics step at which camera frame k is captured."""
        return math.floor(k*PHYSICS_HZ/self.camera_fps+1e-9)

    def next_motor_tick(self, step):
        """First motor-write step >= step."""
        period = PHYSICS_HZ/self.motor_update_hz
        return math.ceil(math.ceil(step/period-1e-9)*period-1e-9)


class MultiRateDriver:
    """Runs RaspbotSim frame by frame with the real camera/inference/motor timing.

    Usage per episode: reset() -> render/observe frame 0 -> act(left, right) -> observe
    frame 1 -> act(...) ... act() returns after physics has reached the next frame time.
    """

    def __init__(self, sim, timing):
        self.sim, self.timing = sim, timing
        # Step 9 randomization (0 = nominal): capture-time jitter and dropped camera frames.
        self.jitter_s = 0.
        self.drop_prob = 0.
        self.rng = np.random.default_rng()
        # Periodic tasks running beside the control loop (e.g. rlenv.sonar_thread.SonarThread):
        # objects with `next_step` and fire(step); fired when physics reaches next_step.
        self.tasks = []
        self.reset()

    def reset(self):
        """Clear all timing state. Call right after sim.reset() (time 0, command zero)."""
        self.frame = 0
        self.capture = 0             # physics step at which the current frame was captured
        self.dropped = 0
        self.step_index = 0
        self.next_tick = 0
        self.pending = []            # [(ready_step, (left, right))] computed, not yet written
        self.applied = (0., 0.)
        self.writes = []             # (step, command) log of motor writes, for checks

    def act(self, left, right):
        """Action computed from the current frame; advance physics to the next frame.

        Motor ticks in [this frame, next frame) are processed here. At each tick the most
        recent action whose ready time has passed is written; older ready ones are dropped
        (the board only ever receives the latest), later ones stay pending.
        """
        ready = self.capture+self.timing.latency_steps
        self.pending.append((ready, (float(left), float(right))))
        next_frame = self.frame+1
        if self.drop_prob and self.rng.random() < self.drop_prob:
            next_frame += 1          # the camera lost a frame: the policy sees the one after it
            self.dropped += 1
        target = self.timing.frame_step(next_frame)
        if self.jitter_s:
            jitter = round(self.rng.uniform(-self.jitter_s, self.jitter_s)*PHYSICS_HZ)
            target = max(self.capture+1, target+jitter)
        while self.next_tick < target:
            tick = self.next_tick
            self._advance(tick)
            due = [command for when, command in self.pending if when <= tick]
            if due:
                self.applied = due[-1]
                self.sim.set_command(*self.applied)
                self.writes.append((tick, self.applied))
                self.pending = [(when, command) for when, command in self.pending if when > tick]
            self.next_tick = self.timing.next_motor_tick(tick+1)
        self._advance(target)
        self.frame = next_frame
        self.capture = target
        return self.applied

    def _advance(self, step):
        """Run physics up to `step`, firing periodic tasks at their own steps on the way."""
        while self.tasks:
            task = min(self.tasks, key=lambda t: t.next_step)
            if task.next_step > step:
                break
            when = max(task.next_step, self.step_index)
            if when > self.step_index:
                self.sim.step((when-self.step_index)*DT)
                self.step_index = when
            task.fire(when)
        if step > self.step_index:
            self.sim.step((step-self.step_index)*DT)
            self.step_index = step
