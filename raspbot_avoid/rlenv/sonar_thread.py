"""O-2: the car's ultrasonic thread on the 2 ms physics grid, and the sonar observation.

Real car (planned QNX layout, docs/SONAR_TIMING.md). One measurement blocks for up to ~38 ms
(no echo) and the camera delivers a frame every 33 ms, so the sonar cannot share the camera
/ inference loop. It gets its own thread:

    sonar thread (periodic, period_s = 60 ms, absolute timer)
        trigger -> wait for the two Echo edges -> distance_cm -> publish
        (timestamp of completion) into a small buffer of the last `history` readings
        if a measurement overruns the period, the next one starts right after it
    inference thread (one run per camera frame)
        reads the buffer once, at the frame's capture time: the newest `history`
        COMPLETED readings and the age of the newest one

The simulator reproduces exactly that:
- the thread is already running when the episode starts (the 1 s stop): its phase relative
  to frame 0 is random and the buffer already holds readings of the resting car;
- a measurement triggered at physics step t uses the geometry at t (the car moves < 2 mm
  during a 1 m echo) and completes at t + trigger + echo start delay + echo pulse;
- the policy sees only readings completed by the capture step of its frame.

Observation (float32, 2*history+2 values, newest first):
    d_i   = min(distance_cm/100, range_m)/range_m    (no echo / timeout -> 1)
    v_i   = 1 if a distance <= range_m was read, else 0 (separates "far/none" from range_m)
    age   = min((capture - completion of newest)/age_scale_s, 1)
    seen  = min((capture - completion of the last reading with v = 1)/seen_scale_s, 1)
            (1 if nothing was within range_m since the episode began, prefill readings included). The only memory the
            policy has beyond 120 ms: after swerving, the obstacle leaves the beam, and this
            tells how long ago (at near-constant speed, how far back) it was last seen.
"""
import math
from collections import deque

import numpy as np

from simulator.raspbot_core import DT

DEFAULTS = dict(enabled=False, period_s=.06, history=3, range_m=1., age_scale_s=.1, seen_scale_s=3.)


def sonar_size(history):
    return 2*history+2


class SonarThread:
    """Scheduled by MultiRateDriver: fire(step) is called when physics reaches next_step."""

    def __init__(self, sonar, period_s=.06, history=3, range_m=1., age_scale_s=.1, seen_scale_s=3.):
        if not (math.isfinite(period_s) and period_s >= 2*DT):
            raise ValueError('sonar period must be at least two physics steps')
        if int(history) < 1 or not range_m > 0 or not age_scale_s > 0 or not seen_scale_s > 0:
            raise ValueError('sonar history, range and age scale must be positive')
        self.sonar = sonar
        self.period = round(period_s/DT)
        self.history_size = int(history)
        self.range_m, self.age_scale, self.seen_scale = float(range_m), float(age_scale_s), float(seen_scale_s)
        self.filter = None        # O-8: optional reading -> reading (rlenv/realism.py sonar errors)
        self.reset(0, np.random.default_rng(0))

    @classmethod
    def from_config(cls, sonar, cfg):
        c = dict(DEFAULTS, **(cfg or {}))
        return cls(sonar, c['period_s'], c['history'], c['range_m'], c['age_scale_s'], c['seen_scale_s'])

    def duration_steps(self, reading):
        c = self.sonar.config
        busy_us = c['trigger_pulse_us']+c['echo_start_delay_us_assumed']+reading.pulse_us
        return max(1, math.ceil(busy_us*1e-6/DT-1e-9))

    def reset(self, step, rng):
        """Episode start at `step` with the car at rest: the thread is mid-cycle (random phase)
        and its buffer holds the readings of the last `history` cycles."""
        self.history = deque(maxlen=self.history_size)    # (completion step, reading)
        self.pending = []
        self.last_seen = None                             # completion step of the last in-range reading
        self.log = []                                     # (trigger, completion, reading)
        phase = int(rng.integers(self.period))
        for k in range(self.history_size, 0, -1):
            trigger = step+phase-k*self.period
            self._measure(trigger)
        self.next_step = step+phase
        self.publish(step)

    def _measure(self, trigger):
        reading = self.sonar.measure()
        if self.filter is not None:
            reading = self.filter(reading)
        completion = trigger+self.duration_steps(reading)
        self.pending.append((completion, reading))
        self.log.append((trigger, completion, reading))
        return completion

    def fire(self, step):
        completion = self._measure(step)
        self.next_step = max(step+self.period, completion)

    def publish(self, step):
        ready = [p for p in self.pending if p[0] <= step]
        self.pending = [p for p in self.pending if p[0] > step]
        for item in sorted(ready, key=lambda p: p[0]):
            self.history.append(item)
            if self.in_range(item[1]):
                self.last_seen = item[0]

    def in_range(self, reading):
        return reading.distance_cm is not None and reading.distance_cm/100 <= self.range_m

    def latest(self):
        return self.history[-1][1] if self.history else None

    def observation(self, capture_step):
        """Sonar vector for the frame captured at capture_step (see module docstring)."""
        self.publish(capture_step)
        items = list(self.history)[::-1]
        d, v = [], []
        for _, reading in items:
            cm = reading.distance_cm
            valid = self.in_range(reading)
            d.append(min(cm/100, self.range_m)/self.range_m if valid else 1.)
            v.append(1. if valid else 0.)
        while len(d) < self.history_size:     # only if history was never filled
            d.append(1.)
            v.append(0.)
        age = min((capture_step-items[0][0])*DT/self.age_scale, 1.) if items else 1.
        seen = 1. if self.last_seen is None else min((capture_step-self.last_seen)*DT/self.seen_scale, 1.)
        return np.array(d+v+[age, seen], np.float32)
