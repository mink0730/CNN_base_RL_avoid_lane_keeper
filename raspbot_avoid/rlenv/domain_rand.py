"""Step 9: simulation conditions that differ from (or are uncertain on) the real car.

`Conditions` holds one value per factor; the defaults are the nominal simulator, so
`DomainApplier(task).apply(Conditions())` leaves a LaneTask exactly as built. Every apply()
sets every factor from the stored nominal values (nothing accumulates between episodes).
Call apply() before task.reset(): reset settles the physics and renders the first frame.

Factors (see docs/RL_ENVIRONMENT.md, Step 9):
  image     exposure (overall gain), channel_gain (x NoIR gain), offset (+ NoIR offset, DN),
            gamma (tone curve), noise (x sensor noise strength)
  scene     light (x headlight/light/track-emission intensity), floor (x floor color),
            ink (x track art color)
  camera    pitch_deg (added to the 31.34 deg mount, + = more downward), yaw_deg, roll_deg (O-8), height_m, lateral_m
            (mount offsets), k1_scale (x lens distortion k1), focal_scale (x lens focal length,
            >1 = narrower view, the scene looks magnified; real-car frames fit about 1.2)
  dynamics  torque (x motor torque, also battery voltage), left_right (left/right wheel
            gain ratio, >1 = left stronger), dead_zone (normalized PWM, nominal 0.0795),
            response_time (motor first-order time constant s, nominal 0.06),
            friction (x ground/wheel friction), mass (x all body masses and inertias)
  timing    latency_s (capture -> motor write delay), frame_jitter_s (capture time +-),
            frame_drop (probability a camera frame is lost)

`sample(rng, ranges)` draws Conditions from the `randomization` block of configs/rl_env.json:
every entry is [low, high]; ratio factors (LOG_UNIFORM) are drawn log-uniformly so that x0.5
and x2 are equally likely, the rest uniformly; channel_gain and offset_dn per channel, either one
[low, high] for all three or one per channel ([[R],[G],[B]], e.g. a wider red range because the
real NoIR frames look redder than the nominal model).
Factors absent from the block stay nominal.
"""
from dataclasses import dataclass, field, fields, replace
import math

import cv2
import mujoco
import numpy as np

from simulator.camera_model import NoirColor, WideLens
from simulator.vehicle_parameters import CAMERA, MOTOR

PHYSICS_HZ = 500


@dataclass(frozen=True)
class Conditions:
    exposure: float = 1.
    channel_gain: tuple = (1., 1., 1.)
    offset: tuple = (0., 0., 0.)
    gamma: float = 1.
    noise: float = 1.
    light: float = 1.
    floor: float = 1.
    ink: float = 1.
    pitch_deg: float = 0.
    yaw_deg: float = 0.
    roll_deg: float = 0.
    height_m: float = 0.
    lateral_m: float = 0.
    k1_scale: float = 1.
    focal_scale: float = 1.
    torque: float = 1.
    left_right: float = 1.
    dead_zone: float = field(default_factory=lambda: float(MOTOR.get('dead_zone', 0.)))
    friction: float = 1.
    mass: float = 1.
    response_time: float = field(default_factory=lambda: float(MOTOR['response_time_s']))
    latency_s: float = 0.
    frame_jitter_s: float = 0.
    frame_drop: float = 0.

    def changed(self):
        """{name: value} of the factors that differ from nominal."""
        nominal = Conditions()
        return {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) != getattr(nominal, f.name)}

    def with_(self, **kw):
        return replace(self, **kw)


class PhotometricColor:
    """NoIR nominal color with exposure, channel gain/offset and gamma, as one cv2.LUT.

    y = exposure * (noir_gain*channel_gain*x + noir_offset + offset);  out = 255*(y/255)^gamma
    """
    def __init__(self, exposure=1., channel_gain=(1., 1., 1.), offset=(0., 0., 0.), gamma=1.):
        x = np.arange(256, dtype=np.float64)[:, None]
        noir = NoirColor()   # its float32 gain/offset, so nominal conditions reproduce it exactly
        gain = noir.gain.astype(np.float64)*np.asarray(channel_gain, float)
        y = exposure*(x*gain+noir.offset.astype(np.float64)+np.asarray(offset, float))
        y = 255*np.power(np.clip(y, 0, 255)/255, gamma)
        self._lut = np.clip(np.rint(y), 0, 255).astype(np.uint8).reshape(256, 1, 3)

    def apply(self, rgb):
        return cv2.LUT(np.ascontiguousarray(rgb, dtype=np.uint8), self._lut)


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


class DomainApplier:
    def __init__(self, task):
        self.task = task
        sim = task.sim
        m = sim.model
        self.cam = m.camera('front').id
        self.plane = next(i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE)
        self.ink = m.material('ink').id
        self.nominal = dict(
            headlight_ambient=m.vis.headlight.ambient.copy(), headlight_diffuse=m.vis.headlight.diffuse.copy(),
            light_diffuse=m.light_diffuse.copy(), emission=m.mat_emission.copy(), floor=m.geom_rgba[self.plane].copy(),
            ink=m.mat_rgba[self.ink].copy(), cam_pos=m.cam_pos[self.cam].copy(), cam_quat=m.cam_quat[self.cam].copy(),
            cam_fovy=float(m.cam_fovy[self.cam]), friction=m.geom_friction[:, 0].copy(), mass=m.body_mass.copy(),
            inertia=m.body_inertia.copy(), torque=sim.motor.torque, response_time=sim.motor.response_time, scale=sim.scale.copy(),
            noise=task.noise_strength, latency=task.timing.latency_steps)
        self.lens0 = WideLens.from_config(CAMERA)
        self._lens_cache = {(1., 1.): self.lens0}
        self.conditions = Conditions()

    def apply(self, c: Conditions):
        task, sim, n = self.task, self.task.sim, self.nominal
        m = sim.model
        # image
        task.color = PhotometricColor(c.exposure, c.channel_gain, c.offset, c.gamma)
        task.noise_strength = n['noise']*c.noise
        task.noise.strength = task.noise_strength
        # scene lighting and colors
        m.vis.headlight.ambient[:] = np.clip(n['headlight_ambient']*c.light, 0, 1)
        m.vis.headlight.diffuse[:] = np.clip(n['headlight_diffuse']*c.light, 0, 1)
        m.light_diffuse[:] = np.clip(n['light_diffuse']*c.light, 0, 1)
        m.mat_emission[:] = np.clip(n['emission']*c.light, 0, 1)
        m.geom_rgba[self.plane, :3] = np.clip(n['floor'][:3]*c.floor, 0, 1)
        m.mat_rgba[self.ink, :3] = np.clip(n['ink'][:3]*c.ink, 0, 1)
        # camera mount: body frame x forward, y left, z up; pitch about the camera's own x axis
        m.cam_pos[self.cam] = n['cam_pos']+np.array([0., c.lateral_m, c.height_m])
        half = math.radians(c.pitch_deg)/2
        quat = _quat_mul(n['cam_quat'], np.array([math.cos(half), -math.sin(half), 0., 0.]))
        # O-8 mount yaw (+ = camera turned left, about its own y axis) and roll (about its z axis)
        if c.yaw_deg or c.roll_deg:
            y, r = math.radians(c.yaw_deg)/2, math.radians(c.roll_deg)/2
            quat = _quat_mul(_quat_mul(quat, np.array([math.cos(y), 0., math.sin(y), 0.])),
                             np.array([math.cos(r), 0., 0., math.sin(r)]))
        m.cam_quat[self.cam] = quat
        # lens distortion: a different k1 needs a different pinhole fovy and remap tables
        # focal_scale is snapped to 0.025 steps so the lens tables (~0.1 s to build) are reused
        focal = round(c.focal_scale*40)/40
        key = (round(c.k1_scale, 6), focal)
        if key not in self._lens_cache:
            if len(self._lens_cache) > 64:   # continuous draws: keep the cache bounded
                self._lens_cache = {(1., 1.): self.lens0}
            self._lens_cache[key] = WideLens(self.lens0.width, self.lens0.height, self.lens0.focal_px*focal,
                                             self.lens0.k1*c.k1_scale)
        lens = self._lens_cache[key]
        m.cam_fovy[self.cam] = n['cam_fovy'] if key == (1., 1.) else lens.render_fovy
        sim._lenses = {(lens.width, lens.height): lens}
        # dynamics
        sim.motor.torque = n['torque']*c.torque
        sim.motor.dead_zone = c.dead_zone
        sim.motor.response_time = c.response_time
        sim.scale = n['scale']*np.array([math.sqrt(c.left_right), 1/math.sqrt(c.left_right)])
        m.geom_friction[:, 0] = n['friction']*c.friction
        m.body_mass[:] = n['mass']*c.mass
        m.body_inertia[:] = n['inertia']*c.mass
        # timing
        task.timing.latency_steps = round(c.latency_s*PHYSICS_HZ) if c.latency_s else n['latency']
        task.driver.jitter_s = c.frame_jitter_s
        task.driver.drop_prob = c.frame_drop
        self.conditions = c
        return c


LOG_UNIFORM = {'exposure', 'gamma', 'noise', 'light', 'floor', 'ink', 'torque', 'left_right', 'friction',
               'k1_scale', 'focal_scale', 'mass', 'response_time'}
PER_CHANNEL = {'channel_gain', 'offset_dn'}
CONFIG_NAMES = {'offset_dn': 'offset', 'dead_zone_pwm': 'dead_zone'}


def validate_ranges(ranges):
    known = {f.name for f in fields(Conditions)} | set(CONFIG_NAMES)
    for name, value in ranges.items():
        if name == 'enabled':
            continue
        if name not in known:
            raise ValueError(f'unknown randomization factor {name!r}')
        pairs = _per_channel(value) if name in PER_CHANNEL else [value]
        for pair in pairs:
            if not _is_range(pair):
                raise ValueError(f'randomization.{name} must be [low, high]' +
                                 (' or three of them (R, G, B)' if name in PER_CHANNEL else ''))
            if name in LOG_UNIFORM and pair[0] <= 0:
                raise ValueError(f'randomization.{name} must be positive (log-uniform)')


def _is_range(v):
    return (isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v)
            and all(math.isfinite(x) for x in v) and v[0] <= v[1])


def _per_channel(value):
    """[low, high] -> the same range three times; [[R], [G], [B]] -> as given."""
    if isinstance(value, (list, tuple)) and len(value) == 3 and all(isinstance(v, (list, tuple)) for v in value):
        return list(value)
    return [value]*3


def sample(rng, ranges):
    """One Conditions draw from the config ranges (see module docstring)."""
    values = {}
    def draw(name, low, high):
        if name in LOG_UNIFORM:
            return float(np.exp(rng.uniform(math.log(low), math.log(high))))
        return float(rng.uniform(low, high))

    for name, value in sorted((k, v) for k, v in ranges.items() if k != 'enabled'):
        field_name = CONFIG_NAMES.get(name, name)
        if name in PER_CHANNEL:
            value = tuple(draw(name, low, high) for low, high in _per_channel(value))
        else:
            value = draw(name, *value)
        if name == 'dead_zone_pwm':
            value = value/255
        values[field_name] = value
    return Conditions(**values)
