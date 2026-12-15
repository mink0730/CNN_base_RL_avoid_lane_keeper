"""O-8 sim-to-real additions found on the real car (2026-12-14/15), drawn per episode.

Only active together with domain randomization (LaneTask.randomize) and the config block
"realism" {"enabled": true, ...}; every factor below has its own probability/range there.

image (applied to the 84x84 frame after preprocessing, before camera noise and HSV)
  glare      ceiling lights reflected by the glossy track mat (the cause of the real curve
             failures). Two kinds, so the bands come in every direction:
             - tube lights: 0-3 virtual tube lights above the course (random position, height,
               direction, length, brightness). Their mirror reflection on the floor is computed
               from the current camera pose and projected into the frame, then drawn as streaks
               stretched toward the bottom of the image (a glossy, slightly rough floor). They
               move with the car like real reflections.
             - image bands: 0-2 straight bands of any angle, width, length and brightness that
               drift slowly across the frame (looks the tube model does not produce).
  blur       defocus (gaussian) and horizontal motion smear proportional to the yaw rate
dynamics
  steer      wheel command = curve(policy action): blend between identity and the measured
             real-car curve (open-loop tests 2026-12-14: the car turns more than the simulator
             at |a| <= 0.3 and less at |a| >= 0.7), per side, times a gain.
sonar
  errors     with probability error_probability a reading is off by error_cm (real: 17 or
             29-46 cm read for 26 cm); with short_probability a reading is replaced by 2-5 cm
             (real glitch readings that pass the car's 2 cm cut).
  clutter    0-2 static objects beside the road (beyond the outer white line or in the
             infield): walls, desk and chair legs. Seen by the camera and the sonar.
"""
import math
from dataclasses import replace

import cv2
import numpy as np

from rlenv.observation import BLOCK_COLS, BLOCK_ROWS, CROP_LEFT, CROP_TOP, OUTPUT_SIZE
from simulator.camera_model import WideLens
from simulator.obstacles import Look, Obstacle
from simulator.vehicle_parameters import CAMERA

# Real car turns like the simulator does with h(a): pairs (a_real, a_sim_equivalent), from the
# fixed-steering tests (left turns; assumed symmetric).
REAL_CURVE = np.array([(0., 0.), (.036, .25), (.199, .30), (.332, .35), (.407, .40), (.485, .45),
                       (.556, .50), (.625, .55), (.698, .60), (.799, .65), (.896, .70), (1., .75)])

DEFAULTS = dict(
    enabled=False,
    tube_count_probabilities=[.25, .35, .25, .15],
    tube_height_m=[2.0, 3.0], tube_length_m=[.4, 1.6], tube_intensity=[30., 160.],
    tube_sigma_px=[1.5, 6.], tube_stretch=[2., 6.], tube_margin_m=1.,
    band_probability=.4, band_count=[1, 2], band_intensity=[25., 140.], band_width_px=[2., 10.],
    band_length_px=[15., 80.], band_drift_px=[0., .6],
    tint=[.9, 1.],
    defocus_probability=.6, defocus_sigma_px=[.2, .9], motion_exposure_s=[0., .03],
    steer_blend=[-.2, 1.2], steer_side_jitter=.2, steer_gain=[.85, 1.15],
    error_probability=[0., .35], error_cm=[-10., 20.], short_probability=[0., .03], short_cm=[2., 5.],
    clutter_probability=.5, clutter_count=[1, 2], clutter_ahead_m=[.3, 4.], clutter_margin_m=[.04, .35],
)


def _u(rng, pair):
    return float(rng.uniform(*pair))


class Realism:
    def __init__(self, task, cfg):
        self.task = task
        self.cfg = dict(DEFAULTS, **(cfg or {}))
        self.enabled = False
        lens = WideLens.from_config(CAMERA)
        self.focal, self.cx, self.cy = lens.focal_px, lens.width/2, lens.height/2
        self.cam = task.sim.model.camera('front').id
        ys, xs = np.mgrid[0:OUTPUT_SIZE, 0:OUTPUT_SIZE]
        self.grid = xs.astype(np.float32), ys.astype(np.float32)
        pts = np.concatenate([t.center.points for t in task.tracks.values()])
        self.bounds = pts.min(0), pts.max(0)

    # ----- episode draw ---------------------------------------------------------------------
    def reset(self, rng, enabled):
        self.enabled = enabled
        self.clutter = []
        if not enabled:
            return
        c = self.cfg
        lo, hi = self.bounds
        n = int(rng.choice(len(c['tube_count_probabilities']), p=c['tube_count_probabilities']))
        self.tubes = []
        for _ in range(n):
            center = rng.uniform(lo-c['tube_margin_m'], hi+c['tube_margin_m'])
            angle, half = rng.uniform(0, math.pi), _u(rng, c['tube_length_m'])/2
            d = half*np.array([math.cos(angle), math.sin(angle)])
            self.tubes.append(dict(a=center-d, b=center+d, z=_u(rng, c['tube_height_m']),
                                   intensity=_u(rng, c['tube_intensity']), sigma=_u(rng, c['tube_sigma_px']),
                                   stretch=_u(rng, c['tube_stretch']), tint=self._tint(rng)))
        self.bands = []
        if rng.random() < c['band_probability']:
            for _ in range(int(rng.integers(c['band_count'][0], c['band_count'][1]+1))):
                theta = rng.uniform(0, math.pi)
                self.bands.append(dict(theta=theta, offset=rng.uniform(-35, 35), along=rng.uniform(-30, 30),
                                       intensity=_u(rng, c['band_intensity']), width=_u(rng, c['band_width_px']),
                                       length=_u(rng, c['band_length_px']),
                                       drift=_u(rng, c['band_drift_px'])*rng.choice([-1., 1.]),
                                       tint=self._tint(rng)))
        self.defocus = _u(rng, c['defocus_sigma_px']) if rng.random() < c['defocus_probability'] else 0.
        self.exposure = _u(rng, c['motion_exposure_s'])
        blend, j = _u(rng, c['steer_blend']), c['steer_side_jitter']
        self.blend = (blend+rng.uniform(-j, j), blend+rng.uniform(-j, j))   # (left turns, right turns)
        self.gain = _u(rng, c['steer_gain'])
        self.error_p, self.short_p = _u(rng, c['error_probability']), _u(rng, c['short_probability'])
        self.sonar_rng = np.random.default_rng(rng.integers(2**63))
        if self.task.use_obstacles and rng.random() < c['clutter_probability']:
            count = int(rng.integers(c['clutter_count'][0], c['clutter_count'][1]+1))
            self.clutter = [self._clutter(rng) for _ in range(count)]

    def _tint(self, rng):
        return np.array([1., _u(rng, self.cfg['tint']), _u(rng, self.cfg['tint'])], np.float32)

    def _clutter(self, rng):
        """One object beside the road at a random station ahead of the start."""
        task, c = self.task, self.cfg
        track = task.track
        side = 1. if track.direction == 'ccw' else -1.          # + = toward the infield
        station = (task.start_station+_u(rng, c['clutter_ahead_m'])) % track.length
        x, y, yaw = track.pose_at(station)
        kind = rng.choice(['wall', 'box', 'leg'], p=[.3, .35, .35])
        if kind == 'leg':
            d = rng.uniform(.025, .07)
            shape, size, yaw_o = 'cylinder', (d, d, rng.uniform(.3, .75)), 0.
        else:
            length = rng.uniform(.3, 1.2) if kind == 'wall' else rng.uniform(.06, .35)
            width = rng.uniform(.02, .08) if kind == 'wall' else rng.uniform(.06, .35)
            shape, size = 'box', (length, width, rng.uniform(.1, .6))
            yaw_o = yaw+(0. if kind == 'wall' else rng.uniform(-.8, .8))
        half_across = size[1]/2
        margin = _u(rng, c['clutter_margin_m'])
        if rng.random() < .6:      # beyond the outer white line
            m = track.metrics(x, y, yaw)
            edge = m['right_margin'] if side > 0 else m['left_margin']
            lateral = -side*(edge+margin+half_across)
        else:                      # in the infield, beyond the inner white line
            inner = task.inner_tracks[track.direction].metrics(x, y, yaw)
            edge = inner['left_margin'] if side > 0 else inner['right_margin']
            lateral = side*(edge+margin+half_across)
        ox, oy, _ = track.pose_at(station, lateral)
        rgba, look = task.course.colors(rng) if hasattr(task, 'course') else ((.3, .3, .3, 1.), Look())
        return Obstacle(shape, float(ox), float(oy), float(yaw_o), tuple(float(v) for v in size), rgba, look=look)

    # ----- per step -------------------------------------------------------------------------
    def steer(self, a):
        if not self.enabled:
            return a
        mag = min(abs(a), 1.)
        # t = 1: the simulator turns like the real car does with command a (a_sim = h(a_real))
        sim_equiv = float(np.interp(mag, REAL_CURVE[:, 0], REAL_CURVE[:, 1]))
        t = self.blend[0] if a >= 0 else self.blend[1]
        out = (1-t)*mag+t*sim_equiv
        return math.copysign(min(1., max(0., self.gain*out)), a)

    def sonar(self, reading):
        if not self.enabled:
            return reading
        r = self.sonar_rng
        if r.random() < self.short_p:
            return replace(reading, distance_cm=_u(r, self.cfg['short_cm']), outlier='short')
        if reading.distance_cm is not None and r.random() < self.error_p:
            return replace(reading, distance_cm=max(2., reading.distance_cm+_u(r, self.cfg['error_cm'])),
                           outlier='error')
        return reading

    def frame(self, small):
        """84x84 RGB uint8 -> with glare and blur (before camera noise)."""
        if not self.enabled or not (self.tubes or self.bands or self.defocus or self.exposure):
            return small
        img = small.astype(np.float32)
        add = np.zeros((OUTPUT_SIZE, OUTPUT_SIZE, 3), np.float32)
        for tube in self.tubes:
            self._draw_tube(add, tube)
        for band in self.bands:
            self._draw_band(add, band)
            band['offset'] += band['drift']
            if abs(band['offset']) > 50:
                band['drift'] = -band['drift']
        img += add
        if self.defocus > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.defocus)
        if self.exposure > 0:
            yaw_rate = self.task.sim.velocity()[2]
            smear = abs(yaw_rate)*self.exposure*OUTPUT_SIZE/1.75    # ~48 px per rad
            if smear >= .5:
                k = int(math.ceil(smear))
                kernel = np.ones((1, k), np.float32)/k
                img = cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REPLICATE)
        return np.clip(img+.5, 0, 255).astype(np.uint8)

    def _project(self, points):
        """World points (N, 3) -> 84x84 frame coordinates (x, y) and a valid mask (pinhole)."""
        data = self.task.sim.data
        pos, mat = data.cam_xpos[self.cam], data.cam_xmat[self.cam].reshape(3, 3)
        local = (points-pos)@mat                    # camera frame: x right, y up, -z forward
        z = -local[:, 2]
        ok = z > .02
        z = np.where(ok, z, 1.)
        u = self.cx+self.focal*local[:, 0]/z
        v = self.cy-self.focal*local[:, 1]/z
        return np.stack([(u-CROP_LEFT)/BLOCK_COLS, (v-CROP_TOP)/BLOCK_ROWS], 1), ok

    def _draw_tube(self, add, tube):
        data = self.task.sim.data
        cam = data.cam_xpos[self.cam]
        h = max(float(cam[2]), 1e-3)
        s = np.linspace(0, 1, 9)[:, None]
        lights = tube['a']+s*(tube['b']-tube['a'])                 # (9, 2) along the tube
        # mirror image of the light below the floor: the reflection point lies on the segment
        # camera -> mirror image where it crosses z = 0, at fraction h/(h + z_light)
        t = h/(h+tube['z'])
        floor = np.column_stack([cam[0]+(lights[:, 0]-cam[0])*t, cam[1]+(lights[:, 1]-cam[1])*t, np.zeros(len(s))])
        xy, ok = self._project(floor)
        gx, gy = self.grid
        sx, sy = tube['sigma'], tube['sigma']*tube['stretch']
        strength = np.zeros_like(gx)
        for (px, py), good in zip(xy, ok):
            if not good or not (-3*sx-20 < px < OUTPUT_SIZE+3*sx+20 and -sy*3 < py < OUTPUT_SIZE+sy*3):
                continue
            strength = np.maximum(strength, np.exp(-.5*(((gx-px)/sx)**2+((gy-py)/sy)**2)))
        add += tube['intensity']*strength[..., None]*tube['tint']

    def _draw_band(self, add, band):
        gx, gy = self.grid
        c, s = math.cos(band['theta']), math.sin(band['theta'])
        x, y = gx-OUTPUT_SIZE/2, gy-OUTPUT_SIZE/2
        across = -s*x+c*y-band['offset']
        along = c*x+s*y-band['along']
        strength = np.exp(-.5*(across/band['width'])**2)*np.exp(-.5*(along/band['length'])**2)
        add += band['intensity']*strength[..., None]*band['tint']
