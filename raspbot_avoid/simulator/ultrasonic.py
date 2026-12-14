"""HC-SR04 ultrasonic ranger on the Raspbot front bumper, read the way the real car reads it.

Real car (cnn_RL/1/examples/ultrasonic_min.cpp, QNX):
  1. Trig (BCM GPIO23, pin 16) high for 10 us, then low. The module sends an 8-cycle 40 kHz burst.
  2. Echo (BCM GPIO24, pin 18) stays high for the time the sound takes to reach the first
     reflecting surface and come back. Both edges are timestamped with CLOCK_MONOTONIC; each
     edge is waited for at most 50 ms, otherwise the program reports "echo edge timeout".
  3. distance_cm = pulse_us * 0.0343 / 2, printed as "Distance: %.2f cm". One shot per call.

Simulation (measure()):
  - The beam is a cone (beam_half_angle_deg_assumed) around the x axis of site 'ultrasonic'.
    It is sampled with rays (mj_multiRay); the car itself is excluded.
  - A hit returns an echo only if the surface faces the sensor: incidence angle (between the
    ray and the surface normal) <= max_incidence_deg_assumed. Sound reflects specularly from
    smooth surfaces, so the floor seen at grazing angles and steeply angled walls give no echo.
    Edges and corners (normal not measurable) are treated as scatterers and do echo.
  - The first echo wins: the shortest transmitter -> surface -> receiver path (the two
    transducers are transducer_spacing_m_assumed apart, left = transmitter).
  - Echo pulse = path / speed of sound at air_temperature_c, plus Gaussian timing jitter
    (QNX edge-pulse latency). Below min_range_m the module cannot separate the echo from its
    own burst; the pulse is held at the min-range value (assumed behavior, verify on the car).
  - No echo within max_range_m: Echo stays high for no_echo_pulse_us_assumed (about 38 ms on
    common modules, i.e. about 652 cm). If that exceeds echo_timeout_us the reading is None,
    like the real program's timeout.
  - distance_cm uses the car's formula (0.0343 cm/us), so a temperature other than 20 C
    gives the same bias as on the car.
  - Outliers (O-6, config miss_probability / ghost_probability, default 0): independently per
    measurement, a miss (no echo although a surface would echo: no-echo pulse) or a ghost (an
    echo from nothing at a random distance: half 2-100 cm, half 100-400 cm). Reading.outlier
    names it. The geometry-born misses (sound lost between a car's wheels, grazing faces) come
    from the ray model itself.
  - configure(**overrides) replaces config values (beam, incidence, jitter, temperature, ...)
    and set_mount() offsets the sensor pose on the car; both for per-episode randomization.
  The car is frozen during one measurement (a 1 m echo takes 5.8 ms; at 0.3 m/s the car moves
  1.7 mm), and the 60 ms recommended gap between measurements is left to the caller.
"""
import math
from dataclasses import dataclass

import mujoco
import numpy as np

from simulator.vehicle_parameters import ULTRASONIC

NORMAL_PROBE_M = 1e-3
GHOST_RANGES_M = ((.02, 1.), (1., 4.))   # a ghost echo: either range with equal probability


@dataclass(frozen=True)
class UltrasonicReading:
    distance_cm: float | None      # what ultrasonic_min.cpp computes; None = echo edge timeout
    pulse_us: float                # Echo high time
    echo: bool                     # a surface echo was received (False: no-echo pulse/timeout)
    true_distance_m: float | None  # ground truth, half the transmitter->surface->receiver path
    geom: str | None               # name (or id) of the echoing geom
    duration_s: float              # time one measurement occupies (trigger + echo pulse)
    outlier: str | None = None     # 'miss' / 'ghost' (injected sensor error), else None

    def text(self):
        """The line ultrasonic_min.cpp prints."""
        if self.distance_cm is None:
            return 'echo edge timeout'
        return f'Distance: {self.distance_cm:.2f} cm'


def speed_of_sound_m_s(temperature_c):
    return 331.3+.606*temperature_c


def cone_directions(half_angle_deg, rings=8, per_ring=32):
    """Unit vectors in the sensor frame (beam = +z): the axis plus rings up to the half angle."""
    directions = [(0., 0., 1.)]
    for angle in np.radians(np.linspace(0, half_angle_deg, rings+1)[1:]):
        for phi in np.linspace(0, 2*math.pi, per_ring, endpoint=False):
            directions.append((math.sin(angle)*math.cos(phi), math.sin(angle)*math.sin(phi), math.cos(angle)))
    return np.array(directions)


class Ultrasonic:
    def __init__(self, sim, config=ULTRASONIC, seed=None, rings=8, per_ring=32):
        if config is None:
            raise ValueError('configs/vehicle.json has no "ultrasonic" section')
        self.sim = sim
        self.config = config
        self.model, self.data = sim.model, sim.data
        self.site = self.model.site('ultrasonic').id
        self.car = self.model.body('car').id
        self.rng = np.random.default_rng(seed)
        self.rings, self.per_ring = rings, per_ring
        self.base_config = dict(config)
        self.configure()
        self.site_pos0 = self.model.site_pos[self.site].copy()
        self.site_quat0 = self.model.site_quat[self.site].copy()
        self.flat_normal = {g: n for g in range(self.model.ngeom) if (n := self._flat_normal(g)) is not None}
        m = self.model
        # Solid geoms (not the car, not the floor / flat sheets) whose rays are re-cast exactly.
        self.solid = [g for g in range(m.ngeom) if g not in self.flat_normal
                      and m.body_rootid[m.geom_bodyid[g]] != self.car]

    def configure(self, **overrides):
        """Config = the nominal config (constructor) with these keys replaced; derived values
        (beam directions, speed of sound, incidence limit) are recomputed."""
        unknown = set(overrides)-set(self.base_config)-{'miss_probability', 'ghost_probability'}
        if unknown:
            raise ValueError(f'unknown ultrasonic keys {sorted(unknown)}')
        c = self.config = dict(self.base_config, **overrides)
        for key in ('miss_probability', 'ghost_probability'):
            c.setdefault(key, 0.)
            if not 0 <= c[key] <= 1:
                raise ValueError(f'{key} must be in [0, 1]')
        if c['miss_probability']+c['ghost_probability'] > 1:
            raise ValueError('miss + ghost probability must be at most 1')
        if not 0 < c['beam_half_angle_deg_assumed'] < 90 or not 0 < c['max_incidence_deg_assumed'] <= 90:
            raise ValueError('beam half angle and max incidence must be in (0, 90) deg')
        self.local = cone_directions(c['beam_half_angle_deg_assumed'], self.rings, self.per_ring)
        self.speed_m_per_us = speed_of_sound_m_s(c['air_temperature_c'])*1e-6
        self.cos_max_incidence = math.cos(math.radians(c['max_incidence_deg_assumed']))

    def set_mount(self, dx=0., dz=0., yaw_deg=0., pitch_deg=0.):
        """Sensor pose on the car relative to the nominal mount: forward/up offsets (m), yaw
        (+ = left) and pitch (+ = beam tilted down) in degrees. Only the site moves (the
        visual transducer geoms stay); zeros restore the nominal pose."""
        self.model.site_pos[self.site] = self.site_pos0+(dx, 0., dz)
        yaw = np.array([math.cos(math.radians(yaw_deg)/2), 0., 0., math.sin(math.radians(yaw_deg)/2)])
        pitch = np.array([math.cos(math.radians(pitch_deg)/2), 0., math.sin(math.radians(pitch_deg)/2), 0.])
        turn, quat = np.zeros(4), np.zeros(4)
        mujoco.mju_mulQuat(turn, yaw, pitch)
        mujoco.mju_mulQuat(quat, turn, self.site_quat0)
        self.model.site_quat[self.site] = quat

    def _flat_normal(self, g):
        """Geom-frame normal of a plane or of a mesh whose vertices are all coplanar, else None."""
        m = self.model
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            return np.array([0., 0., 1.])
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            return None
        mesh = m.geom_dataid[g]
        start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
        vertices = m.mesh_vert[start:start+count]
        if count < 3:
            return None
        _, singular, vt = np.linalg.svd(vertices-vertices.mean(0))
        return vt[2] if singular[2] < 1e-9*max(singular[0], 1e-12) else None

    def pose(self):
        """World origin of the transducer face and rotation (columns: site x, y, beam axis)."""
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def _cast(self, origins, directions):
        n = len(directions)
        geom = np.full(n, -1, np.int32)
        dist = np.full(n, -1.)
        if origins.ndim == 1:
            mujoco.mj_multiRay(self.model, self.data, origins, directions.ravel(), None, 1, self.car,
                               geom, dist, n, self.config['max_range_m']*2)
            self._recast_near_solids(origins, directions, dist, geom)
        else:
            for i, (o, d) in enumerate(zip(origins, directions)):
                g = np.zeros(1, np.int32)
                dist[i] = mujoco.mj_ray(self.model, self.data, o, d, None, 1, self.car, g)
                geom[i] = g[0]
        return dist, geom

    def _recast_near_solids(self, origin, directions, dist, geom):
        """mj_multiRay culls geoms with approximate angular bounds (from bounding-box corners)
        and can miss parts of a nearby box, e.g. its bottom edge. Every ray that may touch a
        solid geom's bounding sphere is cast again with the exact mj_ray."""
        m, d = self.model, self.data
        cutoff = self.config['max_range_m']*2
        candidates = set()
        for g in self.solid:
            center = d.geom_xpos[g]-origin
            length = float(np.linalg.norm(center))
            radius = float(m.geom_rbound[g])
            if length-radius > cutoff:
                continue
            if length <= radius:
                return self._recast(origin, directions, dist, geom, range(len(directions)))
            cos_max = math.sqrt(1-(radius/length)**2)
            candidates.update(np.flatnonzero(directions@center/length >= cos_max-1e-9).tolist())
        self._recast(origin, directions, dist, geom, sorted(candidates))

    def _recast(self, origin, directions, dist, geom, indices):
        hit = np.zeros(1, np.int32)
        for i in indices:
            dist[i] = mujoco.mj_ray(self.model, self.data, origin, directions[i], None, 1, self.car, hit)
            geom[i] = hit[0]

    def _echoes(self, origin, direction, point, geom):
        """Specular check: the surface normal must face the ray. Planes, flat meshes and box
        faces use their exact normal; box edges/corners scatter; other shapes are probed with
        two parallel rays."""
        m, d = self.model, self.data
        rotation = d.geom_xmat[geom].reshape(3, 3)
        if geom in self.flat_normal:
            return abs(float(rotation@self.flat_normal[geom]@direction)) >= self.cos_max_incidence
        if m.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
            local = rotation.T@(point-d.geom_xpos[geom])/m.geom_size[geom]
            if np.count_nonzero(np.abs(np.abs(local)-1)*m.geom_size[geom] < 1e-4) != 1:
                return True  # edge or corner
            axis = int(np.argmax(np.abs(local)))
            return abs(float(rotation[:, axis]@direction)) >= self.cos_max_incidence
        u = np.cross(direction, [0., 0., 1.] if abs(direction[2]) < .9 else [1., 0., 0.])
        u /= np.linalg.norm(u)
        v = np.cross(direction, u)
        probes = np.array([origin+NORMAL_PROBE_M*u, origin+NORMAL_PROBE_M*v])
        dist, geoms = self._cast(probes, np.array([direction, direction]))
        if np.any(dist < 0) or np.any(geoms != geom):
            return True  # edge or corner: scatters back
        p1, p2 = probes+dist[:, None]*direction
        normal = np.cross(p1-point, p2-point)
        norm = np.linalg.norm(normal)
        if norm == 0:
            return True
        return abs(float(normal@direction))/norm >= self.cos_max_incidence

    def measure(self):
        c = self.config
        center, rotation = self.pose()
        directions = self.local@rotation.T
        dist, geoms = self._cast(center, directions)
        root = self.model.body_rootid
        half = c['transducer_spacing_m_assumed']/2
        transmitter, receiver = center+half*rotation[:, 1], center-half*rotation[:, 1]
        best = None
        for i in np.argsort(np.where(dist < 0, np.inf, dist)):
            if dist[i] < 0:
                break
            g = int(geoms[i])
            if root[self.model.geom_bodyid[g]] == self.car:
                raise RuntimeError('ultrasonic beam hits the car; move the sensor forward')
            point = center+dist[i]*directions[i]
            path = np.linalg.norm(point-transmitter)+np.linalg.norm(point-receiver)
            if best is not None and path >= best[0]:
                continue
            if self._echoes(center, directions[i], point, g):
                best = (path, g)
        jitter = self.rng.normal(0, c['pulse_jitter_us_assumed']) if c['pulse_jitter_us_assumed'] > 0 else 0.
        outlier = None
        if c['miss_probability']+c['ghost_probability'] > 0:
            u = self.rng.random()
            if u < c['miss_probability']:
                outlier, best = 'miss', None
            elif u < c['miss_probability']+c['ghost_probability']:
                outlier = 'ghost'
                ghost_m = self.rng.uniform(*GHOST_RANGES_M[self.rng.integers(2)])
        if outlier == 'ghost':
            pulse = 2*ghost_m/self.speed_m_per_us+jitter
            echo, true_distance, geom = True, None, None
        elif best is None or best[0]/2 > c['max_range_m']:
            pulse = c['no_echo_pulse_us_assumed']+jitter
            echo, true_distance, geom = False, None, None
        else:
            path, g = best
            pulse = max(path, 2*c['min_range_m'])/self.speed_m_per_us+jitter
            echo, true_distance = True, path/2
            geom = self.model.geom(g).name or str(g)
        pulse = max(pulse, 0.)
        distance = None if pulse > c['echo_timeout_us'] else pulse*c['car_speed_of_sound_cm_per_us']/2
        return UltrasonicReading(distance, float(pulse), echo, true_distance, geom,
                                 (c['trigger_pulse_us']+pulse)*1e-6, outlier)
