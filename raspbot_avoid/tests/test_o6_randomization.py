"""O-6: model-car obstacles, obstacle looks, ultrasonic randomization and outliers."""
import math
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from rlenv import sonar_rand
from rlenv.lane_env import CONFIG, LaneTask, load_config
from rlenv.obstacle_course import (CAR_FRONT_M, DEFAULTS, ROAD_COLORS, ObstacleCourse, car_extent,
                                   car_parts)
from rlenv.track import DIRECTIONS, Track
from simulator.obstacles import LOOKS, Look, Obstacle, ObstaclePool, SLOTS
from simulator.raspbot_core import RaspbotSim
from simulator.sim import START_X, START_Y
from simulator.ultrasonic import Ultrasonic
from simulator.vehicle_parameters import ULTRASONIC, VEHICLE

AVOID = Path(CONFIG).parent/'avoid_env.json'
GRAY = lambda rng: ((.5, .5, .5, 1.), Look())


def car_ahead(gap, scale=1., yaw=0., seed=0):
    """Model car on the start straight, its rear `gap` m ahead of our car front (rear =
    bounding-box half length)."""
    parts = car_parts(np.random.default_rng(seed), scale, 0., GRAY)
    size = car_extent(parts)
    return Obstacle('car', START_X+CAR_FRONT_M+gap+size[0]/2, START_Y, yaw, size, (.5, .5, .5, 1.), parts=parts)


class CarObstacleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = RaspbotSim()
        cls.pool = ObstaclePool(cls.sim)

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def setUp(self):
        self.pool.clear()
        self.sim.reset(settle_s=.3)

    def test_car_needs_parts_and_plain_shapes_none(self):
        parts = car_parts(np.random.default_rng(0), 1., 0., GRAY)
        with self.assertRaises(ValueError):
            Obstacle('car', 0, 0, 0, (.2, .16, .13))
        with self.assertRaises(ValueError):
            Obstacle('box', 0, 0, 0, (.2, .16, .13), parts=parts)

    def test_parts_follow_our_car_dimensions(self):
        for scale in (1., 1.2):
            parts = car_parts(np.random.default_rng(1), scale, 0., GRAY)
            wheels = [p for p in parts if p.shape == 'wheel']
            self.assertEqual((len(wheels), len(parts)), (4, 9))
            self.assertAlmostEqual(wheels[0].size[0]/2, VEHICLE['wheel_radius_m']*scale)
            self.assertAlmostEqual(2*abs(wheels[0].pos[0]), VEHICLE['wheelbase_m']*scale)
            self.assertAlmostEqual(2*abs(wheels[0].pos[1]), VEHICLE['track_width_m']*scale)
            length, width, height = car_extent(parts)
            self.assertTrue(.20*scale <= length <= .21*scale and .155*scale <= width <= .165*scale, (length, width))
            self.assertTrue(.12*scale <= height <= .15*scale)
            chassis = parts[4]
            # the chassis spans the sonar height (4 cm) at scale 1
            low, high = chassis.pos[2]-chassis.size[2]/2, chassis.pos[2]+chassis.size[2]/2
            if scale == 1.:
                self.assertTrue(low < .04 < high)

    def test_part_jitter_is_bounded(self):
        base = car_parts(np.random.default_rng(2), 1., 0., GRAY)
        jittered = car_parts(np.random.default_rng(2), 1., .05, GRAY)
        for a, b in zip(base, jittered):
            ratio = np.array(b.size)/np.array(a.size)      # chassis height = jittered top - bottom
            self.assertTrue(np.all((ratio > .85) & (ratio < 1.15)), ratio)

    def test_pool_places_every_part_with_lying_wheels(self):
        self.pool.place([car_ahead(.5, yaw=.4)])
        self.assertEqual(len(self.pool.active), 9)
        m, d = self.sim.model, self.sim.data
        for obstacle, geom in self.pool.active:
            self.assertEqual(obstacle.shape, 'car')
            if m.geom_type[geom] == 5:                         # cylinder: axis across the car
                axis = d.geom_xmat[geom].reshape(3, 3)[:, 2]
                self.assertAlmostEqual(abs(axis@[-math.sin(.4), math.cos(.4), 0.]), 1., places=6)
                self.assertAlmostEqual(d.geom_xpos[geom][2], m.geom_size[geom][0], delta=.001)  # on the floor

    def test_slot_limits(self):
        self.pool.place([car_ahead(.5+i) for i in range(3)])
        self.assertEqual(len(self.pool.active), 27)
        with self.assertRaises(ValueError):
            self.pool.place([car_ahead(.5+i) for i in range(4)])
        self.assertLessEqual(3*5, SLOTS['box'])

    def test_clearance_and_collision(self):
        self.pool.place([car_ahead(.3)])
        far = self.pool.clearance()
        self.assertTrue(.3 <= far <= .33, far)
        self.sim.set_command(.6, .6) if hasattr(self.sim, 'set_command') else None
        hit = False
        for _ in range(1500):
            self.sim.step()
            if self.pool.collisions():
                hit = True
                break
        self.assertTrue(hit)
        self.assertLess(self.pool.clearance(), .005)

    def test_sonar_sees_car_ahead(self):
        self.pool.place([car_ahead(.5)])
        names = {self.sim.model.geom(g).name for _, g in self.pool.active}
        sonar = Ultrasonic(self.sim, dict(ULTRASONIC, pulse_jitter_us_assumed=0.), seed=0)
        r = sonar.measure()
        self.assertTrue(r.echo)
        self.assertIn(r.geom, names)
        mount = ULTRASONIC['position_body_m_assumed'][0]
        self.assertTrue(.5+CAR_FRONT_M-mount-.01 < r.true_distance_m < .5+CAR_FRONT_M-mount+.05, r.true_distance_m)


class LookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = RaspbotSim()
        cls.pool = ObstaclePool(cls.sim)

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def place(self, look):
        box = Obstacle('box', START_X+.45, START_Y, .3, (.1, .2, .15), (.9, .5, .2, 1.), look=look)
        self.pool.place([box])
        self.sim.reset(settle_s=.05)
        return self.sim.render()

    def test_plain_look_renders_like_a_geom_without_material(self):
        a = self.place(Look())
        self.sim.model.geom_matid[self.pool.active[0][1]] = -1
        b = self.sim.render()
        # identical in a fresh renderer; after textured looks the GL state leaves at most 1 DN
        self.assertLessEqual(int(np.abs(a.astype(int)-b).max()), 1)

    def test_every_texture_changes_the_image(self):
        plain = self.place(Look())
        for texture in LOOKS[1:]:
            image = self.place(Look(texture))
            self.assertGreater(np.abs(image.astype(int)-plain).mean(), .5, texture)

    def test_specular_is_per_slot_material(self):
        self.place(Look('checker', .8, .3))
        geom = self.pool.active[0][1]
        mat = self.sim.model.geom_matid[geom]
        self.assertAlmostEqual(float(self.sim.model.mat_specular[mat]), .8, places=6)
        self.assertEqual(self.sim.model.material(mat).name, f'{self.sim.model.geom(geom).name}_checker')

    def test_look_validation(self):
        with self.assertRaises(ValueError):
            Look('stripes')
        with self.assertRaises(ValueError):
            Look('plain', 1.5)


class CourseTests(unittest.TestCase):
    def course(self, **cfg):
        tracks = {d: Track(d) for d in DIRECTIONS}
        inner = {d: Track(d, 'inner') for d in DIRECTIONS}
        return ObstacleCourse(dict(DEFAULTS, **cfg), tracks, inner), tracks

    def test_cars_respect_pass_gap_and_face_both_ways(self):
        course, tracks = self.course(car_probability=1.)
        rng = np.random.default_rng(0)
        reverse = 0
        for i in range(200):
            track = tracks[DIRECTIONS[i % 2]]
            o, = course.sample(rng, track, rng.uniform(0, track.length))
            self.assertEqual(o.world.shape, 'car')
            self.assertGreaterEqual(o.pass_gap, DEFAULTS['min_pass_gap_m'])
            m = track.metrics(o.world.x, o.world.y, o.world.yaw)
            reverse += abs(m['heading_error']) > math.pi/2
            self.assertTrue(.20*.95 <= o.world.size[0] <= .21*1.2*1.05, o.world.size)
        self.assertTrue(70 < reverse < 130, reverse)

    def test_car_probability_mix(self):
        course, tracks = self.course(car_probability=.5)
        rng = np.random.default_rng(1)
        shapes = Counter(course.sample(rng, tracks['ccw'], 1.)[0].world.shape for _ in range(300))
        self.assertTrue(120 < shapes['car'] < 180, shapes)

    def test_defaults_keep_the_o3_draws(self):
        """Without car_probability/appearance the course draws exactly as before O-6."""
        course, tracks = self.course()
        o, = course.sample(np.random.default_rng(5), tracks['ccw'], 1.)
        self.assertEqual(o.world.look, Look())
        self.assertIn(o.world.shape, ('box', 'cylinder'))

    def test_appearance_road_colors_and_textures(self):
        course, _ = self.course(appearance=dict(like_color_probability=.3, texture_probability=.5))
        rng = np.random.default_rng(2)
        like = textured = 0
        for _ in range(1000):
            rgba, look = course.colors(rng)
            near = min(np.abs(np.array(rgba[:3])-c).max() for c in ROAD_COLORS)
            like += near <= .06+1e-9
            textured += look.texture != 'plain'
            self.assertTrue(0 <= look.specular <= .8 and .1 <= look.shininess <= .9)
        self.assertTrue(260 < like < 360, like)
        self.assertTrue(440 < textured < 560, textured)

    def test_appearance_validation(self):
        with self.assertRaises(ValueError):
            self.course(appearance=dict(texture_probability=2.))
        with self.assertRaises(ValueError):
            self.course(car_probability=-.1)


class UltrasonicRandomizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = RaspbotSim()
        cls.pool = ObstaclePool(cls.sim)
        cls.sim.reset(settle_s=.3)
        box = Obstacle('box', START_X+CAR_FRONT_M+.5+.05, START_Y, 0., (.1, .25, .15))
        cls.pool.place([box])

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def sonar(self, **overrides):
        s = Ultrasonic(self.sim, dict(ULTRASONIC, pulse_jitter_us_assumed=0.), seed=0)
        s.configure(**overrides)
        return s

    def test_configure_recomputes_and_rejects_unknown_keys(self):
        s = self.sonar(beam_half_angle_deg_assumed=20.)
        cone = max(math.degrees(math.acos(min(1., d[2]))) for d in s.local)
        self.assertAlmostEqual(cone, 20., places=6)
        s.configure()
        self.assertEqual(s.config['beam_half_angle_deg_assumed'], ULTRASONIC['beam_half_angle_deg_assumed'])
        with self.assertRaises(ValueError):
            s.configure(beam_angle=3.)
        with self.assertRaises(ValueError):
            s.configure(miss_probability=.8, ghost_probability=.3)

    def test_temperature_biases_the_reading(self):
        cold = self.sonar(air_temperature_c=5.).measure().distance_cm
        warm = self.sonar(air_temperature_c=35.).measure().distance_cm
        nominal = self.sonar().measure().distance_cm
        self.assertGreater(cold, nominal)          # slower sound -> longer pulse -> reads farther
        self.assertLess(warm, nominal)
        self.assertAlmostEqual(cold/warm, (331.3+.606*35)/(331.3+.606*5), places=3)

    def test_miss_and_ghost_outliers(self):
        r = self.sonar(miss_probability=1.).measure()
        self.assertEqual((r.outlier, r.echo, r.geom), ('miss', False, None))
        distances = []
        s = self.sonar(ghost_probability=1.)
        for _ in range(400):
            r = s.measure()
            self.assertEqual((r.outlier, r.echo, r.true_distance_m), ('ghost', True, None))
            distances.append(r.distance_cm)
        distances = np.array(distances)
        self.assertTrue(distances.min() >= 1.5 and distances.max() <= 410)
        self.assertTrue(150 < np.sum(distances < 100) < 250)

    def test_outlier_rate(self):
        s = self.sonar(miss_probability=.05, ghost_probability=.01)
        kinds = Counter(s.measure().outlier for _ in range(4000))
        self.assertTrue(140 < kinds['miss'] < 260 and 20 < kinds['ghost'] < 65, kinds)

    def test_no_outlier_draw_keeps_the_nominal_random_stream(self):
        a = Ultrasonic(self.sim, seed=3)
        b = Ultrasonic(self.sim, seed=3)
        b.configure(miss_probability=0., ghost_probability=0.)
        self.assertEqual([a.measure().pulse_us for _ in range(5)], [b.measure().pulse_us for _ in range(5)])

    def test_mount_offsets_move_the_beam(self):
        s = self.sonar()
        origin, rotation = s.pose()
        s.set_mount(dx=.003, dz=-.005, yaw_deg=3., pitch_deg=3.)
        moved, turned = s.pose()
        np.testing.assert_allclose(moved-origin, [.003, 0., -.005], atol=1e-4)
        axis = turned[:, 2]
        self.assertAlmostEqual(math.degrees(math.asin(-axis[2])), 3., delta=.3)   # tilted down
        self.assertAlmostEqual(math.degrees(math.atan2(axis[1], axis[0])), 3., delta=.3)
        s.set_mount()
        back, rot = s.pose()
        np.testing.assert_allclose(back, origin, atol=1e-9)
        np.testing.assert_allclose(rot, rotation, atol=1e-9)

    def test_extreme_conditions_still_see_a_box_ahead_and_not_the_floor(self):
        for c in ((10., 30., 3.), (20., 60., 3.), (20., 60., -3.)):
            s = self.sonar(beam_half_angle_deg_assumed=c[0], max_incidence_deg_assumed=c[1])
            s.set_mount(pitch_deg=c[2])
            r = s.measure()
            self.assertTrue(r.echo and r.geom.startswith('obstacle_box'), (c, r))
            s.set_mount()


class SonarConditionTests(unittest.TestCase):
    RANGES = load_config(AVOID)['sonar_randomization']

    def test_sample_within_ranges_and_seeded(self):
        a = sonar_rand.sample(np.random.default_rng(4), self.RANGES)
        b = sonar_rand.sample(np.random.default_rng(4), self.RANGES)
        self.assertEqual(a, b)
        for key, (low, high) in ((k, v) for k, v in self.RANGES.items() if k != 'enabled'):
            self.assertTrue(low <= getattr(a, key) <= high, key)

    def test_nominal_conditions_match_vehicle_json(self):
        n = sonar_rand.SonarConditions()
        self.assertEqual(n.beam_half_angle_deg, ULTRASONIC['beam_half_angle_deg_assumed'])
        self.assertEqual((n.miss_probability, n.ghost_probability, n.mount_pitch_deg), (0., 0., 0.))

    def test_validation(self):
        for bad in (dict(beam_half_angle_deg=[20., 10.]), dict(miss_probability=[0., 1.5]), dict(wind=[0, 1])):
            with self.assertRaises(ValueError):
                sonar_rand.validate_ranges(bad)

    def test_env_draws_per_episode_and_restores_nominal(self):
        task = LaneTask(AVOID)
        try:
            task.reset(seed=1)
            drawn = task.sonar_conditions
            self.assertNotEqual(drawn, sonar_rand.SonarConditions())
            self.assertEqual(task.sonar.config['beam_half_angle_deg_assumed'], drawn.beam_half_angle_deg)
            task.reset(seed=1)
            self.assertEqual(task.sonar_conditions, drawn)
            task.reset(seed=2, options=dict(sonar_conditions=sonar_rand.SonarConditions()))
            self.assertEqual(task.sonar.config, dict(task.sonar.base_config, miss_probability=0., ghost_probability=0.))
        finally:
            task.close()

    def test_switched_off_leaves_the_sensor_nominal(self):
        cfg = load_config(AVOID)
        cfg['sonar_randomization']['enabled'] = False
        task = LaneTask(cfg)
        try:
            task.reset(seed=1)
            self.assertEqual(task.sonar_conditions, sonar_rand.SonarConditions())
            self.assertEqual(task.sonar.config['miss_probability'], 0.)
        finally:
            task.close()


if __name__ == '__main__':
    unittest.main()
