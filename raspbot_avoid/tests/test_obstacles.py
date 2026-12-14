"""O-1: obstacle pool in the simulator and lane-relative placement."""
import math
import unittest

import mujoco
import numpy as np

from rlenv.obstacle_course import CAR_FRONT_M, CAR_WIDTH_M, ObstacleCourse
from rlenv.track import DIRECTIONS, Track
from simulator.obstacles import Obstacle, ObstaclePool, SLOTS_PER_SHAPE
from simulator.raspbot_core import RaspbotSim
from simulator.sim import START_X, START_Y
from simulator.ultrasonic import Ultrasonic

CFG = dict(count=1, ahead_m=[1.0, 2.5], lateral_offset_m=[-.08, .08], width_m=[.06, .30],
           depth_m=[.05, .20], height_m=[.08, .25], cylinder_probability=.3, yaw_jitter_deg=15.,
           min_pass_gap_m=.22, min_spacing_m=1.2, rgb=[.08, .92])


def ahead(gap, size=(.1, .25, .15), shape='box'):
    """Obstacle whose near face is `gap` ahead of the car front at the default start pose."""
    return Obstacle(shape, START_X+CAR_FRONT_M+gap+size[0]/2, START_Y, 0., size)


class PoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = RaspbotSim()
        cls.pool = ObstaclePool(cls.sim)

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def setUp(self):
        self.pool.clear()
        self.sim.reset()

    def test_no_active_obstacle_renders_and_drives_like_pool_free_scene(self):
        free = RaspbotSim()
        try:
            for sim in (self.sim, free):
                sim.reset()
                sim.set_command(.4, .3)
                sim.step(.6)
            self.assertTrue(np.array_equal(self.sim.data.qpos, free.data.qpos))
            # Identical in a fresh process; after textured obstacle looks (O-6) were drawn in
            # other GL contexts of the same process, a few pixels may differ by 1 DN.
            diff = np.abs(self.sim.render().astype(int)-free.render())
            self.assertLessEqual(int(diff.max()), 1)
            self.assertLess(int((diff.max(-1) > 0).sum()), 50)
        finally:
            free.close()

    def test_placement_survives_reset_and_clear_parks(self):
        self.pool.place([ahead(.3)])
        self.sim.reset()
        self.assertAlmostEqual(self.pool.clearance(), .3, delta=.002)
        self.pool.clear()
        self.assertIsNone(self.pool.clearance())
        self.assertFalse(Ultrasonic(self.sim, seed=0).measure().echo)

    def test_clearance_box_box_regression(self):
        # A state from an O-3 episode where mj_geomDistance(chassis box, obstacle box) returned 0
        # with the boxes about 0.24 m apart (MuJoCo 3.3.7); clearance() must not.
        self.pool.place([Obstacle('box', -1.1689535, 0.5172494, -2.1169708, (.0967900, .2207558, .2113864))])
        self.sim.data.qpos[:7] = [-0.925421, 0.834872, 0.032369, 0.028615, -5.8e-05, 2e-06, 0.99959]
        mujoco.mj_forward(self.sim.model, self.sim.data)
        self.assertAlmostEqual(self.pool.clearance(), .2366, delta=.003)
        x, y = START_X+CAR_FRONT_M+.25, START_Y+.12          # agrees with MuJoCo where it works
        for yaw in (0., .3, -.4):
            self.pool.place([Obstacle('box', x, y, yaw, (.10, .22, .2))])
            self.sim.reset()
            geom, fromto = self.pool.active[0][1], np.zeros(6)
            reference = min(mujoco.mj_geomDistance(self.sim.model, self.sim.data, g, geom, 1., fromto)
                            for g in self.pool.car_geoms)
            self.assertAlmostEqual(self.pool.clearance(), reference, delta=.002)

    def test_resized_shapes_are_seen_by_sonar(self):
        sonar = Ultrasonic(self.sim, seed=0)
        for shape, size in (('box', (.05, .3, .1)), ('box', (.2, .08, .25)), ('cylinder', (.06, .06, .2))):
            self.pool.place([ahead(.5, size, shape)])
            r = sonar.measure()
            self.assertTrue(r.echo, shape)
            self.assertAlmostEqual(r.distance_cm, 50.8, delta=1.)   # sensor face 0.8 cm behind car front

    def test_batched_rays_see_resized_obstacles_like_single_rays(self):
        # mj_multiRay culls with compile-time body bounds; resizing must refresh them.
        sonar = Ultrasonic(self.sim, seed=0)
        rng = np.random.default_rng(0)
        for _ in range(20):
            shape = 'box' if rng.random() < .6 else 'cylinder'
            w = rng.uniform(.04, .35)
            size = (rng.uniform(.03, .3), w, rng.uniform(.05, .3)) if shape == 'box' else (w, w, rng.uniform(.05, .3))
            obstacle = Obstacle(shape, START_X+CAR_FRONT_M+rng.uniform(.1, 1.)+size[0]/2,
                                START_Y+rng.uniform(-.2, .2), rng.uniform(-1, 1) if shape == 'box' else 0., size)
            self.pool.place([obstacle])
            origin, rotation = sonar.pose()
            directions = sonar.local@rotation.T
            batched, _ = sonar._cast(origin, directions)
            single = [mujoco.mj_ray(self.sim.model, self.sim.data, origin, d, None, 1, self.sim.car,
                                    np.zeros(1, np.int32)) for d in directions]
            np.testing.assert_allclose(batched, single, atol=1e-9)

    def test_driving_into_obstacle_collides_and_it_does_not_move(self):
        self.pool.place([ahead(.15)])
        self.sim.reset()
        before = self.sim.data.mocap_pos.copy()
        self.sim.set_command(.4, .4)
        hit = False
        for _ in range(100):
            self.sim.step(.02)
            hit = hit or bool(self.pool.collisions())
        self.assertTrue(hit)
        self.assertTrue(np.array_equal(before, self.sim.data.mocap_pos))
        self.assertLess(self.pool.clearance(), .001)

    def test_slot_limit(self):
        with self.assertRaises(ValueError):
            self.pool.place([ahead(.5+i) for i in range(SLOTS_PER_SHAPE+1)])

    def test_invalid_obstacles_rejected(self):
        with self.assertRaises(ValueError):
            Obstacle('cone', 0, 0, 0, (.1, .1, .1))
        with self.assertRaises(ValueError):
            Obstacle('cylinder', 0, 0, 0, (.1, .2, .1))
        with self.assertRaises(ValueError):
            Obstacle('box', 0, 0, 0, (.1, 0, .1))


class CourseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tracks = {d: Track(d) for d in DIRECTIONS}
        cls.course = ObstacleCourse(CFG, cls.tracks, {d: Track(d, 'inner') for d in DIRECTIONS})
        rng = np.random.default_rng(3)
        cls.samples = []
        for i in range(400):
            track = cls.tracks[DIRECTIONS[i % 2]]
            start = rng.uniform(0, track.length)
            cls.samples.append((track, start, cls.course.sample(rng, track, start)[0]))

    def test_ranges_and_pass_gap(self):
        for track, start, o in self.samples:
            self.assertGreaterEqual(o.pass_gap, CFG['min_pass_gap_m'])
            self.assertGreaterEqual(o.pass_gap, CAR_WIDTH_M)
            self.assertTrue(-.085 <= o.offset <= .085)   # re-measured from the lane lines: mm-level differences on curves
            self.assertTrue(.06 <= o.world.size[1] <= .30)
            self.assertTrue(.08 <= o.world.size[2] <= .25)
            ahead = track.station_delta(start, o.station)
            self.assertTrue(1.0-1e-3 <= ahead <= 2.5+1e-3, ahead)

    def test_obstacles_reach_over_lines_both_ways(self):
        hw = .132
        over_yellow = sum(o.offset+o.half_across > hw for _, _, o in self.samples)
        over_white = sum(o.offset-o.half_across < -hw for _, _, o in self.samples)
        self.assertGreater(over_yellow, 20)
        self.assertGreater(over_white, 20)
        self.assertGreater(sum(o.world.size[1] > .25 for _, _, o in self.samples), 20)  # about a lane wide

    def test_yellow_side_is_toward_inner_lane(self):
        for track, _, o in self.samples[:40]:
            outer = track.metrics(o.world.x, o.world.y)
            inner = self.course.inner_tracks[track.direction].metrics(o.world.x, o.world.y)
            # moving toward yellow (+offset) brings the point closer to the inner lane center
            x, y, _ = track.pose_at(o.station, (1 if track.direction == 'ccw' else -1)*(o.offset+.1))
            self.assertLess(abs(self.course.inner_tracks[track.direction].metrics(x, y)['cte']), abs(inner['cte']))
            self.assertAlmostEqual(abs(outer['cte']), abs(o.offset), delta=.01)

    def test_metrics_gap_and_passed(self):
        track, start, o = self.samples[0]
        m = ObstacleCourse.metrics(track, start, [o])[0]
        self.assertAlmostEqual(m['gap_ahead'], track.station_delta(start, o.station)-o.half_along-CAR_FRONT_M)
        self.assertFalse(m['passed'])
        past = ObstacleCourse.metrics(track, (o.station+o.half_along+.2) % track.length, [o])[0]
        self.assertTrue(past['passed'])

    def test_seeded(self):
        a = self.course.sample(np.random.default_rng(9), self.tracks['cw'], 1.)[0]
        b = self.course.sample(np.random.default_rng(9), self.tracks['cw'], 1.)[0]
        self.assertEqual(a, b)

    def test_impossible_gap_raises(self):
        course = ObstacleCourse(dict(CFG, min_pass_gap_m=.9), self.tracks,
                                {d: Track(d, 'inner') for d in DIRECTIONS})
        with self.assertRaises(RuntimeError):
            course.sample(np.random.default_rng(0), self.tracks['ccw'], 0.)
        with self.assertRaises(ValueError):
            ObstacleCourse(dict(CFG, min_pass_gap_m=.1), self.tracks, {})


if __name__ == '__main__':
    unittest.main()
