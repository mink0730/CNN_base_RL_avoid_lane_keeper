import unittest
import math
import numpy as np
import mujoco
from simulator import sim
from simulator.guided_lap import GuidedLap


class GuidedLapTests(unittest.TestCase):
    def route(self):
        return GuidedLap(sim.track_points(), sim.WHITE_TO_YELLOW/2,
                         np.array([sim.START_X, sim.START_Y]))

    def test_closed_full_lap_and_bounded_progress(self):
        route = self.route()
        start, yaw, _ = route.pose(0)
        end, end_yaw, distance = route.pose(route.duration)
        np.testing.assert_allclose(start, end, atol=1e-12)
        self.assertAlmostEqual(yaw, end_yaw)
        self.assertAlmostEqual(distance, route.length)
        self.assertGreater(route.length, 7)
        self.assertLess(route.length, 7.5)
        self.assertEqual(route.pose(-1)[2], 0)
        self.assertEqual(route.pose(route.duration+10)[2], route.length)

    def test_lane_centre_offset_and_smooth_pose(self):
        route = self.route()
        yellow = sim.track_points()
        np.testing.assert_allclose(np.linalg.norm(route.path-yellow, axis=1), .135, atol=1e-12)
        # Bottom straight must lie between yellow and outer white, facing +x.
        xy, yaw, _ = route.pose(0)
        self.assertAlmostEqual(xy[1], sim.START_Y, delta=.006)
        self.assertAlmostEqual(yaw, 0, delta=.01)
        samples = [route.pose(t) for t in np.arange(0, route.duration, .02)]
        xy = np.array([point[0] for point in samples])
        distances = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        np.testing.assert_allclose(distances, route.speed*.02, atol=.00002)
        angles = np.unwrap([point[1] for point in samples])
        self.assertLess(np.abs(np.diff(angles)).max(), .03)

    def test_direct_pose_has_no_motor_command(self):
        route = self.route()
        model = mujoco.MjModel.from_xml_string(sim.scene())
        data = mujoco.MjData(model)
        for fraction in (0, .25, .5, .75, 1):
            data.ctrl[:] = 1
            time = route.duration*fraction
            route.apply(model, data, time, sim.RADIUS, sim.TRACK)
            mujoco.mj_forward(model, data)
            xy, yaw, _ = route.pose(time)
            np.testing.assert_allclose(data.xpos[model.body('car').id, :2], xy, atol=1e-12)
            np.testing.assert_allclose(data.ctrl, 0)
            self.assertTrue(np.isfinite(data.qpos).all())
            self.assertAlmostEqual(math.atan2(data.xmat[1,3], data.xmat[1,0]), yaw)
        with self.assertRaises(ValueError):
            GuidedLap(sim.track_points(), .135, np.zeros(2), speed=0)


if __name__ == '__main__':
    unittest.main()
