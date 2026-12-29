"""Lane geometry and ground-truth metric checks for both driving directions."""
import math
import unittest
from pathlib import Path

import cv2
import numpy as np

from simulator import scene
from rlenv.track import LINES_PX, Track, wrap

COURSE = Path(__file__).resolve().parents[1]/'assets/course.png'


def to_pixels(points):
    return np.column_stack((points[:, 0]/scene.ART_SCALE[0]+scene.OUTER_CENTER_PX[0],
                            scene.OUTER_CENTER_PX[1]-points[:, 1]/scene.ART_SCALE[1]))


class TrackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tracks = {d: Track(d) for d in ('ccw', 'cw')}

    def test_line_models_lie_on_painted_lines(self):
        image = cv2.imread(str(COURSE))
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        masks = dict(white=image.min(axis=2) > 150,
                     yellow=(hsv[..., 0] > 15) & (hsv[..., 0] < 40) & (hsv[..., 1] > 100))
        for name, line in self.tracks['ccw'].lines.items():
            mask = masks['yellow' if name == 'yellow' else 'white']
            # Painted lines are about 6 px wide: a 3x3 neighbourhood must touch paint.
            near = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            px = np.rint(to_pixels(line)).astype(int)
            hit = near[px[:, 1], px[:, 0]].mean()
            # The yellow line is dashed on one side and white stop lines cross the lanes.
            self.assertGreater(hit, .9 if name == 'yellow' else .97, name)

    def test_both_directions_use_the_outer_lane_by_default(self):
        ccw, cw = self.tracks['ccw'], self.tracks['cw']
        self.assertEqual((ccw.lane, ccw.left_line_name, ccw.right_line_name), ('outer', 'yellow', 'outer_white'))
        self.assertEqual((cw.lane, cw.left_line_name, cw.right_line_name), ('outer', 'outer_white', 'yellow'))
        np.testing.assert_allclose(cw.center.points, ccw.center.points[::-1])
        self.assertAlmostEqual(cw.length, ccw.length, places=9)
        inner = Track('cw', 'inner')        # still available, not used by the real car
        self.assertEqual((inner.left_line_name, inner.right_line_name), ('yellow', 'inner_white'))
        with self.assertRaises(ValueError):
            Track('up')

    def test_curve_direction_radius_and_total_turn(self):
        for direction, sign, radius in (('ccw', 1, .428), ('cw', -1, .428)):
            t = self.tracks[direction]
            curved = t.curvature[np.abs(t.curvature) > .5]
            self.assertTrue(np.all(np.sign(curved) == sign), direction)
            self.assertAlmostEqual(1/np.abs(t.curvature).max(), radius, delta=.005)
            arc = .5*(t.center.lengths+np.roll(t.center.lengths, -1))
            self.assertAlmostEqual(np.sum(t.curvature*arc), sign*2*math.pi, places=6)

    def test_lane_center_is_midway_between_boundaries(self):
        for t in self.tracks.values():
            for station in np.linspace(0, t.length, 300, endpoint=False):
                m = t.metrics(*t.pose_at(station))
                self.assertLess(abs(m['cte']), .004)
                self.assertGreater(m['half_width'], .125)
                self.assertLess(m['half_width'], .16)

    def test_signed_cte_margins_and_heading_error(self):
        for t in self.tracks.values():
            for station in np.linspace(0, t.length, 37, endpoint=False):
                base = t.metrics(*t.pose_at(station))['cte']
                for lateral in (-.1, -.05, .05, .1):
                    for heading in (-.4, 0., .4):
                        m = t.metrics(*t.pose_at(station, lateral, heading))
                        # Lateral steps are exact on straights; widening corners scale them slightly.
                        self.assertAlmostEqual(m['cte']-base, lateral, delta=.012)
                        self.assertAlmostEqual(m['heading_error'], heading, delta=5e-3)  # 0.3 deg
                        self.assertAlmostEqual(m['left_margin']+m['right_margin'], 2*m['half_width'], places=9)
            # The chassis center exactly on a boundary line has zero margin to it.
            for line, key in ((t.left, 'left_margin'), (t.right, 'right_margin')):
                x, y = line.points[len(line.points)//3]
                self.assertAlmostEqual(t.metrics(x, y)[key], 0, delta=1e-6)

    def test_start_pose_and_station_direction(self):
        t = self.tracks['ccw']
        m = t.metrics(scene.START_X, scene.START_Y, 0.)
        self.assertLess(abs(m['cte']), .005)
        self.assertLess(abs(m['heading_error']), .01)
        # The same lane driven clockwise faces the other way.
        x, y, yaw = self.tracks['cw'].pose_at(1.)
        self.assertAlmostEqual(abs(self.tracks['ccw'].metrics(x, y, yaw)['heading_error']), math.pi, delta=.05)

    def test_progress_accumulates_one_lap_across_the_seam(self):
        for t in self.tracks.values():
            stations = [t.metrics(*t.pose_at(s))['station'] for s in np.arange(0, t.length+1e-9, .05)]
            progress = sum(t.station_delta(a, b) for a, b in zip(stations, stations[1:]))
            self.assertAlmostEqual(progress, t.length, delta=.06)
            self.assertAlmostEqual(t.station_delta(t.length-.01, .02), .03, places=9)
            self.assertAlmostEqual(t.station_delta(.02, t.length-.01), -.03, places=9)

    def test_wrap(self):
        self.assertAlmostEqual(wrap(3*math.pi/2), -math.pi/2)
        self.assertEqual(set(LINES_PX), {'outer_white', 'yellow', 'inner_white'})


if __name__ == '__main__':
    unittest.main()
