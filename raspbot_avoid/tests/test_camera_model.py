"""Wide-lens distortion and NoIR color model."""
import math
import unittest

import numpy as np

from simulator.camera_model import NoirColor, WideLens
from simulator.vehicle_parameters import CAMERA


class LensTests(unittest.TestCase):
    def test_published_field_of_view(self):
        lens = WideLens.from_config(CAMERA)
        horizontal, vertical, diagonal = lens.fov_deg()
        self.assertAlmostEqual(horizontal, 102, delta=.5)   # datasheet 102
        self.assertAlmostEqual(vertical, 67, delta=1)       # datasheet 67
        self.assertGreater(diagonal, horizontal)
        full = WideLens.from_config(CAMERA, 2304, 1296)     # same lens at the sensor mode
        np.testing.assert_allclose(full.fov_deg(), lens.fov_deg(), atol=.1)

    def test_undistort_inverts_distort_and_render_covers_image(self):
        lens = WideLens.from_config(CAMERA)
        ru = np.linspace(0, 1.6, 50)
        np.testing.assert_allclose(lens.undistort(lens.distort(ru)), ru, atol=1e-12)
        self.assertTrue(np.all(np.diff(lens.distort(ru)) > 0))
        for table, size in ((lens.map_x, lens.render_width), (lens.map_y, lens.render_height)):
            self.assertGreaterEqual(table.min(), 0)
            self.assertLessEqual(table.max(), size-1)
        render_focal = lens.render_height/2/math.tan(math.radians(lens.render_fovy/2))
        self.assertGreaterEqual(render_focal, lens.focal_px)  # never upsamples the center

    def test_barrel_distortion_bends_straight_lines_inward(self):
        lens = WideLens.from_config(CAMERA)
        pinhole = np.zeros((lens.render_height, lens.render_width, 3), np.uint8)
        row = lens.render_height//2 - lens.render_height//3
        pinhole[row-1:row+2] = 255                       # horizontal line above center
        out = lens.apply(pinhole)[..., 0]
        center_row = np.argmax(out[:, lens.width//2])
        edge_row = np.argmax(out[:, 5])
        self.assertGreater(edge_row, center_row)         # line bows toward the center at the edges


class NoirTests(unittest.TestCase):
    def test_black_and_white_anchors(self):
        color = NoirColor()
        out = color.apply(np.array([[[0, 0, 0], [244, 244, 244]]], np.uint8))
        np.testing.assert_array_equal(out[0, 0], (50, 25, 31))
        self.assertTrue(out[0, 1, 0] > out[0, 1, 1] < out[0, 1, 2])   # magenta-white


if __name__ == '__main__':
    unittest.main()
