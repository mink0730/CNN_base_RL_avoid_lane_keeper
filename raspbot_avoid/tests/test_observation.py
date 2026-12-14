"""Observation preprocessing: exact arithmetic, crop bounds, frame stack and golden data."""
import unittest

import numpy as np

from training import export_preprocess_golden as golden
from rlenv.observation import (CROP_LEFT, CROP_RIGHT, CROP_TOP, OBSERVATION_SHAPE, FrameStack, preprocess)
from simulator.raspbot_core import RaspbotSim


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def frame(self):
        return self.rng.integers(0, 256, (540, 960, 3), dtype=np.uint8)

    def test_matches_float_box_mean_rounded_half_up(self):
        frame = self.frame()
        crop = frame[CROP_TOP:, CROP_LEFT:CROP_RIGHT].astype(np.float64)
        mean = crop.reshape(84, 5, 84, 11, 3).mean(axis=(1, 3))
        expected = np.floor(mean+.5).astype(np.uint8)
        out = preprocess(frame)
        self.assertEqual(out.shape, (84, 84, 3))
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(out, expected)
        constant = np.full((540, 960, 3), 77, np.uint8)
        np.testing.assert_array_equal(preprocess(constant), 77)

    def test_crop_bounds(self):
        frame = self.frame()
        base = preprocess(frame)
        outside = frame.copy()
        outside[:CROP_TOP] = 255 - outside[:CROP_TOP]
        outside[:, :CROP_LEFT] = 0
        outside[:, CROP_RIGHT:] = 0
        np.testing.assert_array_equal(preprocess(outside), base)
        inside = frame.copy()
        inside[CROP_TOP, CROP_LEFT] += 128          # first kept pixel feeds output (0, 0)
        self.assertFalse(np.array_equal(preprocess(inside)[0, 0], base[0, 0]))

    def test_rejects_wrong_input(self):
        with self.assertRaises(ValueError):
            preprocess(np.zeros((540, 960, 3), np.float32))
        with self.assertRaises(ValueError):
            preprocess(np.zeros((480, 640, 3), np.uint8))

    def test_frame_stack_reset_order_and_copy(self):
        stack = FrameStack()
        frames = [np.full((84, 84, 3), v, np.uint8) for v in (10, 20, 30, 40)]
        with self.assertRaises(RuntimeError):
            stack.push(frames[0])
        observation = stack.reset(frames[0])
        self.assertEqual(observation.shape, OBSERVATION_SHAPE)
        np.testing.assert_array_equal(observation, 10)          # three copies of the first frame
        stack.push(frames[1])
        observation = stack.push(frames[2])
        np.testing.assert_array_equal(observation[..., 0:3], 10)  # oldest first
        np.testing.assert_array_equal(observation[..., 6:9], 30)
        observation[:] = 0                                        # caller owns a copy
        np.testing.assert_array_equal(stack.observation()[..., 3:6], 20)
        # reset discards everything from the previous episode
        np.testing.assert_array_equal(stack.reset(frames[3]), 40)

    def test_golden_file_matches_python_reference(self):
        self.assertEqual(golden.OUT.read_bytes(), golden.golden_bytes(),
                         'run export_preprocess_golden.py and the C++ golden test after changing observation.py')

    def test_simulated_frame_contains_lane_colors(self):
        with RaspbotSim() as sim:
            sim.reset()
            out = preprocess(sim.render())
        r, g, b = (out[..., i].astype(int) for i in range(3))
        self.assertGreater(np.sum((r > 150) & (g > 150) & (b < 100)), 20)   # yellow line
        self.assertGreater(np.sum((r > 150) & (g > 150) & (b > 150)), 20)   # white line


if __name__ == '__main__':
    unittest.main()
