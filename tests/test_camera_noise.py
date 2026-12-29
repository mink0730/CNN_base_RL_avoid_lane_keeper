"""Sensor-noise behavior (no renderer)."""
import unittest

import numpy as np

from simulator.camera_noise import CameraNoise


class CameraNoiseTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((240, 320, 3), 128, dtype=np.uint8)

    def test_noise_statistics_and_low_light(self):
        bright = CameraNoise(strength=1, seed=12).apply(self.gray, 1).astype(float)-128
        dark = CameraNoise(strength=1, seed=12).apply(self.gray, 0).astype(float)-128
        self.assertLess(abs(bright.mean()), .05)
        self.assertTrue(2.8 < bright.std() < 3.1)
        self.assertTrue(1.9 < dark.std()/bright.std() < 2.1)
        low = CameraNoise(strength=1, seed=12).apply(np.full_like(self.gray, 32)).astype(float)-32
        self.assertLess(low.std(), bright.std())

    def test_seed_repeats_sequence_but_frames_change(self):
        first, second = CameraNoise(seed=8), CameraNoise(seed=8)
        frame = first.apply(self.gray)
        np.testing.assert_array_equal(frame, second.apply(self.gray))
        next_frame = first.apply(self.gray)
        self.assertFalse(np.array_equal(frame, next_frame))
        np.testing.assert_array_equal(next_frame, second.apply(self.gray))

    def test_output_bounds_and_input_unchanged(self):
        image = np.array([[[0, 128, 255]]]*4096, dtype=np.uint8)
        original = image.copy()
        result = CameraNoise(3, seed=5).apply(image, 0)
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(int(result.min()), 0)
        self.assertEqual(int(result.max()), 255)
        np.testing.assert_array_equal(image, original)

    def test_invalid_settings(self):
        for strength in (-1, 3.1, float('nan'), float('inf')):
            with self.subTest(strength=strength), self.assertRaises(ValueError):
                CameraNoise(strength)
        with self.assertRaises(ValueError):
            CameraNoise(seed=-1)


if __name__ == '__main__':
    unittest.main()
