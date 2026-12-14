"""Real-camera adapter: NV12 conversion and 2304x1296 -> 960x540 area averaging."""
import unittest

import cv2
import numpy as np

from tools.camera_adapter import CAMERA_HEIGHT, CAMERA_WIDTH, nv12_to_rgb, to_policy_frame
from rlenv.observation import preprocess


class CameraAdapterTests(unittest.TestCase):
    def test_area_average_of_full_frame(self):
        frame = np.full((CAMERA_HEIGHT, CAMERA_WIDTH, 3), 90, np.uint8)
        frame[:, :CAMERA_WIDTH//2] = 30                    # left half dark
        out = to_policy_frame(frame)
        self.assertEqual(out.shape, (540, 960, 3))
        np.testing.assert_array_equal(out[:, :480], 30)
        np.testing.assert_array_equal(out[:, 480:], 90)
        self.assertEqual(preprocess(out).shape, (84, 84, 3))  # feeds stage 2 unchanged

    def test_area_average_preserves_mean(self):
        frame = np.random.default_rng(0).integers(0, 256, (CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
        self.assertAlmostEqual(to_policy_frame(frame).mean(), frame.mean(), delta=.5)

    def test_rejects_other_aspect_ratios(self):
        with self.assertRaises(ValueError):
            to_policy_frame(np.zeros((1080, 1440, 3), np.uint8))

    def test_nv12_round_trip(self):
        rgb = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), np.uint8)
        rgb[..., 0], rgb[..., 1], rgb[..., 2] = 200, 120, 40
        yuv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420)        # planar Y, U, V
        y = yuv[:CAMERA_HEIGHT]
        u = yuv[CAMERA_HEIGHT:CAMERA_HEIGHT+CAMERA_HEIGHT//4].reshape(CAMERA_HEIGHT//2, CAMERA_WIDTH//2)
        v = yuv[CAMERA_HEIGHT+CAMERA_HEIGHT//4:].reshape(CAMERA_HEIGHT//2, CAMERA_WIDTH//2)
        back = nv12_to_rgb(y, np.stack((u, v), axis=2))
        self.assertLess(np.abs(back.astype(int)-rgb).max(), 4)
        with self.assertRaises(ValueError):
            nv12_to_rgb(y, np.zeros((10, 10, 2), np.uint8))


if __name__ == '__main__':
    unittest.main()


class FastNv12PathTests(unittest.TestCase):
    def test_fast_path_matches_reference_within_one_level(self):
        from tools.camera_adapter import nv12_to_policy_frame
        rng = np.random.default_rng(1)
        # smooth scene with sharp line edges, like the track: random blobs + stripes
        base = cv2.resize(rng.integers(0, 256, (54, 96, 3), dtype=np.uint8), (CAMERA_WIDTH, CAMERA_HEIGHT),
                          interpolation=cv2.INTER_CUBIC)
        base[:, 900:960] = 250
        base[700:720] = (240, 200, 30)
        yuv = cv2.cvtColor(base, cv2.COLOR_RGB2YUV_I420)
        h, w = CAMERA_HEIGHT, CAMERA_WIDTH
        y = yuv[:h]
        uv = np.stack((yuv[h:h+h//4].reshape(h//2, w//2), yuv[h+h//4:].reshape(h//2, w//2)), axis=2)
        reference = preprocess(to_policy_frame(nv12_to_rgb(y, uv))).astype(int)
        fast = nv12_to_policy_frame(y, uv).astype(int)
        self.assertLessEqual(np.abs(fast-reference).max(), 1)
