"""Real-camera adapter: viewfinder frame -> 960x540 RGB policy input (stage 1 of observation.py).

Camera: Raspberry Pi Camera Module 3 NoIR Wide (Sony IMX708, wide lens, no IR-cut filter),
viewfinder 2304x1296 NV12 (the 2x2-binned full-sensor 16:9 mode), about 30 FPS.

    NV12 2304x1296  --(BT.601 NV12->RGB, OpenCV COLOR_YUV2RGB_NV12)-->  RGB 2304x1296
                    --(area average to 960x540, OpenCV INTER_AREA; exact factor 2.4)-->  RGB 960x540

The simulator renders 960x540 directly, so this stage exists only on the car and in offline
checks of saved real frames. Unlike stage 2 it does not need to be bit-exact with the
simulator; the QNX build should use the same two OpenCV calls (lane_preview.cpp already
links OpenCV and converts the same NV12 buffers).
"""
import cv2
import numpy as np

from rlenv.observation import CROP_LEFT, CROP_RIGHT, CROP_TOP, INPUT_HEIGHT, INPUT_WIDTH, preprocess_crop

CAMERA_WIDTH, CAMERA_HEIGHT = 2304, 1296


def nv12_to_rgb(y_plane, uv_plane):
    """Y (H x W) and interleaved UV (H/2 x W/2 x 2) uint8 planes -> RGB (H x W x 3)."""
    y_plane, uv_plane = np.asarray(y_plane, np.uint8), np.asarray(uv_plane, np.uint8)
    height, width = y_plane.shape
    if uv_plane.shape != (height//2, width//2, 2):
        raise ValueError('UV plane must be (H/2, W/2, 2) for NV12')
    return cv2.cvtColorTwoPlane(y_plane, uv_plane, cv2.COLOR_YUV2RGB_NV12)


def to_policy_frame(rgb):
    """Full-FOV 16:9 RGB frame -> 960x540 RGB uint8 by area averaging."""
    frame = np.asarray(rgb)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError('expected an RGB uint8 frame')
    height, width = frame.shape[:2]
    if width*INPUT_HEIGHT != height*INPUT_WIDTH:
        raise ValueError(f'expected a 16:9 frame, got {width}x{height}')
    if (width, height) == (INPUT_WIDTH, INPUT_HEIGHT):
        return frame.copy()
    return cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_AREA)


FIRST_ROW = 288      # sensor row that maps onto 960x540 row CROP_TOP=120 (factor 2.4)


def nv12_to_policy_frame(y_plane, uv_plane):
    """Fast on-car path, NV12 2304x1296 -> 84x84x3 (same as cnn_RL/rl_common/camera_nv12.hpp).

    Converts only sensor rows [288, 1296) (exactly 960x540 rows [120, 540)), then does the
    2.4x area resize as an exact 2x area average plus a 1.2x area resize. Differs from
    preprocess(to_policy_frame(nv12_to_rgb(...))) by at most 1 DN, about 2x faster.
    """
    y_plane, uv_plane = np.asarray(y_plane, np.uint8), np.asarray(uv_plane, np.uint8)
    if y_plane.shape != (CAMERA_HEIGHT, CAMERA_WIDTH) or uv_plane.shape != (CAMERA_HEIGHT//2, CAMERA_WIDTH//2, 2):
        raise ValueError('expected NV12 2304x1296 planes')
    rgb = cv2.cvtColorTwoPlane(y_plane[FIRST_ROW:], uv_plane[FIRST_ROW//2:], cv2.COLOR_YUV2RGB_NV12)
    rows = CAMERA_HEIGHT-FIRST_ROW
    half = cv2.resize(rgb, (CAMERA_WIDTH//2, rows//2), interpolation=cv2.INTER_AREA)
    small = cv2.resize(half, (INPUT_WIDTH, INPUT_HEIGHT-CROP_TOP), interpolation=cv2.INTER_AREA)
    return preprocess_crop(np.ascontiguousarray(small[:, CROP_LEFT:CROP_RIGHT]))


def load_capture(path):
    """RGB 960x540 policy frame from an image saved on the car (e.g. camera_imx708_min BMP)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return to_policy_frame(bgr[:, :, ::-1].copy())
