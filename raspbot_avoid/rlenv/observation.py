"""Policy observation: exact, integer-only preprocessing shared by the simulator and QNX C++.

Two stages, deliberately separated:

1. Camera adapter (hardware-specific, NOT part of this file): produce an RGB uint8 frame of
   exactly 960x540 (H=540, W=960, row-major, R,G,B interleaved). In the simulator the
   MuJoCo renderer already does this. On the car it converts the NV12 viewfinder buffer to
   RGB and scales to 960x540; its definition is fixed once the viewfinder resolution is known.

2. Policy preprocessing (this file; must be bit-identical in Python and C++):

   crop   rows [120, 540) and columns [18, 942)  -> 420 x 924 pixels
          The top 120 rows (about 22%) show walls/room beyond the course, which differ
          between simulation and reality; the kept region still reaches about 0.52 m ahead.
          924 = 84*11 and 420 = 84*5, so the next step needs no interpolation.
   reduce non-overlapping 5 (rows) x 11 (columns) box average per channel:
              out[i][j][c] = (sum of the 55 input values + 27) / 55   (integer division)
          i.e. round-half-up of the mean. Box averaging is also an anti-aliasing filter.
          Result: 84 x 84 x 3 uint8, RGB, HWC. (Pixels are squeezed 2.2x horizontally; the
          network does not need square pixels, only the same mapping in training and use.)
   stack  the 3 most recent frames, oldest first, concatenated on the channel axis:
              obs[:, :, 0:3] = frame t-2, obs[:, :, 3:6] = frame t-1, obs[:, :, 6:9] = frame t
          -> 84 x 84 x 9 uint8. One frame is captured per control period, just before the
          action is computed. A single frame cannot show speed or turn rate; three can.
   reset  the stack is filled with 3 copies of the first frame. The real car also starts
          from a 1 s standstill, during which consecutive frames are identical.
   scale  the network divides by 255.0 (float32) internally; observations stay uint8.
"""
import numpy as np

INPUT_HEIGHT, INPUT_WIDTH = 540, 960
CROP_TOP, CROP_LEFT = 120, 18
BLOCK_ROWS, BLOCK_COLS = 5, 11
OUTPUT_SIZE = 84
STACK = 3
CROP_BOTTOM = CROP_TOP+OUTPUT_SIZE*BLOCK_ROWS      # 540
CROP_RIGHT = CROP_LEFT+OUTPUT_SIZE*BLOCK_COLS      # 942
OBSERVATION_SHAPE = (OUTPUT_SIZE, OUTPUT_SIZE, 3*STACK)


def preprocess(rgb):
    """960x540 RGB uint8 frame -> 84x84x3 uint8 (crop + exact 5x11 box average)."""
    frame = np.asarray(rgb)
    if frame.shape != (INPUT_HEIGHT, INPUT_WIDTH, 3) or frame.dtype != np.uint8:
        raise ValueError(f'expected {INPUT_HEIGHT}x{INPUT_WIDTH}x3 uint8 RGB, got {frame.shape} {frame.dtype}')
    return preprocess_crop(frame[CROP_TOP:CROP_BOTTOM, CROP_LEFT:CROP_RIGHT])


CROP_SHAPE = (CROP_BOTTOM-CROP_TOP, CROP_RIGHT-CROP_LEFT, 3)      # 420 x 924 x 3


def preprocess_crop(crop_rgb):
    """Same result as preprocess(), from the already-cropped 420x924 region.

    The simulator renders only this region (camera_model.WideLens.apply(region=...)), since
    nothing outside it reaches the policy; the C++ side keeps using the full-frame version.
    """
    crop = np.asarray(crop_rgb)
    if crop.shape != CROP_SHAPE or crop.dtype != np.uint8:
        raise ValueError(f'expected {CROP_SHAPE} uint8 RGB crop, got {crop.shape} {crop.dtype}')
    # uint16 is exact: the largest block sum is 55*255 = 14025. Strided adds are about 15x
    # faster than a 5-D reshape+sum (0.45 vs 6.7 ms) with identical integer results.
    crop = crop.astype(np.uint16)
    rows = crop[0::BLOCK_ROWS]
    for k in range(1, BLOCK_ROWS):
        rows = rows+crop[k::BLOCK_ROWS]                       # 84 x 924 x 3
    columns = rows.reshape(OUTPUT_SIZE, OUTPUT_SIZE, BLOCK_COLS, 3)
    blocks = columns[:, :, 0]
    for k in range(1, BLOCK_COLS):
        blocks = blocks+columns[:, :, k]                      # 84 x 84 x 3
    area = BLOCK_ROWS*BLOCK_COLS
    return ((blocks+area//2)//area).astype(np.uint8)


class FrameStack:
    """Fixed-length history of preprocessed frames, oldest first."""

    def __init__(self, length=STACK):
        self.length = length
        self.frames = np.zeros((length, OUTPUT_SIZE, OUTPUT_SIZE, 3), dtype=np.uint8)
        self.ready = False

    def reset(self, frame):
        """Discard all history and fill every slot with this frame."""
        self.frames[:] = frame
        self.ready = True
        return self.observation()

    def push(self, frame):
        if not self.ready:
            raise RuntimeError('FrameStack.reset() must be called with the first frame')
        self.frames[:-1] = self.frames[1:]
        self.frames[-1] = frame
        return self.observation()

    def observation(self):
        """84x84x(3*length) uint8 copy: channels [t-2 RGB, t-1 RGB, t RGB]."""
        return np.concatenate(self.frames, axis=2)
