"""Approximate sensor noise in display-space RGB, not a calibrated RAW model."""
import math

import numpy as np


class CameraNoise:
    def __init__(self, strength=1.3, seed=None):
        if not math.isfinite(strength) or not 0 <= strength <= 3:
            raise ValueError('noise strength must be between 0 and 3')
        if seed is not None and (not isinstance(seed, int) or seed < 0):
            raise ValueError('noise seed must be a nonnegative integer')
        self.strength = strength
        self.rng = np.random.default_rng(seed)

    def apply(self, rgb, light_level=1.0):
        """Return a new uint8 frame; light_level is 0 (dark) to 1 (bright).

        Signal-dependent Gaussian noise approximates shot noise, with an
        independent read-noise floor. Higher low-light gain amplifies both.
        At strength 1, mid-gray sigma is about 3 DN bright / 6 DN dark.
        Each call samples fresh independent noise for every pixel/channel.
        """
        if not math.isfinite(light_level) or not 0 <= light_level <= 1:
            raise ValueError('noise light level must be between 0 and 1')
        image = np.asarray(rgb, dtype=np.float32)
        if self.strength:
            gain = 1.0 + (1.0-light_level)
            sigma = self.strength*gain*np.sqrt(1.5**2 + .05*np.clip(image, 0, 255))
            image = image + self.rng.standard_normal(image.shape, dtype=np.float32)*sigma
        return np.rint(np.clip(image, 0, 255)).astype(np.uint8)

    def apply_block_average(self, frame, pixels, light_level=1.0):
        """Same noise model applied to a frame of `pixels`-pixel block averages.

        Averaging n pixels with independent noise of variance s^2*(1.5^2 + .05*I) gives a
        block mean with variance s^2*(1.5^2 + .05*mean)/n, so the noise can be drawn once
        per output pixel instead of per input pixel (identical distribution up to per-pixel
        clipping/rounding; about 30x cheaper for the 5x11 policy blocks).
        """
        if not math.isfinite(light_level) or not 0 <= light_level <= 1:
            raise ValueError('noise light level must be between 0 and 1')
        image = np.asarray(frame, dtype=np.float32)
        if self.strength:
            gain = 1.0 + (1.0-light_level)
            sigma = self.strength*gain*np.sqrt((1.5**2 + .05*image)/pixels)
            image = image + self.rng.standard_normal(image.shape, dtype=np.float32)*sigma
        return np.rint(np.clip(image, 0, 255)).astype(np.uint8)
