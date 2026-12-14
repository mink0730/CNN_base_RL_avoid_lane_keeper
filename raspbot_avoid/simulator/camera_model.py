"""Wide-lens model of the Raspberry Pi Camera Module 3 NoIR Wide (IMX708) for the simulator.

MuJoCo renders only pinhole images. The real lens is a wide-angle lens with barrel
distortion and the camera driver does not undistort, so real frames are distorted. The
simulator therefore renders a slightly larger pinhole image and warps it with the lens model:

    pinhole render (render_size, render_fovy)  --cv2.remap-->  distorted 960x540 frame

Lens (Brown radial model, one coefficient, principal point at the image center):

    undistorted normalized radius ru = tan(theta)      (theta: angle from the optical axis)
    distorted   normalized radius rd = ru * (1 + k1*ru^2)
    pixel = center + f * rd * direction

Parameters, from the published sensor/lens data (not yet a checkerboard calibration):
- f: 2.75 mm focal length / 1.4 um pixel pitch = 1964 px at 4608x2592, i.e. 982 px in the
  2x2-binned 2304x1296 viewfinder mode used on the car (409.2 px at 960x540). With this f a
  pinhole already gives the published vertical FOV 67 deg (66.8 deg).
- k1 = -0.0328: makes the horizontal FOV the published 102 deg (pinhole would give 99.1 deg).
  The resulting diagonal FOV is 111.6 deg; the published diagonal 120 deg cannot be reached by a
  monotonic one-coefficient model together with the other two, so it is not matched.
Replace both values with a checkerboard calibration (cv2.calibrateCamera on 2304x1296 frames).
"""
import math

import cv2
import numpy as np


class WideLens:
    def __init__(self, width, height, focal_px, k1, render_scale=1.2):
        if not (width > 0 and height > 0 and focal_px > 0 and math.isfinite(k1)):
            raise ValueError('invalid lens parameters')
        self.width, self.height, self.focal_px, self.k1 = width, height, float(focal_px), float(k1)
        if self.k1 < 0 and self.distort(self._max_ru()) <= self._corner_rd():
            raise ValueError('distortion not invertible over the image')
        self._build(render_scale)

    @classmethod
    def from_config(cls, camera, width=None, height=None):
        """camera: the 'camera' block of vehicle.json; focal length scaled to the output size."""
        lens = camera['lens']
        width = camera['width_px'] if width is None else width
        height = camera['height_px'] if height is None else height
        if width*lens['sensor_mode_px'][1] != height*lens['sensor_mode_px'][0]:
            raise ValueError('output size must keep the sensor mode aspect ratio')
        focal = lens['focal_length_mm']/(lens['pixel_pitch_um']*1e-3)*width/lens['sensor_mode_px'][0]
        return cls(width, height, focal, lens['k1'])

    # ----- radial mapping ----------------------------------------------------------------
    def _max_ru(self):
        """Radius where rd(ru) stops increasing (for k1 < 0)."""
        return math.sqrt(-1/(3*self.k1)) if self.k1 < 0 else math.inf

    def _corner_rd(self):
        return math.hypot(self.width/2, self.height/2)/self.focal_px

    def distort(self, ru):
        return ru*(1+self.k1*ru*ru)

    def undistort(self, rd):
        """Inverse of distort (Newton, vectorized)."""
        rd = np.asarray(rd, np.float64)
        ru = rd.copy()
        for _ in range(20):
            ru -= (self.distort(ru)-rd)/(1+3*self.k1*ru*ru)
        return ru

    def fov_deg(self):
        """Horizontal, vertical, diagonal FOV of the distorted image."""
        half = (self.width/2, self.height/2, math.hypot(self.width/2, self.height/2))
        return tuple(2*math.degrees(math.atan(float(self.undistort(h/self.focal_px)))) for h in half)

    # ----- remap tables ------------------------------------------------------------------
    def _build(self, render_scale):
        cx, cy = (self.width-1)/2, (self.height-1)/2
        u, v = np.meshgrid(np.arange(self.width, dtype=np.float64), np.arange(self.height, dtype=np.float64))
        xd, yd = (u-cx)/self.focal_px, (v-cy)/self.focal_px
        rd = np.hypot(xd, yd)
        scale = np.where(rd > 0, self.undistort(rd)/np.maximum(rd, 1e-12), 1.)
        xu, yu = xd*scale, yd*scale
        # Pinhole render that just covers every sampled direction, same aspect ratio.
        half_x, half_y = np.abs(xu).max(), np.abs(yu).max()
        half_y = max(half_y, half_x*self.height/self.width)*1.002
        self.render_fovy = 2*math.degrees(math.atan(half_y))
        self.render_height = int(math.ceil(self.height*render_scale/2))*2
        self.render_width = self.render_height*self.width//self.height
        render_focal = (self.render_height/2)/half_y
        rcx, rcy = (self.render_width-1)/2, (self.render_height-1)/2
        self.map_x = (rcx+xu*render_focal).astype(np.float32)
        self.map_y = (rcy+yu*render_focal).astype(np.float32)
        self.map1, self.map2 = cv2.convertMaps(self.map_x, self.map_y, cv2.CV_16SC2)
        self._region_maps = {}

    def apply(self, pinhole_rgb, region=None):
        """Pinhole render (render_height x render_width) -> distorted (height x width).

        region=(top, bottom, left, right) returns only that part of the distorted frame,
        pixel-identical to slicing the full result but without computing the rest.
        """
        if pinhole_rgb.shape[:2] != (self.render_height, self.render_width):
            raise ValueError('pinhole frame has the wrong size')
        maps = (self.map1, self.map2)
        if region is not None:
            if region not in self._region_maps:
                top, bottom, left, right = region
                self._region_maps[region] = tuple(np.ascontiguousarray(m[top:bottom, left:right]) for m in maps)
            maps = self._region_maps[region]
        return cv2.remap(pinhole_rgb, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class NoirColor:
    """Nominal color response of the NoIR camera: per-channel affine map of the rendered RGB.

    Without an IR-cut filter, IR light raises red and blue relative to green, so white paint
    looks magenta-white and the black mat purple-gray. Fitted to the real frame of
    results/sim_real_camera_comparison.png (low-res, one lighting condition):
        real mat   ~ (50, 25, 31)  <- rendered mat   ~ (0, 0, 0)    => offset
        real white ~ (255, 234, 255, R/B saturated) <- rendered white ~ 244  => gain
    This is the nominal look only; Step 9 randomizes gain, offset and noise around it.
    """
    GAIN = (0.95, 0.857, 0.95)
    OFFSET = (50., 25., 31.)

    def __init__(self, gain=GAIN, offset=OFFSET):
        self.gain = np.asarray(gain, np.float32)
        self.offset = np.asarray(offset, np.float32)
        if self.gain.shape != (3,) or self.offset.shape != (3,) or not (np.all(np.isfinite(self.gain)) and np.all(np.isfinite(self.offset))):
            raise ValueError('gain and offset must be three finite values')
        table = [np.clip(np.rint(np.arange(256)*g+o), 0, 255) for g, o in zip(self.gain, self.offset)]
        self._lut = np.stack(table, axis=1).astype(np.uint8).reshape(256, 1, 3)

    def apply(self, rgb):
        return cv2.LUT(np.ascontiguousarray(rgb, dtype=np.uint8), self._lut)
