"""HSV segmentation of the 84x84 policy frame (shared by the simulator and QNX C++).

Optional input mode (config observation.hsv).

The policy sees a 4-color label image instead of the camera colors, so that real-world
lighting (ceiling-light glare on the glossy mat, floor tint, exposure) matters less. It is
applied to each 84x84 RGB frame after preprocessing (and, in the simulator, after the camera
noise), before the frame enters the 3-frame stack. Each pixel gets one of four fixed colors:

    YELLOW   yellow center line   H in [12, 40] (OpenCV 0..180), S >= 80, V >= 90
    OUTSIDE  off-track floor       a "bright" 4-connected component that touches the top
                                   TOP_ROWS rows and has more than MIN_OUTSIDE_AREA pixels
    WHITE    white lines           "bright" or "thin" pixels that are not OUTSIDE/YELLOW
    FLOOR    everything else (track mat)

    bright   V >= threshold, threshold = F + 0.6*(P - F) (integer, see below), at least F + 40,
             F = median of V, P = 99th percentile of V (both from the 84x84 V histogram)
    thin     white top-hat of V (7x7 ellipse) >= 30 and S <= 90: thin bright lines, also dim
             far ones; broad glare bands and the floor are removed by the top-hat

Glare bands are broad and smooth, so they are rarely "thin"; they become "bright" only where
they reach the brightness of the lines. Training draws glare before this step (rlenv/realism.py)
so the policy also learns from the segmentation's mistakes.

The C++ port (deploy/include/hsv_segment.hpp) uses the same OpenCV calls
(cvtColor RGB2HSV, morphologyEx TOPHAT, connectedComponentsWithStats 4-way) and the same
integer histogram rules; tests compare both on recorded frames.
"""
import cv2
import numpy as np

FLOOR = (50, 26, 28)
OUTSIDE = (190, 150, 165)
WHITE = (250, 242, 250)
YELLOW = (250, 240, 32)
YELLOW_H = (12, 40)
YELLOW_S, YELLOW_V = 80, 90
BRIGHT_FRACTION_NUM, BRIGHT_FRACTION_DEN = 3, 5     # 0.6
BRIGHT_MIN_ABOVE_FLOOR = 40
THIN_KERNEL = 7
THIN_DV, THIN_S = 30, 90
TOP_ROWS = 3
MIN_OUTSIDE_AREA = 60
_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (THIN_KERNEL, THIN_KERNEL))


def histogram_rank(hist, rank):
    """Smallest value v with (number of pixels <= v) > rank (0-based rank in sorted order)."""
    return int(np.searchsorted(np.cumsum(hist), rank, side='right'))


def bright_threshold(v):
    hist = np.bincount(v.reshape(-1), minlength=256)
    n = v.size
    floor = histogram_rank(hist, (n-1)//2)              # median (lower)
    top = histogram_rank(hist, (n*99)//100)              # 99th percentile
    t = floor+(BRIGHT_FRACTION_NUM*(top-floor))//BRIGHT_FRACTION_DEN
    return max(t, floor+BRIGHT_MIN_ABOVE_FLOOR)


def labels(rgb):
    """84x84 RGB uint8 -> uint8 labels 0 floor, 1 white, 2 yellow, 3 outside."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    yellow = (h >= YELLOW_H[0]) & (h <= YELLOW_H[1]) & (s >= YELLOW_S) & (v >= YELLOW_V)
    bright = (v >= bright_threshold(v)) & ~yellow
    tophat = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, _KERNEL)
    thin = (tophat >= THIN_DV) & (s <= THIN_S) & ~yellow
    count, lab, stats, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8), connectivity=4)
    keep = np.zeros(count, bool)
    for k in np.unique(lab[:TOP_ROWS][bright[:TOP_ROWS]]):
        if k > 0 and stats[k, cv2.CC_STAT_AREA] > MIN_OUTSIDE_AREA:
            keep[k] = True
    outside = keep[lab]
    out = np.zeros(v.shape, np.uint8)
    out[(bright | thin) & ~outside] = 1
    out[yellow] = 2
    out[outside] = 3
    return out


PALETTE = np.array([FLOOR, WHITE, YELLOW, OUTSIDE], np.uint8)


def segment(rgb):
    """84x84 RGB uint8 -> 84x84 RGB uint8 drawn in the four label colors."""
    return PALETTE[labels(rgb)]
