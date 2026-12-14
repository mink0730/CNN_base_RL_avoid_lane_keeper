"""Write golden outputs of observation.py for the C++ bit-exactness test.

Inputs are generated, not stored: both languages build the same 960x540 RGB patterns from a
32-bit LCG and an integer gradient, so only the small expected outputs are written to
../cnn_RL/rl_common/tests/preprocess_golden.bin:

    preprocess(pattern 0..3)                       4 x 84*84*3 bytes
    stack: reset(p0), push(p1), push(p2), push(p3) 84*84*9 bytes
"""
from pathlib import Path

import numpy as np

from rlenv.observation import INPUT_HEIGHT, INPUT_WIDTH, FrameStack, preprocess

OUT = Path(__file__).resolve().parents[2]/'cnn_RL/rl_common/tests/preprocess_golden.bin'


def lcg_frame(seed):
    """x <- x*1664525 + 1013904223 (mod 2^32); each byte is x >> 24, row-major RGB."""
    count = INPUT_HEIGHT*INPUT_WIDTH*3
    values = np.empty(count, dtype=np.uint8)
    x = seed & 0xFFFFFFFF
    # Vectorised jump-ahead is unnecessary here; a plain loop over 1.5 M values is fine offline.
    a, c = 1664525, 1013904223
    out = []
    for _ in range(count):
        x = (x*a+c) & 0xFFFFFFFF
        out.append(x >> 24)
    values[:] = out
    return values.reshape(INPUT_HEIGHT, INPUT_WIDTH, 3)


def gradient_frame(offset):
    """value = (row*7 + col*3 + channel*101 + offset) mod 256."""
    row, col, ch = np.meshgrid(np.arange(INPUT_HEIGHT), np.arange(INPUT_WIDTH), np.arange(3), indexing='ij')
    return ((row*7+col*3+ch*101+offset) % 256).astype(np.uint8)


def patterns():
    return [lcg_frame(1), lcg_frame(2), gradient_frame(0), gradient_frame(55)]


def golden_bytes():
    frames = [preprocess(p) for p in patterns()]
    stack = FrameStack()
    stack.reset(frames[0])
    for frame in frames[1:]:
        observation = stack.push(frame)
    return b''.join(f.tobytes() for f in frames)+observation.tobytes()


if __name__ == '__main__':
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(golden_bytes())
    print('wrote', OUT, OUT.stat().st_size, 'bytes')
