"""Export a trained policy for the car (deploy/include/policy_fusion.hpp).

Only what the car needs is exported: the feature extractor and the action head (the deterministic
action is the Gaussian mean, clipped to [-1, 1]).

policy.bin (little-endian): char[8] "RBPOLv02", u32 tensor count (16), then per tensor
u32 ndim, u32 dims[ndim], f32 data in PyTorch layout, in the order of TENSORS.

    python -m training.export_policy models/avoid.zip models/avoid.bin
    python -m training.export_policy models/avoid.zip models/avoid.bin --test-vectors deploy/tests/policy_io.bin
    python -m training.export_policy --sonar-test-vectors deploy/tests/sonar_golden.bin

Policy test vectors (deploy/tests/policy_test.cpp): char[8] "RBAVIO01", u32 n, u32 sonar_n,
uint8 images[n][84*84*9], f32 sonar[n][sonar_n], f32 features[n][256], f32 mean[n].
"""
import argparse
import os
import struct
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import torch

from rlenv.lane_env import CONFIG, LaneTask, load_config
from simulator.raspbot_core import DT
from training.evaluate import set_config

MAGIC = b'RBPOLv02'
SONAR_INPUTS = 9        # 8 sonar values + driving direction
TENSORS = [('features_extractor.cnn.cnn.0.weight', (32, 9, 8, 8)), ('features_extractor.cnn.cnn.0.bias', (32,)),
           ('features_extractor.cnn.cnn.2.weight', (64, 32, 4, 4)), ('features_extractor.cnn.cnn.2.bias', (64,)),
           ('features_extractor.cnn.cnn.4.weight', (64, 64, 3, 3)), ('features_extractor.cnn.cnn.4.bias', (64,)),
           ('features_extractor.cnn.linear.0.weight', (512, 3136)), ('features_extractor.cnn.linear.0.bias', (512,)),
           ('features_extractor.sonar.0.weight', (64, SONAR_INPUTS)), ('features_extractor.sonar.0.bias', (64,)),
           ('features_extractor.sonar.2.weight', (64, 64)), ('features_extractor.sonar.2.bias', (64,)),
           ('features_extractor.fusion.0.weight', (256, 576)), ('features_extractor.fusion.0.bias', (256,)),
           ('action_net.weight', (1, 256)), ('action_net.bias', (1,))]


def write_policy(policy, path):
    state = policy.state_dict()
    for name, shape in TENSORS:
        if name not in state or tuple(state[name].shape) != shape:
            raise ValueError(f'{name}: expected a tensor of shape {shape}')
    with open(path, 'wb') as f:
        f.write(MAGIC+struct.pack('<I', len(TENSORS)))
        for name, shape in TENSORS:
            data = state[name].detach().cpu().numpy().astype('<f4')
            f.write(struct.pack('<I', len(shape))+struct.pack(f'<{len(shape)}I', *shape)+data.tobytes())


@torch.no_grad()
def reference(policy, images_hwc, sonar):
    """Fused features (256) and mean action of SB3 itself."""
    obs = {'image': torch.as_tensor(images_hwc).permute(0, 3, 1, 2).float(), 'sonar': torch.as_tensor(sonar)}
    features = policy.extract_features(obs, policy.features_extractor)
    mean = policy.action_net(policy.mlp_extractor.forward_actor(features))
    return features.numpy().astype('<f4'), mean.numpy()[:, 0].astype('<f4')


def write_policy_vectors(model, config, path, count=24, seed=0):
    """Observations from driving the model in three scenes (visible, hidden, no obstacle)."""
    task = LaneTask(set_config(load_config(config), 'nominal'))
    images, sonars = [], []
    try:
        for direction, options in (('ccw', dict(hidden=False)), ('cw', dict(hidden=True)), ('ccw', dict(obstacles=False))):
            obs, _ = task.reset(seed=seed, options=dict(direction=direction, **options))
            for k in range(160):
                if k % 20 == 0:
                    images.append(obs['image'])
                    sonars.append(obs['sonar'])
                obs, _, terminated, truncated, _ = task.step(model.predict(obs, deterministic=True)[0])
                if terminated or truncated:
                    break
    finally:
        task.close()
    images, sonars = np.stack(images[:count]), np.stack(sonars[:count]).astype('<f4')
    features, mean = reference(model.policy, images, sonars)
    with open(path, 'wb') as f:
        f.write(b'RBAVIO01'+struct.pack('<2I', len(images), SONAR_INPUTS)+images.tobytes()+sonars.tobytes()
                + features.tobytes()+mean.tobytes())
    print(f'wrote {path}: {len(images)} observations, mean action {mean.min():+.3f}..{mean.max():+.3f}')


def write_sonar_vectors(path, frames=75):
    """Readings (completion time, distance) of the simulated sonar thread over three episodes and
    the 8 values it produced for every camera frame (deploy/tests/sonar_test.cpp)."""
    task = LaneTask(set_config(load_config(CONFIG), 'nominal'))
    episodes = []
    try:
        for seed, obstacles in ((1, True), (2, True), (3, False)):
            obs, _ = task.reset(seed=seed, options=dict(direction='ccw', station=2.3, lateral=0., heading=0.,
                                                        obstacles=obstacles))
            encoded = [(task.driver.capture*DT, obs['sonar'][:8])]
            for k in range(frames):
                obs, _, terminated, truncated, _ = task.step([.25*np.sin(k/9)])
                encoded.append((task.driver.capture*DT, obs['sonar'][:8]))
                if terminated or truncated:
                    break
            readings = [(done*DT, np.nan if r.distance_cm is None else r.distance_cm)
                        for _, done, r in task.sonar_thread.log]
            episodes.append((readings, encoded))
        thread = task.sonar_thread
        params = (thread.range_m, thread.age_scale, thread.seen_scale)
    finally:
        task.close()
    with open(path, 'wb') as f:
        f.write(b'RBSON001'+struct.pack('<I3d', thread.history_size, *params)+struct.pack('<I', len(episodes)))
        for readings, encoded in episodes:
            f.write(struct.pack('<I', len(readings)))
            for t, cm in readings:
                f.write(struct.pack('<2d', t, cm))
            f.write(struct.pack('<I', len(encoded)))
            for t, values in encoded:
                f.write(struct.pack('<d', t)+np.asarray(values, '<f4').tobytes())
    print(f'wrote {path}: {len(episodes)} episodes')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('model', nargs='?', help='SB3 model .zip')
    parser.add_argument('out', nargs='?', help='policy .bin to write')
    parser.add_argument('--config', default=str(CONFIG), help='environment config for the test vectors')
    parser.add_argument('--test-vectors', type=Path, help='also write policy test vectors here')
    parser.add_argument('--sonar-test-vectors', type=Path, help='write sonar encoder test vectors here')
    args = parser.parse_args()
    if args.sonar_test_vectors:
        write_sonar_vectors(args.sonar_test_vectors)
    if args.model:
        if not args.out:
            parser.error('give the output .bin file')
        from stable_baselines3 import PPO
        model = PPO.load(args.model, device='cpu')
        write_policy(model.policy, args.out)
        print(f'wrote {args.out} ({Path(args.out).stat().st_size:,} bytes)')
        if args.test_vectors:
            write_policy_vectors(model, args.config, args.test_vectors)


if __name__ == '__main__':
    main()
