"""Export a trained SB3 PPO CnnPolicy for the QNX car (cnn_RL/rl_common/policy_cnn.hpp).

Only what the car needs is exported: the shared NatureCNN feature extractor and the action
head (the deterministic action is the Gaussian mean, clipped to [-1, 1]). The value head and
log_std are training-only.

policy.bin layout (little-endian):
    char[8] magic "RBPOLv01"
    u32     tensor count (10)
    per tensor, in this order, PyTorch layout, float32:
        u32 ndim, u32 dims[ndim], f32 data[prod(dims)]
        conv1.w (32,9,8,8)  conv1.b (32)  conv2.w (64,32,4,4)  conv2.b (64)
        conv3.w (64,64,3,3) conv3.b (64)  fc.w (512,3136)      fc.b (512)
        action.w (1,512)    action.b (1)
Network input: the 84x84x9 uint8 frame stack exactly as rl::FrameStack produces it (HWC,
oldest frame first); the network divides by 255 like SB3 (VecTransposeImage + normalize).

    python -m training.export_policy runs/<name>/model.zip ../cnn_RL/rl_common/policy.bin
    python -m training.export_policy --golden            # test vectors for the C++ golden test

O-5 multimodal policy (training.policy_net, image + sonar) -> policy.bin "RBPOLv02"
(cnn_RL/rl_common/policy_fusion.hpp), same header and tensor encoding, 18 tensors:
    the 8 CNN tensors above (conv1..conv3, fc), then
    sonar1.w (64,N)  sonar1.b (64)  sonar2.w (64,64)  sonar2.b (64)     N = 8 sonar values,
                                                                        or 9 with the O-7
                                                                        direction input (+1 ccw, -1 cw)
    fusion.w (256,576) fusion.b (256)   fusion input = [image features 512, sonar features 64]
    action.w (1,256)   action.b (1)
    python -m training.export_policy runs/<name>/model.zip ../cnn_RL/rl_common/policy_avoid.bin
    python -m training.export_policy --golden-fusion     # network + sonar-encoder test vectors

Final O-7 model (direction input, N = 9) with test vectors from real simulator observations:
    python -m training.export_policy runs/avoid_assist_6m/model.zip ../cnn_RL/rl_common/policy_avoid.bin \
        --golden-io ../cnn_RL/rl_common/tests/policy_avoid_io.bin --config configs/avoid_env_split_dir_assist.json
    io file: char[8] "RBAVIO01", u32 n, u32 sonar_n, uint8 images[n][84*84*9], f32 sonar[n][sonar_n],
             f32 features[n][256], f32 mean[n]   (checked by cnn_RL/rl_common/tests/policy_avoid_test.cpp)
"""
import argparse
import struct
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT.parent/'cnn_RL/rl_common/tests'
MAGIC = b'RBPOLv01'
MAGIC_FUSION = b'RBPOLv02'
ORDER = [('features_extractor.cnn.0.weight', (32, 9, 8, 8)), ('features_extractor.cnn.0.bias', (32,)),
         ('features_extractor.cnn.2.weight', (64, 32, 4, 4)), ('features_extractor.cnn.2.bias', (64,)),
         ('features_extractor.cnn.4.weight', (64, 64, 3, 3)), ('features_extractor.cnn.4.bias', (64,)),
         ('features_extractor.linear.0.weight', (512, 3136)), ('features_extractor.linear.0.bias', (512,)),
         ('action_net.weight', (1, 512)), ('action_net.bias', (1,))]


CNN = [('features_extractor.cnn.'+name[len('features_extractor.'):], shape) for name, shape in ORDER[:8]]
def order_fusion(sonar_n=8):
    return CNN+[('features_extractor.sonar.0.weight', (64, sonar_n)), ('features_extractor.sonar.0.bias', (64,)),
                ('features_extractor.sonar.2.weight', (64, 64)), ('features_extractor.sonar.2.bias', (64,)),
                ('features_extractor.fusion.0.weight', (256, 576)), ('features_extractor.fusion.0.bias', (256,)),
                ('action_net.weight', (1, 256)), ('action_net.bias', (1,))]


ORDER_FUSION = order_fusion(8)
SONAR_INPUTS = (8, 9)   # sonar encoder values, + direction (observation.direction_input)


def is_fusion(policy):
    from training.policy_net import SonarFusionExtractor
    return isinstance(policy.features_extractor, SonarFusionExtractor)


def policy_order(policy):
    if not is_fusion(policy):
        return ORDER
    n = int(policy.state_dict()['features_extractor.sonar.0.weight'].shape[1])
    if n not in SONAR_INPUTS:
        raise ValueError(f'sonar input size {n} not in {SONAR_INPUTS}')
    return order_fusion(n)


def check_architecture(policy):
    if not policy.share_features_extractor:
        raise ValueError('expected a shared feature extractor (SB3 PPO default)')
    if len(policy.mlp_extractor.policy_net) != 0:
        raise ValueError('expected no extra policy MLP layers (CnnPolicy default net_arch / policy_net net_arch=[])')
    if not policy.normalize_images:
        raise ValueError('expected normalize_images=True (input / 255)')
    state = policy.state_dict()
    for name, shape in policy_order(policy):
        if tuple(state[name].shape) != shape:
            raise ValueError(f'{name}: {tuple(state[name].shape)} != {shape}')
    return state


def write_policy(policy, path):
    state = check_architecture(policy)
    order, magic = policy_order(policy), (MAGIC_FUSION if is_fusion(policy) else MAGIC)
    with open(path, 'wb') as f:
        f.write(magic+struct.pack('<I', len(order)))
        for name, shape in order:
            data = state[name].detach().cpu().numpy().astype('<f4')
            f.write(struct.pack('<I', len(shape))+struct.pack(f'<{len(shape)}I', *shape)+data.tobytes())


@torch.no_grad()
def reference(policy, obs_hwc):
    """Features (512) and mean action for HWC uint8 observations, via SB3's own path."""
    obs = torch.as_tensor(obs_hwc).permute(0, 3, 1, 2)                  # VecTransposeImage
    features = policy.extract_features(obs.float(), policy.features_extractor)   # /255 inside
    mean = policy.action_net(policy.mlp_extractor.forward_actor(features))
    return features.numpy().astype('<f4'), mean.numpy()[:, 0].astype('<f4')


def golden(seed=0):
    """Random-init policy + 4 observations (2 rendered from the env, 2 synthetic)."""
    import os
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3 import PPO
    from rlenv.lane_env import LaneTask

    class Dummy(gym.Env):
        observation_space = spaces.Box(0, 255, (84, 84, 9), np.uint8)
        action_space = spaces.Box(-1, 1, (1,), np.float32)

    torch.manual_seed(seed)
    policy = PPO('CnnPolicy', Dummy(), device='cpu', seed=seed).policy.eval()
    # A trained policy has larger weights than init; scale the head so the test checks a
    # non-trivial action range (the C++ must reproduce whatever weights it is given).
    with torch.no_grad():
        policy.action_net.weight.mul_(40.)
    task = LaneTask()
    try:
        obs = [task.reset(seed=1)[0]]
        for _ in range(20):
            o = task.step([.3])[0]
        obs.append(o)
    finally:
        task.close()
    rng = np.random.default_rng(seed)
    obs.append(rng.integers(0, 256, (84, 84, 9), dtype=np.uint8))
    obs.append(np.full((84, 84, 9), 255, np.uint8))
    obs = np.stack(obs)
    features, mean = reference(policy, obs)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    write_policy(policy, GOLDEN_DIR/'policy_golden_weights.bin')
    with open(GOLDEN_DIR/'policy_golden_io.bin', 'wb') as f:
        f.write(struct.pack('<I', len(obs))+obs.tobytes()+features.tobytes()+mean.tobytes())
    print('golden means', mean, 'feature range', float(features.min()), float(features.max()))


@torch.no_grad()
def reference_fusion(policy, images_hwc, sonar):
    """Fusion features (256) and mean action via SB3's own path."""
    obs = {'image': torch.as_tensor(images_hwc).permute(0, 3, 1, 2).float(), 'sonar': torch.as_tensor(sonar)}
    features = policy.extract_features(obs, policy.features_extractor)
    mean = policy.action_net(policy.mlp_extractor.forward_actor(features))
    return features.numpy().astype('<f4'), mean.numpy()[:, 0].astype('<f4')


def golden_fusion(seed=0):
    """Test vectors for policy_fusion.hpp and sonar_features.hpp (file formats in the C++ tests).

    Network: random-init multimodal policy (action head scaled x40 for a non-trivial range),
    6 observations from avoid-env episodes (obstacle ahead, visible / hidden / none) plus
    synthetic ones. Sonar encoder: the readings (completion time, distance) of rlenv's
    SonarThread over three episodes and the 8 values it produced for every captured frame.
    """
    import os
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3 import PPO
    from rlenv.lane_env import CONFIG, LaneTask
    from simulator.raspbot_core import DT
    from training.policy_net import policy_kwargs

    class Dummy(gym.Env):
        observation_space = spaces.Dict(image=spaces.Box(0, 255, (84, 84, 9), np.uint8),
                                        sonar=spaces.Box(0., 1., (8,), np.float32))
        action_space = spaces.Box(-1, 1, (1,), np.float32)

    torch.manual_seed(seed)
    policy = PPO('MultiInputPolicy', Dummy(), policy_kwargs=policy_kwargs(), device='cpu', seed=seed).policy.eval()
    with torch.no_grad():
        policy.action_net.weight.mul_(40.)
    task = LaneTask(Path(CONFIG).parent/'avoid_env.json')
    images, sonars, episodes = [], [], []
    straight = dict(direction='ccw', station=2.3, lateral=0., heading=0.)
    try:
        for seed_, hidden, obstacles in ((1, False, True), (2, True, True), (3, False, False)):
            options = dict(straight, obstacles=obstacles, hidden=hidden) if obstacles is False else dict(straight, hidden=hidden)
            if obstacles:   # a box 0.9 m ahead on the straight
                track = task.tracks['ccw']
                from rlenv.obstacle_course import CAR_FRONT_M
                from simulator.obstacles import Obstacle
                x, y, yaw = track.pose_at(2.3+CAR_FRONT_M+.9+.05, .02)
                options['obstacles'] = [task.course.describe(track, Obstacle('box', x, y, yaw, (.1, .2, .15), (.3, .5, .8, 1.)))]
            o, _ = task.reset(seed=seed_, options=options)
            frames = [(task.driver.capture*DT, o['sonar'])]
            for k in range(75):
                o, _, term, trunc, _ = task.step([.25*np.sin(k/9)])
                frames.append((task.driver.capture*DT, o['sonar']))
                if k in (40, 70):
                    images.append(o['image'])
                    sonars.append(o['sonar'])
                if term or trunc:
                    break
            readings = [(c*DT, r.distance_cm if r.distance_cm is not None else float('nan')) for _, c, r in task.sonar_thread.log]
            episodes.append((readings, frames))
        thread = task.sonar_thread
        params = (thread.history_size, thread.range_m, thread.age_scale, thread.seen_scale)
    finally:
        task.close()
    rng = np.random.default_rng(seed)
    images += [rng.integers(0, 256, (84, 84, 9), dtype=np.uint8), np.full((84, 84, 9), 255, np.uint8)]
    sonars += [np.array([1, 1, 1, 0, 0, 0, 1, 1], np.float32), np.array([.2, .25, .3, 1, 1, 1, .05, 0], np.float32)]
    images, sonars = np.stack(images), np.stack(sonars).astype('<f4')
    features, mean = reference_fusion(policy, images, sonars)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    write_policy(policy, GOLDEN_DIR/'policy_fusion_golden_weights.bin')
    with open(GOLDEN_DIR/'policy_fusion_golden_io.bin', 'wb') as f:
        f.write(struct.pack('<I', len(images))+images.tobytes()+sonars.tobytes()+features.tobytes()+mean.tobytes())
    with open(GOLDEN_DIR/'sonar_golden.bin', 'wb') as f:
        f.write(b'RBSON001'+struct.pack('<I3d', params[0], *params[1:])+struct.pack('<I', len(episodes)))
        for readings, frames in episodes:
            f.write(struct.pack('<I', len(readings)))
            for t, cm in readings:
                f.write(struct.pack('<2d', t, cm))
            f.write(struct.pack('<I', len(frames)))
            for t, values in frames:
                f.write(struct.pack('<d', t)+np.asarray(values, '<f4').tobytes())
    print('golden fusion means', mean, 'feature range', float(features.min()), float(features.max()))
    print('sonar episodes:', [(len(r), len(fr)) for r, fr in episodes])


def golden_io(model, policy, config, path, seed=0):
    """Test vectors for a trained fusion model from real simulator observations.

    Runs the model itself (deterministic) in three nominal scenes: ccw with a visible
    obstacle ahead, cw with a hidden one, ccw free road. Keeps every 15th frame plus the
    frames nearest the obstacle, then adds two synthetic observations per direction value.
    Also checks that SB3 predict(deterministic=True) equals the clipped mean."""
    import os
    os.environ.setdefault('MUJOCO_GL', 'egl')
    from rlenv.lane_env import LaneTask, load_config
    from training.evaluate_avoid import set_config
    task = LaneTask(set_config(load_config(Path(config)), 'nominal'))
    sonar_n = int(policy.state_dict()['features_extractor.sonar.0.weight'].shape[1])
    images, sonars = [], []
    try:
        for direction, opts in (('ccw', dict(hidden=False)), ('cw', dict(hidden=True)), ('ccw', dict(obstacles=False))):
            obs, info = task.reset(seed=seed+len(images), options=dict(direction=direction, **opts))
            if obs['sonar'].shape[0] != sonar_n:
                raise ValueError(f"config gives {obs['sonar'].shape[0]} sonar values, model expects {sonar_n}")
            for k in range(300):
                if k % 15 == 0 or (info.get('obstacles') and 0 < info['obstacles'][0]['gap_ahead'] < .6 and k % 3 == 0):
                    images.append(obs['image']); sonars.append(obs['sonar'])
                action, _ = model.predict(obs, deterministic=True)
                obs, _, term, trunc, info = task.step(action)
                if term or trunc:
                    break
    finally:
        task.close()
    rng = np.random.default_rng(seed)
    for d in ((1., -1.) if sonar_n == 9 else (None,)):
        for s in (np.array([.2, .25, .3, 1, 1, 1, .05, 0], np.float32), np.array([1, 1, 1, 0, 0, 0, 1, 1], np.float32)):
            images.append(rng.integers(0, 256, (84, 84, 9), dtype=np.uint8))
            sonars.append(np.append(s, d).astype(np.float32) if d is not None else s)
    images, sonars = np.stack(images), np.stack(sonars).astype('<f4')
    features, mean = reference_fusion(policy, images, sonars)
    predicted = np.array([model.predict(dict(image=i, sonar=s), deterministic=True)[0][0] for i, s in zip(images, sonars)])
    if np.abs(np.clip(mean, -1, 1)-predicted).max() > 1e-5:
        raise RuntimeError('SB3 predict(deterministic=True) differs from the clipped mean')
    with open(path, 'wb') as f:
        f.write(b'RBAVIO01'+struct.pack('<2I', len(images), sonar_n)+images.tobytes()+sonars.tobytes()
                + features.tobytes()+mean.tobytes())
    print(f'wrote {path}: {len(images)} observations, mean range {mean.min():+.3f}..{mean.max():+.3f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('model', nargs='?')
    parser.add_argument('out', nargs='?')
    parser.add_argument('--golden', action='store_true')
    parser.add_argument('--golden-fusion', action='store_true')
    parser.add_argument('--golden-io', help='also write test vectors from real observations of this model (fusion only)')
    parser.add_argument('--config', help='env config the model was trained with (for --golden-io)')
    args = parser.parse_args()
    if args.golden:
        golden()
        return
    if args.golden_fusion:
        golden_fusion()
        return
    if not (args.model and args.out):
        parser.error('model and out are required unless --golden')
    from stable_baselines3 import PPO
    model = PPO.load(args.model, device='cpu')
    policy = model.policy.eval()
    write_policy(policy, args.out)
    print(f'wrote {args.out} ({Path(args.out).stat().st_size} bytes)')
    if args.golden_io:
        if not (is_fusion(policy) and args.config):
            parser.error('--golden-io needs a fusion model and --config')
        golden_io(model, policy, args.config, args.golden_io)


if __name__ == '__main__':
    main()
