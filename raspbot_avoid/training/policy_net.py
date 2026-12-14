"""O-5: multimodal policy network (camera + sonar) for SB3 PPO.

    image 84x84x9 --- NatureCNN (identical to the lane policy) ----------> 512 --+
                                                                                 +-- concat 576 -- fusion 256 (ReLU) --+-> action mean (1)
    sonar 8 ------- MLP 8 -> 64 -> 64 (ReLU) ------------------------------> 64 --+                                    +-> value (training only)

- The CNN is the same NatureCNN as the lane-following CnnPolicy, so the car's C++ trunk is
  reused and a trained lane CNN can be copied in (load_lane_cnn, compared in O-7).
- The sonar MLP widens the 8 inputs before they meet 512 image features.
- The fusion layer lets the action depend on combinations of both (e.g. near obstacle + curve
  starting); without it the two would only add up linearly at the head.
- Actor and critic share the extractor (SB3 default); net_arch=[] -> linear heads on the 256.

Use: PPO('MultiInputPolicy', env, policy_kwargs=policy_kwargs(...)). The env observation is
{'image': uint8 (84, 84, 9), 'sonar': float32 (8,)}; SB3 transposes and /255 the image.
Export: training/export_policy.py (RBPOLv02).
"""
import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, NatureCNN
from torch import nn

IMAGE_FEATURES = 512
SONAR_HIDDEN = 64
FUSION_FEATURES = 256


class SonarFusionExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Dict, sonar_hidden=SONAR_HIDDEN, fusion_features=FUSION_FEATURES):
        super().__init__(observation_space, fusion_features)
        if set(observation_space.spaces) != {'image', 'sonar'}:
            raise ValueError("expected a Dict observation with keys 'image' and 'sonar'")
        self.cnn = NatureCNN(observation_space['image'], features_dim=IMAGE_FEATURES)
        n = int(observation_space['sonar'].shape[0])
        self.sonar = nn.Sequential(nn.Linear(n, sonar_hidden), nn.ReLU(), nn.Linear(sonar_hidden, sonar_hidden), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(IMAGE_FEATURES+sonar_hidden, fusion_features), nn.ReLU())

    def forward(self, observations):
        image = self.cnn(observations['image'])
        sonar = self.sonar(observations['sonar'])
        return self.fusion(torch.cat([image, sonar], dim=1))


def policy_kwargs(log_std_init=-.5):
    return dict(features_extractor_class=SonarFusionExtractor, net_arch=[], log_std_init=log_std_init)


def load_lane_cnn(policy, lane_model_path):
    """Copy the NatureCNN weights of a trained lane-following CnnPolicy into the multimodal
    policy (the sonar, fusion and head layers keep their fresh initialization)."""
    from stable_baselines3 import PPO
    lane = PPO.load(lane_model_path, device='cpu').policy.state_dict()
    target = policy.features_extractor.cnn
    copied = {k[len('features_extractor.'):]: v for k, v in lane.items() if k.startswith('features_extractor.')}
    target.load_state_dict(copied, strict=True)
    return sorted(copied)


def load_widened(policy, model_path):
    """Copy every tensor of a trained policy into this one, where the only allowed difference is
    one more sonar input (observation.direction_input): the first sonar layer gets the old
    weights for the old inputs and zeros for the new one, so the new policy starts out
    computing exactly what the old one did (O-7 direction input, docs/OBSTACLE_AVOIDANCE.md).
    Returns the names of the widened tensors."""
    from stable_baselines3 import PPO
    old = PPO.load(model_path, device='cpu').policy.state_dict()
    new = policy.state_dict()
    if set(old) != set(new):
        raise ValueError(f'parameter names differ: {sorted(set(old) ^ set(new))}')
    widened = []
    for name, tensor in new.items():
        source = old[name]
        if source.shape == tensor.shape:
            tensor.copy_(source)
        elif (name.endswith('sonar.0.weight') and source.dim() == 2 and source.shape[0] == tensor.shape[0]
              and tensor.shape[1] == source.shape[1]+1):
            tensor.zero_()
            tensor[:, :source.shape[1]] = source
            widened.append(name)
        else:
            raise ValueError(f'{name}: shape {tuple(source.shape)} cannot become {tuple(tensor.shape)}')
    policy.load_state_dict(new)
    if not widened:
        raise ValueError('nothing to widen: the model already has this observation size')
    return widened


from stable_baselines3.common.distributions import StateDependentNoiseDistribution
from stable_baselines3.common.policies import MultiInputActorCriticPolicy


class NormalizedSDEPolicy(MultiInputActorCriticPolicy):
    """gSDE with the noise latent scaled to unit length (O-7).

    SB3 gSDE draws noise = latent . W (W ~ N(0, exp(log_std)^2), redrawn per rollout), so
    its size grows with the feature norm. The fusion features grew during training
    (runs/avoid_cue_sde_3m: action std 2.3 at 100k, 5.6 at 1M, 96-100 % of samples
    clipped to +-1). With the latent normalized, the action std is exp(log_std) for every
    state and stays learnable, while the noise still depends smoothly on the state
    (consistent over consecutive frames). The action mean is unchanged, so export works."""

    def _get_action_dist_from_latent(self, latent_pi):
        if isinstance(self.action_dist, StateDependentNoiseDistribution):
            mean_actions = self.action_net(latent_pi)
            unit = latent_pi/(latent_pi.norm(dim=-1, keepdim=True)+1e-6)
            return self.action_dist.proba_distribution(mean_actions, self.log_std, unit)
        return super()._get_action_dist_from_latent(latent_pi)
