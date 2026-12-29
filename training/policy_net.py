"""Multimodal policy network (camera + sonar) for SB3 PPO.

    image 84x84x9 --- NatureCNN -------------------> 512 --+
                                                           +-- concat 576 -- FC 256 (ReLU) --+-> steering mean (1)
    sonar 9 --------- MLP 9 -> 64 -> 64 (ReLU) ----> 64 ---+                                 +-> value (training only)

- The sonar MLP widens the 9 inputs before they meet the 512 image features.
- The fusion layer lets the action depend on combinations of both (e.g. near obstacle + curve
  starting); without it the two would only add up linearly at the head.
- Actor and critic share the extractor; net_arch=[] puts linear heads on the 256 features.

The observation is {'image': uint8 (84, 84, 9), 'sonar': float32 (9,)}; SB3 transposes the image
and divides it by 255.
"""
import torch
from gymnasium import spaces
from stable_baselines3.common.distributions import StateDependentNoiseDistribution
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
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


class NormalizedSDEPolicy(MultiInputActorCriticPolicy):
    """gSDE exploration with the noise latent scaled to unit length.

    SB3 gSDE draws noise = latent . W (W ~ N(0, exp(log_std)^2), redrawn per rollout), so its size
    grows with the feature norm and can saturate the action range during training. With the latent
    normalized, the action std is exp(log_std) for every state and stays learnable, while the
    noise still varies smoothly over consecutive frames. The action mean is unchanged."""

    def _get_action_dist_from_latent(self, latent_pi):
        if isinstance(self.action_dist, StateDependentNoiseDistribution):
            unit = latent_pi/(latent_pi.norm(dim=-1, keepdim=True)+1e-6)
            return self.action_dist.proba_distribution(self.action_net(latent_pi), self.log_std, unit)
        return super()._get_action_dist_from_latent(latent_pi)
