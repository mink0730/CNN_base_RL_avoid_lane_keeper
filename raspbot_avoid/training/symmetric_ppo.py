"""O-7: PPO with a mirror-symmetry loss (Yu, Turk & Liu 2018, symmetric locomotion).

The task is left-right symmetric: a cw scene mirrored left-right is a ccw scene (yellow line
on the other side, curves the other way), the camera (y = 0) and the sonar (y = 0) sit on the
car's center line and the image crop is symmetric (18..942 of 960 columns). So the right
steering for a mirrored scene is the opposite of the right steering for the scene:

    mu(mirror(s)) = -mu(s)          mirror: flip the image columns, sonar unchanged

Without it the policy learned "steer right when the sonar reads near" (runs/avoid_split_rs_3m:
cw 21/21 passes, ccw 0/18, and a general right bias: inner lane 78 % of the time in cw, 31 % in
ccw), a local optimum that a one-variable rule reaches first. The loss

    L_sym = mean((mu(mirror(s)) + mu(s))^2)

added with weight sym_coef forbids any such bias: whatever is learned in one direction holds in
the other. Only the action mean is constrained (the exploration noise is not). The policy
itself and its export are unchanged, so the car needs no mirroring. With the direction input
(observation.direction_input) the mirror also flips that input.

Return assist (assist_coef > 0, config return_assist): in the "go back" state (inner lane,
obstacles passed or far; rlenv/lane_env.py LaneTask.assist) the environment reports a ground-
truth teacher steering back to the outer lane in info['teacher'] with info['assist'] = 1. The
policy never tried that turn on a straight, so the return reward was never experienced
(docs/OBSTACLE_AVOIDANCE.md). The imitation term

    L_assist = mean over assist samples of (mu(s) - a_teacher(s))^2

shows it directly, on the states the policy itself visits (DAgger-like). Its weight falls
linearly from assist_coef to 0 at assist_until (fraction of training), so the final policy
holds the return through the reward alone. assist_floor > 0 (O-8) keeps that much weight to the
end instead: with 0 the fine-tunes returned at about half the teacher's steering. Training-time only; the policy is unchanged.

train() is SB3 2.x PPO.train with the symmetry and assist terms added (marked).
"""
from typing import NamedTuple

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import DictRolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.utils import explained_variance
from torch.nn import functional as F


def mirror_observation(obs, direction_input=False):
    """Left-right mirror of a (batched, channels-first) policy observation dict. With the
    direction input (observation.direction_input: last sonar element +1 ccw / -1 cw) the
    direction flips too: a mirrored ccw scene is a cw scene."""
    out = dict(obs)
    out['image'] = th.flip(obs['image'], dims=[-1])
    if direction_input:
        sonar = obs['sonar'].clone()
        sonar[..., -1] = -sonar[..., -1]
        out['sonar'] = sonar
    return out


def action_mean(policy, obs):
    return policy.get_distribution(obs).distribution.mean


class AssistSamples(NamedTuple):
    observations: dict
    actions: th.Tensor
    old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    returns: th.Tensor
    teacher: th.Tensor
    assist: th.Tensor


class AssistRolloutBuffer(DictRolloutBuffer):
    """DictRolloutBuffer with the teacher action and the assist flag of each stored observation
    (filled by AssistLabels)."""
    def reset(self):
        super().reset()
        self.teacher = np.zeros((self.buffer_size, self.n_envs), np.float32)
        self.assist = np.zeros((self.buffer_size, self.n_envs), np.float32)

    def get(self, batch_size=None):
        if not self.generator_ready:
            self.teacher = self.swap_and_flatten(self.teacher)
            self.assist = self.swap_and_flatten(self.assist)
        yield from super().get(batch_size)

    def _get_samples(self, batch_inds, env=None):
        base = super()._get_samples(batch_inds, env)
        return AssistSamples(*base, teacher=self.to_torch(self.teacher[batch_inds].flatten()),
                             assist=self.to_torch(self.assist[batch_inds].flatten()))


class AssistLabels(BaseCallback):
    """Stores info['teacher'] / info['assist'] with the observation they belong to. SB3 calls
    on_step after env.step and before rollout_buffer.add(self._last_obs, ...): the labels of
    _last_obs came with the previous step's infos. After an episode end the next observation is
    a reset observation whose labels are not reported: assist 0 there."""
    def _on_training_start(self):
        n = self.training_env.num_envs
        self.teacher, self.assist = np.zeros(n, np.float32), np.zeros(n, np.float32)

    def _on_step(self):
        buffer = self.model.rollout_buffer
        buffer.teacher[buffer.pos] = self.teacher
        buffer.assist[buffer.pos] = self.assist
        infos, dones = self.locals['infos'], self.locals['dones']
        self.teacher = np.array([i.get('teacher', 0.) for i in infos], np.float32)
        self.assist = np.array([0. if d else i.get('assist', 0.) for i, d in zip(infos, dones)], np.float32)
        return True


class SymmetricPPO(PPO):
    def __init__(self, *args, sym_coef=0., direction_input=False, assist_coef=0., assist_until=.6, assist_floor=0., **kwargs):
        self.sym_coef = float(sym_coef)
        self.direction_input = bool(direction_input)
        self.assist_coef, self.assist_until = float(assist_coef), float(assist_until)
        self.assist_floor = float(assist_floor)
        if not (self.assist_coef >= 0 and 0 < self.assist_until <= 1 and 0 <= self.assist_floor <= self.assist_coef):
            raise ValueError('need assist_coef >= 0, 0 < assist_until <= 1 and 0 <= assist_floor <= assist_coef')
        if self.assist_coef > 0:
            kwargs['rollout_buffer_class'] = AssistRolloutBuffer
        super().__init__(*args, **kwargs)

    def assist_weight(self):
        """assist_coef falling linearly to 0 at assist_until of the training, never below assist_floor."""
        done = 1-self._current_progress_remaining
        coef = getattr(self, 'assist_coef', 0.)
        if coef <= 0:
            return 0.
        return max(getattr(self, 'assist_floor', 0.), coef*max(0., 1-done/getattr(self, 'assist_until', 1.)))

    def _init_callback(self, callback, progress_bar=False):
        if getattr(self, 'assist_coef', 0.) > 0:
            if not isinstance(self.rollout_buffer, AssistRolloutBuffer):
                raise ValueError('assist_coef needs the AssistRolloutBuffer (set rollout_buffer_class)')
            callback = CallbackList(([callback] if callback is not None else [])+[AssistLabels()])
        return super()._init_callback(callback, progress_bar)

    def symmetry_loss(self, obs):
        mirrored = mirror_observation(obs, getattr(self, 'direction_input', False))
        return th.mean((action_mean(self.policy, mirrored)+action_mean(self.policy, obs))**2)

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        entropy_losses = []
        pg_losses, value_losses = [], []
        sym_losses = []                                                        # symmetry
        assist_losses, assist_shares = [], []                                  # assist
        assist_w = self.assist_weight()                                        # assist
        clip_fractions = []

        continue_training = True
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages-advantages.mean())/(advantages.std()+1e-8)

                ratio = th.exp(log_prob-rollout_data.old_log_prob)
                policy_loss_1 = advantages*ratio
                policy_loss_2 = advantages*th.clamp(ratio, 1-clip_range, 1+clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio-1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values+th.clamp(values-rollout_data.old_values,
                                                                   -clip_range_vf, clip_range_vf)
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                loss = policy_loss+self.ent_coef*entropy_loss+self.vf_coef*value_loss
                if self.sym_coef > 0:                                          # symmetry
                    sym_loss = self.symmetry_loss(rollout_data.observations)
                    sym_losses.append(sym_loss.item())
                    loss = loss+self.sym_coef*sym_loss
                if assist_w > 0:                                               # assist
                    mask = rollout_data.assist > .5
                    assist_shares.append(mask.float().mean().item())
                    if mask.any():
                        mu = action_mean(self.policy, rollout_data.observations)[:, 0]
                        assist_loss = th.mean((mu[mask]-rollout_data.teacher[mask])**2)
                        assist_losses.append(assist_loss.item())
                        loss = loss+assist_w*assist_loss

                with th.no_grad():
                    log_ratio = log_prob-rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio)-1)-log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5*self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f'Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}')
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        self.logger.record('train/entropy_loss', np.mean(entropy_losses))
        self.logger.record('train/policy_gradient_loss', np.mean(pg_losses))
        self.logger.record('train/value_loss', np.mean(value_losses))
        if sym_losses:                                                         # symmetry
            self.logger.record('train/symmetry_loss', np.mean(sym_losses))
        if assist_shares:                                                      # assist
            self.logger.record('train/assist_weight', assist_w)
            self.logger.record('train/assist_share', np.mean(assist_shares))
            self.logger.record('train/assist_loss', np.mean(assist_losses) if assist_losses else 0.)
        self.logger.record('train/approx_kl', np.mean(approx_kl_divs))
        self.logger.record('train/clip_fraction', np.mean(clip_fractions))
        self.logger.record('train/loss', loss.item())
        self.logger.record('train/explained_variance', explained_var)
        if hasattr(self.policy, 'log_std'):
            self.logger.record('train/std', th.exp(self.policy.log_std).mean().item())
        self.logger.record('train/n_updates', self._n_updates, exclude='tensorboard')
        self.logger.record('train/clip_range', clip_range)
        if self.clip_range_vf is not None:
            self.logger.record('train/clip_range_vf', clip_range_vf)
