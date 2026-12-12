"""
Soft Actor-Critic (SAC), written from scratch in PyTorch.

Based on:
  Haarnoja et al. 2018, "Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL
  with a Stochastic Actor"
  Haarnoja et al. 2018b, "Soft Actor-Critic Algorithms and Applications"
  (this is the version with two Q networks and automatic temperature tuning,
  no separate value network)

Main ideas:
  * two critics (clipped double Q) to fight overestimation
  * target critics updated with polyak averaging (tau)
  * the actor maximises  Q(s, a) - alpha * log pi(a|s)
  * alpha (the "temperature") is learned so the policy entropy stays close
    to a target entropy, which we set to -action_dim like in the paper
"""

import copy

import numpy as np
import torch
import torch.nn.functional as F

from .networks import GaussianActor, QNetwork


class SACAgent:
    def __init__(
        self,
        observation_dim,
        action_dim,
        hidden_sizes=(256, 256),
        actor_learning_rate=3e-4,
        critic_learning_rate=3e-4,
        alpha_learning_rate=3e-4,
        gamma=0.99,
        tau=0.005,
        initial_alpha=0.2,
        auto_tune_alpha=True,
        target_entropy=None,
        device="cpu",
    ):
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.auto_tune_alpha = auto_tune_alpha

        self.actor = GaussianActor(observation_dim, action_dim, hidden_sizes).to(device)
        self.critic_1 = QNetwork(observation_dim, action_dim, hidden_sizes).to(device)
        self.critic_2 = QNetwork(observation_dim, action_dim, hidden_sizes).to(device)
        self.target_critic_1 = copy.deepcopy(self.critic_1)
        self.target_critic_2 = copy.deepcopy(self.critic_2)
        # target networks are never trained directly
        for parameter in list(self.target_critic_1.parameters()) + list(self.target_critic_2.parameters()):
            parameter.requires_grad = False

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_learning_rate)
        self.critic_optimizer = torch.optim.Adam(
            list(self.critic_1.parameters()) + list(self.critic_2.parameters()), lr=critic_learning_rate
        )

        # we optimise log(alpha) instead of alpha so it always stays positive
        self.log_alpha = torch.tensor(np.log(initial_alpha), dtype=torch.float32, device=device, requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_learning_rate)
        self.target_entropy = -float(action_dim) if target_entropy is None else target_entropy

    @property
    def alpha(self):
        return self.log_alpha.exp().item()

    @torch.no_grad()
    def select_action(self, observation, deterministic=False):
        observation = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, _, deterministic_action = self.actor.sample(observation)
        chosen = deterministic_action if deterministic else action
        return chosen.cpu().numpy()[0]

    def update(self, replay_buffer, batch_size):
        observations, actions, rewards, next_observations, dones = replay_buffer.sample(batch_size)
        alpha = self.log_alpha.exp().detach()

        # ---------------- critic update ----------------
        with torch.no_grad():
            next_actions, next_log_probs, _ = self.actor.sample(next_observations)
            target_q1 = self.target_critic_1(next_observations, next_actions)
            target_q2 = self.target_critic_2(next_observations, next_actions)
            # soft state value: min of the two Qs minus the entropy term
            soft_next_value = torch.min(target_q1, target_q2) - alpha * next_log_probs
            td_target = rewards + self.gamma * (1.0 - dones) * soft_next_value

        current_q1 = self.critic_1(observations, actions)
        current_q2 = self.critic_2(observations, actions)
        critic_loss = F.mse_loss(current_q1, td_target) + F.mse_loss(current_q2, td_target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # ---------------- actor update ----------------
        new_actions, log_probs, _ = self.actor.sample(observations)
        q_new = torch.min(self.critic_1(observations, new_actions), self.critic_2(observations, new_actions))
        actor_loss = (alpha * log_probs - q_new).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # ---------------- temperature (alpha) update ----------------
        alpha_loss = torch.tensor(0.0)
        if self.auto_tune_alpha:
            # easiest way to think about it: this loss pushes alpha up when the
            # policy entropy is below target_entropy (too deterministic) and
            # pushes it down when the policy is more random than it needs to be
            alpha_loss = -(self.log_alpha * (log_probs.detach() + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

        # ---------------- soft update of target networks ----------------
        self._soft_update(self.critic_1, self.target_critic_1)
        self._soft_update(self.critic_2, self.target_critic_2)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha,
            "q_value": current_q1.mean().item(),
            "entropy": -log_probs.mean().item(),
        }

    def _soft_update(self, network, target_network):
        with torch.no_grad():
            for parameter, target_parameter in zip(network.parameters(), target_network.parameters()):
                target_parameter.mul_(1.0 - self.tau).add_(self.tau * parameter)

    def save(self, path):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic_1": self.critic_1.state_dict(),
                "critic_2": self.critic_2.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
            },
            path,
        )

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic_1.load_state_dict(checkpoint["critic_1"])
        self.critic_2.load_state_dict(checkpoint["critic_2"])
        with torch.no_grad():
            self.log_alpha.copy_(checkpoint["log_alpha"])
