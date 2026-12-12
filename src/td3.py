"""
Twin Delayed DDPG (TD3), written from scratch in PyTorch.

We only use this as a comparison point for SAC. Based on
Fujimoto et al. 2018, "Addressing Function Approximation Error in Actor-Critic Methods".

The three tricks from the paper:
  1. clipped double Q learning (two critics, take the min)
  2. delayed policy updates (actor updated every policy_delay critic updates)
  3. target policy smoothing (add clipped noise to the target action)
"""

import copy

import numpy as np
import torch
import torch.nn.functional as F

from .networks import DeterministicActor, QNetwork


class TD3Agent:
    def __init__(
        self,
        observation_dim,
        action_dim,
        hidden_sizes=(256, 256),
        actor_learning_rate=3e-4,
        critic_learning_rate=3e-4,
        gamma=0.99,
        tau=0.005,
        exploration_noise=0.1,
        policy_noise=0.2,
        noise_clip=0.5,
        policy_delay=2,
        max_action=1.0,
        device="cpu",
    ):
        self.device = device
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.exploration_noise = exploration_noise
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay
        self.max_action = max_action

        self.actor = DeterministicActor(observation_dim, action_dim, hidden_sizes, max_action).to(device)
        self.target_actor = copy.deepcopy(self.actor)
        self.critic_1 = QNetwork(observation_dim, action_dim, hidden_sizes).to(device)
        self.critic_2 = QNetwork(observation_dim, action_dim, hidden_sizes).to(device)
        self.target_critic_1 = copy.deepcopy(self.critic_1)
        self.target_critic_2 = copy.deepcopy(self.critic_2)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_learning_rate)
        self.critic_optimizer = torch.optim.Adam(
            list(self.critic_1.parameters()) + list(self.critic_2.parameters()), lr=critic_learning_rate
        )
        self.update_count = 0
        self.last_actor_loss = 0.0

    @torch.no_grad()
    def select_action(self, observation, deterministic=False):
        observation = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        action = self.actor(observation).cpu().numpy()[0]
        if not deterministic:
            # Gaussian exploration noise (the paper found this works as well as OU noise)
            action = action + np.random.normal(0, self.exploration_noise * self.max_action, size=self.action_dim)
        return np.clip(action, -self.max_action, self.max_action)

    def update(self, replay_buffer, batch_size):
        self.update_count += 1
        observations, actions, rewards, next_observations, dones = replay_buffer.sample(batch_size)

        with torch.no_grad():
            noise = (torch.randn_like(actions) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_actions = (self.target_actor(next_observations) + noise).clamp(-self.max_action, self.max_action)
            target_q = torch.min(
                self.target_critic_1(next_observations, next_actions),
                self.target_critic_2(next_observations, next_actions),
            )
            td_target = rewards + self.gamma * (1.0 - dones) * target_q

        current_q1 = self.critic_1(observations, actions)
        current_q2 = self.critic_2(observations, actions)
        critic_loss = F.mse_loss(current_q1, td_target) + F.mse_loss(current_q2, td_target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        if self.update_count % self.policy_delay == 0:
            actor_loss = -self.critic_1(observations, self.actor(observations)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            self.last_actor_loss = actor_loss.item()

            for network, target in (
                (self.actor, self.target_actor),
                (self.critic_1, self.target_critic_1),
                (self.critic_2, self.target_critic_2),
            ):
                with torch.no_grad():
                    for parameter, target_parameter in zip(network.parameters(), target.parameters()):
                        target_parameter.mul_(1.0 - self.tau).add_(self.tau * parameter)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": self.last_actor_loss,
            "q_value": current_q1.mean().item(),
        }

    def save(self, path):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic_1": self.critic_1.state_dict(),
                "critic_2": self.critic_2.state_dict(),
            },
            path,
        )

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.target_actor = copy.deepcopy(self.actor)
        self.critic_1.load_state_dict(checkpoint["critic_1"])
        self.critic_2.load_state_dict(checkpoint["critic_2"])
