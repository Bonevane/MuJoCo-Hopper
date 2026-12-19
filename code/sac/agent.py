"""
Soft Actor-Critic (SAC) agent
"""

import copy
import numpy as np
import torch
import torch.nn.functional as F
from sac.networks import Actor, Critic


class SACAgent:
    def __init__(self, obs_dim, action_dim, config):
        self.gamma = config["gamma"]
        self.tau = config["tau"]
        lr = config["learning_rate"]
        hidden = config["hidden_size"]

        # networks
        self.actor = Actor(obs_dim, action_dim, hidden)
        self.critic1 = Critic(obs_dim, action_dim, hidden)
        self.critic2 = Critic(obs_dim, action_dim, hidden)
        self.target_critic1 = copy.deepcopy(self.critic1)
        self.target_critic2 = copy.deepcopy(self.critic2)

        # optimizers
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optim = torch.optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()), lr=lr
        )

        # alpha is learned in log space so it always stays positive
        self.log_alpha = torch.tensor(np.log(config["initial_alpha"]), requires_grad=True)
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = -float(action_dim)

    @torch.no_grad()
    def select_action(self, obs, deterministic=False):
        """Stochastic action for training, deterministic (mean) action for testing."""
        obs = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        action, _, mean_action = self.actor.sample(obs)
        return (mean_action if deterministic else action).numpy()[0]

    def update(self, buffer, batch_size):
        """One gradient step for critics, actor and alpha. Returns the losses."""
        obs, actions, rewards, next_obs, dones = buffer.sample(batch_size)
        alpha = self.log_alpha.exp().detach()

        # ---- 1. critics: regress towards the soft Bellman target ----
        with torch.no_grad():
            next_actions, next_log_prob, _ = self.actor.sample(next_obs)
            next_q = torch.min(
                self.target_critic1(next_obs, next_actions),
                self.target_critic2(next_obs, next_actions),
            )
            target_q = rewards + self.gamma * (1 - dones) * (next_q - alpha * next_log_prob)

        q1 = self.critic1(obs, actions)
        q2 = self.critic2(obs, actions)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()

        # ---- 2. actor: high Q value and high entropy ----
        new_actions, log_prob, _ = self.actor.sample(obs)
        q_new = torch.min(self.critic1(obs, new_actions), self.critic2(obs, new_actions))
        actor_loss = (alpha * log_prob - q_new).mean()

        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        # ---- 3. alpha: raise it if entropy is below target, lower it otherwise ----
        alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()

        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()

        # ---- 4. target critics slowly follow the real critics ----
        self._soft_update(self.critic1, self.target_critic1)
        self._soft_update(self.critic2, self.target_critic2)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha": alpha.item(),
            "entropy": -log_prob.mean().item(),
        }

    def _soft_update(self, net, target_net):
        with torch.no_grad():
            for p, target_p in zip(net.parameters(), target_net.parameters()):
                target_p.mul_(1 - self.tau).add_(self.tau * p)

    def save(self, path):
        torch.save({"actor": self.actor.state_dict(),
                    "critic1": self.critic1.state_dict(),
                    "critic2": self.critic2.state_dict(),
                    "log_alpha": self.log_alpha.detach()}, path)

    def load(self, path):
        checkpoint = torch.load(path)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic1.load_state_dict(checkpoint["critic1"])
        self.critic2.load_state_dict(checkpoint["critic2"])
        with torch.no_grad():
            self.log_alpha.copy_(checkpoint["log_alpha"])
