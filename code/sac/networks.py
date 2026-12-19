"""
Neural networks for SAC.

Actor  : state -> squashed Gaussian policy (actions in [-1, 1])
Critic : (state, action) -> Q value
"""

import torch
import torch.nn as nn
from torch.distributions import Normal

# keep the policy's log std in a sensible range (values from the SAC paper code)
LOG_STD_MIN, LOG_STD_MAX = -20, 2


def mlp(input_dim, output_dim, hidden_size):
    """Two hidden layers with ReLU."""
    return nn.Sequential(
        nn.Linear(input_dim, hidden_size), nn.ReLU(),
        nn.Linear(hidden_size, hidden_size), nn.ReLU(),
        nn.Linear(hidden_size, output_dim),
    )


class Critic(nn.Module):
    """Q(s, a): the state and action are concatenated at the input."""

    def __init__(self, obs_dim, action_dim, hidden_size):
        super().__init__()
        self.net = mlp(obs_dim + action_dim, 1, hidden_size)

    def forward(self, obs, action):
        return self.net(torch.cat([obs, action], dim=-1))


class Actor(nn.Module):
    """
    Outputs the mean and log std of a Gaussian for each action.
    An action is sampled, then squashed with tanh so it lands in [-1, 1].
    """

    def __init__(self, obs_dim, action_dim, hidden_size):
        super().__init__()
        # one network outputs both the mean and the log std
        self.net = mlp(obs_dim, 2 * action_dim, hidden_size)

    def forward(self, obs):
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        return mean, log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)

    def sample(self, obs):
        """
        Returns (action, log_prob, deterministic_action).

        rsample() uses the reparameterization trick so gradients flow through
        the sampled action. Because of the tanh we need a correction term in
        the log probability (Haarnoja et al. 2018, Appendix C).
        """
        mean, log_std = self(obs)
        normal = Normal(mean, log_std.exp())

        raw_action = normal.rsample()
        action = torch.tanh(raw_action)

        log_prob = normal.log_prob(raw_action) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        return action, log_prob, torch.tanh(mean)
