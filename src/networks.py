"""
Neural networks used by our agents.

- GaussianActor: the stochastic policy for SAC (outputs a squashed Gaussian)
- DeterministicActor: the policy for TD3
- QNetwork: a critic that takes (state, action) and outputs one Q value
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

# clamp the log standard deviation so the policy doesn't collapse to a
# deterministic one or blow up to a huge variance (values from the SAC paper code)
LOG_STD_MIN = -20
LOG_STD_MAX = 2


def make_mlp(input_dim, output_dim, hidden_sizes):
    """Builds a plain fully connected network with ReLU activations."""
    layers = []
    last_size = input_dim
    for hidden_size in hidden_sizes:
        layers.append(nn.Linear(last_size, hidden_size))
        layers.append(nn.ReLU())
        last_size = hidden_size
    layers.append(nn.Linear(last_size, output_dim))
    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    """Q(s, a) -> scalar. We concatenate the state and action at the input."""

    def __init__(self, observation_dim, action_dim, hidden_sizes=(256, 256)):
        super().__init__()
        self.net = make_mlp(observation_dim + action_dim, 1, hidden_sizes)

    def forward(self, observation, action):
        return self.net(torch.cat([observation, action], dim=-1))


class GaussianActor(nn.Module):
    """
    SAC policy. Outputs the mean and log std of a Gaussian, samples from it with
    the reparameterization trick, then squashes the sample with tanh so the
    action ends up in [-1, 1]. The log probability needs a correction term
    because of the tanh (appendix C of Haarnoja et al. 2018).
    """

    def __init__(self, observation_dim, action_dim, hidden_sizes=(256, 256), action_scale=1.0, action_bias=0.0):
        super().__init__()
        self.backbone = make_mlp(observation_dim, hidden_sizes[-1], hidden_sizes[:-1])
        self.mean_layer = nn.Linear(hidden_sizes[-1], action_dim)
        self.log_std_layer = nn.Linear(hidden_sizes[-1], action_dim)
        # Hopper actions are already in [-1, 1] but we keep these in case
        # someone runs the code on an env with a different action range
        self.register_buffer("action_scale", torch.as_tensor(action_scale, dtype=torch.float32))
        self.register_buffer("action_bias", torch.as_tensor(action_bias, dtype=torch.float32))

    def forward(self, observation):
        features = F.relu(self.backbone(observation))
        mean = self.mean_layer(features)
        log_std = self.log_std_layer(features).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, observation):
        """Returns (action, log_prob, deterministic_action)."""
        mean, log_std = self.forward(observation)
        std = log_std.exp()
        normal = Normal(mean, std)

        raw_action = normal.rsample()  # rsample = reparameterization trick
        squashed = torch.tanh(raw_action)
        action = squashed * self.action_scale + self.action_bias

        # log pi(a|s) with the tanh correction, the 1e-6 avoids log(0)
        log_prob = normal.log_prob(raw_action)
        log_prob -= torch.log(self.action_scale * (1 - squashed.pow(2)) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        deterministic_action = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, deterministic_action


class DeterministicActor(nn.Module):
    """TD3 policy: state -> action, with tanh on the output."""

    def __init__(self, observation_dim, action_dim, hidden_sizes=(256, 256), max_action=1.0):
        super().__init__()
        self.net = make_mlp(observation_dim, action_dim, hidden_sizes)
        self.max_action = max_action

    def forward(self, observation):
        return self.max_action * torch.tanh(self.net(observation))
