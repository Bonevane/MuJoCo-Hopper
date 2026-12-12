"""
Simple replay buffer for off-policy algorithms (SAC and TD3).

We store everything in pre-allocated numpy arrays because appending to python
lists got really slow once the buffer had a few hundred thousand transitions.
"""

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, observation_dim, action_dim, capacity=1_000_000, device="cpu"):
        self.capacity = capacity
        self.device = device

        self.observations = np.zeros((capacity, observation_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_observations = np.zeros((capacity, observation_dim), dtype=np.float32)
        # "done" here only means a real terminal state (the hopper fell over).
        # Hitting the 1000 step time limit is NOT a terminal state, so we still
        # bootstrap from the next state in that case.
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

        self.position = 0
        self.size = 0
        # optional RunningMeanStd object. We store raw observations and only
        # normalise when sampling, so old transitions always use the latest stats
        self.normalizer = None

    def add(self, observation, action, reward, next_observation, terminated):
        self.observations[self.position] = observation
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_observations[self.position] = next_observation
        self.dones[self.position] = float(terminated)

        # circular buffer: once full, overwrite the oldest transitions
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        indices = np.random.randint(0, self.size, size=batch_size)

        observations = self.observations[indices]
        next_observations = self.next_observations[indices]
        if self.normalizer is not None:
            observations = self.normalizer.normalize(observations)
            next_observations = self.normalizer.normalize(next_observations)

        def to_tensor(array):
            return torch.as_tensor(array, device=self.device)

        return (
            to_tensor(observations),
            to_tensor(self.actions[indices]),
            to_tensor(self.rewards[indices]),
            to_tensor(next_observations),
            to_tensor(self.dones[indices]),
        )

    def __len__(self):
        return self.size
