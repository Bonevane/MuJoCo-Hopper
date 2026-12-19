"""
Replay buffer: stores past transitions and returns random batches of them.
"""

import numpy as np
import torch


class ReplayBuffer:
    """
    A fixed-size ring buffer. When it is full the oldest data is overwritten.

    About `done`: we store True only when the robot really fell (`terminated`).
    When an episode is cut by the 1000-step time limit (`truncated`) the state
    is not actually terminal, so the agent should still bootstrap from the
    next state. Treating time-outs as terminal would teach the critic that the
    future is worth 0 at step 1000, which is wrong.
    """

    def __init__(self, obs_dim, action_dim, capacity):
        self.capacity = capacity
        self.index = 0      # where the next transition goes
        self.size = 0       # how many transitions are stored

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def add(self, obs, action, reward, next_obs, done):
        i = self.index
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.dones[i] = next_obs, float(done)

        self.index = (self.index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """Returns a random batch as torch tensors."""
        idx = np.random.randint(0, self.size, size=batch_size)
        batch = (self.obs[idx], self.actions[idx], self.rewards[idx], self.next_obs[idx], self.dones[idx])
        return [torch.as_tensor(x) for x in batch]
