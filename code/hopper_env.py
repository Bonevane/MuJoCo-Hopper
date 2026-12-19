"""
Environment helpers: seeding, creating Hopper and the wrapper used for the robustness tests.
"""

import random
import gymnasium as gym
import numpy as np
import torch


def set_seed(seed):
    # Makes python, numpy and torch random numbers repeatable.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(env_id, render_mode=None):
    # Creates the Gymnasium environment (Hopper-v4 by default).
    if render_mode is not None:
        # use the model's "track" camera, which follows the robot. Gymnasium's
        # default camera stays still, so the hopper leaves the frame.
        return gym.make(env_id, render_mode=render_mode, camera_name="track")
    return gym.make(env_id)


class RobustnessWrapper(gym.Wrapper):
    # Changes the environment so we can test how robust a trained agent is.

    def __init__(self, env, mass_scale=1.0, friction_scale=1.0, obs_noise=0.0, action_noise=0.0):
        super().__init__(env)
        self.obs_noise = obs_noise
        self.action_noise = action_noise

        # change the physics once, directly in the MuJoCo model
        model = env.unwrapped.model
        model.body_mass[:] = model.body_mass * mass_scale
        model.geom_friction[:, 0] = model.geom_friction[:, 0] * friction_scale

    def _noisy(self, observation):
        if self.obs_noise > 0:
            observation = observation + np.random.normal(0, self.obs_noise, size=observation.shape)
        return observation

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        return self._noisy(observation), info

    def step(self, action):
        if self.action_noise > 0:
            action = action + np.random.normal(0, self.action_noise, size=action.shape)
            action = np.clip(action, self.action_space.low, self.action_space.high)
        observation, reward, terminated, truncated, info = self.env.step(action)
        return self._noisy(observation), reward, terminated, truncated, info
