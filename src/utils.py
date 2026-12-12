"""
Helper functions: seeding, making environments, observation normalisation,
evaluation and the environment perturbations we use for the robustness tests.
"""

import random

import gymnasium as gym
import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class RunningMeanStd:
    """
    Keeps a running mean and variance of the observations (Welford / parallel
    algorithm). Used to normalise observations because the Hopper state mixes
    angles (around 0-1) with velocities that can be 10x bigger.
    """

    def __init__(self, shape, epsilon=1e-4, clip_range=10.0):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.variance = np.ones(shape, dtype=np.float64)
        self.count = epsilon
        self.clip_range = clip_range

    def update(self, observation):
        batch = np.asarray(observation, dtype=np.float64).reshape(-1, self.mean.shape[0])
        batch_mean = batch.mean(axis=0)
        batch_variance = batch.var(axis=0)
        batch_count = batch.shape[0]

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.variance * self.count
        m_b = batch_variance * batch_count
        m_2 = m_a + m_b + delta**2 * self.count * batch_count / total_count

        self.mean = new_mean
        self.variance = m_2 / total_count
        self.count = total_count

    def normalize(self, observation):
        normalized = (observation - self.mean) / np.sqrt(self.variance + 1e-8)
        return np.clip(normalized, -self.clip_range, self.clip_range).astype(np.float32)

    def state_dict(self):
        return {"mean": self.mean, "variance": self.variance, "count": self.count}

    def load_state_dict(self, state):
        self.mean = np.asarray(state["mean"])
        self.variance = np.asarray(state["variance"])
        self.count = float(state["count"])


class PerturbedEnv(gym.Wrapper):
    """
    Wraps a MuJoCo env and changes its physics / adds noise so we can check how
    well a trained policy copes with conditions it never saw in training.

    mass_scale          multiplies the mass of every body (e.g. 1.3 = 30% heavier)
    friction_scale      multiplies the sliding friction of every geom
    gravity_scale       multiplies gravity (1.0 = earth)
    observation_noise   std of Gaussian noise added to every observation
    action_noise        std of Gaussian noise added to every action (motor noise)
    """

    def __init__(
        self,
        env,
        mass_scale=1.0,
        friction_scale=1.0,
        gravity_scale=1.0,
        observation_noise=0.0,
        action_noise=0.0,
    ):
        super().__init__(env)
        model = env.unwrapped.model
        model.body_mass[:] = model.body_mass * mass_scale
        model.geom_friction[:, 0] = model.geom_friction[:, 0] * friction_scale
        model.opt.gravity[:] = model.opt.gravity * gravity_scale
        self.observation_noise = observation_noise
        self.action_noise = action_noise

    def _noisy(self, observation):
        if self.observation_noise > 0:
            observation = observation + np.random.normal(0, self.observation_noise, size=observation.shape)
        return observation.astype(np.float32)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        return self._noisy(observation), info

    def step(self, action):
        if self.action_noise > 0:
            action = action + np.random.normal(0, self.action_noise, size=action.shape)
            action = np.clip(action, self.action_space.low, self.action_space.high)
        observation, reward, terminated, truncated, info = self.env.step(action)
        return self._noisy(observation), reward, terminated, truncated, info


class PhysicsRandomizationWrapper(gym.Wrapper):
    """
    Domain randomisation for training: at every reset the body masses and the
    friction are multiplied by a random factor. The idea is that a policy that
    has seen many slightly different robots should cope better with a robot it
    has never seen. We only use this in one extra experiment (Section 5.4).
    """

    def __init__(self, env, mass_range=(0.75, 1.25), friction_range=(0.7, 1.3)):
        super().__init__(env)
        model = env.unwrapped.model
        self.original_mass = model.body_mass.copy()
        self.original_friction = model.geom_friction[:, 0].copy()
        self.mass_range = mass_range
        self.friction_range = friction_range

    def reset(self, **kwargs):
        model = self.env.unwrapped.model
        model.body_mass[:] = self.original_mass * np.random.uniform(*self.mass_range)
        model.geom_friction[:, 0] = self.original_friction * np.random.uniform(*self.friction_range)
        return self.env.reset(**kwargs)


def make_env(env_id, seed=None, randomize_physics=False, **perturbation_kwargs):
    env = gym.make(env_id)
    if perturbation_kwargs:
        env = PerturbedEnv(env, **perturbation_kwargs)
    if randomize_physics:
        env = PhysicsRandomizationWrapper(env)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def evaluate_policy(agent, env, num_episodes=10, normalizer=None, seed=None):
    """
    Runs the deterministic version of the policy (mean action, no noise) and
    returns the list of episode returns and lengths.
    """
    returns, lengths = [], []
    for episode in range(num_episodes):
        reset_seed = None if seed is None else seed + episode
        observation, _ = env.reset(seed=reset_seed)
        done = False
        episode_return, episode_length = 0.0, 0
        while not done:
            policy_input = normalizer.normalize(observation) if normalizer is not None else observation
            action = agent.select_action(policy_input, deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_return += reward
            episode_length += 1
            done = terminated or truncated
        returns.append(episode_return)
        lengths.append(episode_length)
    return np.array(returns), np.array(lengths)
