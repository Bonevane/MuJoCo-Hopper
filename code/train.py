"""
Trains SAC on Hopper, one run per seed in config.CONFIG["seeds"].

For each run it writes to results/<run_name>/
  episodes.csv     return and length of every training episode
  evaluations.csv  mean/std test return every `eval_every` steps
  losses.csv       critic/actor loss, alpha and entropy (averaged per 1000 steps)
and saves the trained weights to models/<run_name>.pt
"""

import csv
import time
import numpy as np
import torch
from sac.agent import SACAgent
from config import CONFIG, MODELS_DIR, RESULTS_DIR
from hopper_env import make_env, set_seed
from evaluate import evaluate_policy
from sac.replay_buffer import ReplayBuffer


class CsvLogger:
    # Tiny helper: opens a csv file, writes the header, then one row per call.

    def __init__(self, path, columns):
        self.file = open(path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(columns)

    def log(self, *values):
        self.writer.writerow(values)
        self.file.flush()

    def close(self):
        self.file.close()


def train(config, run_name, seed):
    # Trains one SAC agent and returns it
    set_seed(seed)
    torch.set_num_threads(1)  # small networks: one CPU thread is fastest

    env = make_env(config["env_id"])
    eval_env = make_env(config["env_id"])
    env.action_space.seed(seed)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    agent = SACAgent(obs_dim, action_dim, config)
    buffer = ReplayBuffer(obs_dim, action_dim, config["buffer_size"])

    run_dir = RESULTS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    episode_log = CsvLogger(run_dir / "episodes.csv", ["step", "return", "length"])
    eval_log = CsvLogger(run_dir / "evaluations.csv", ["step", "mean_return", "std_return"])
    loss_log = CsvLogger(run_dir / "losses.csv", ["step", "critic_loss", "actor_loss", "alpha", "entropy"])

    obs, _ = env.reset(seed=seed)
    eval_env.reset(seed=seed + 1000)
    episode_return, episode_length = 0.0, 0
    recent_losses = []
    start = time.time()

    for step in range(1, config["total_steps"] + 1):
        # 1. choose an action: random during warm-up, then from the policy
        if step <= config["warmup_steps"]:
            action = env.action_space.sample()
        else:
            action = agent.select_action(obs)

        # 2. step the environment and store the transition
        next_obs, reward, terminated, truncated, _ = env.step(action)
        buffer.add(obs, action, reward, next_obs, terminated)  # only real falls are "done"
        obs = next_obs
        episode_return += reward
        episode_length += 1

        if terminated or truncated:
            episode_log.log(step, round(episode_return, 2), episode_length)
            obs, _ = env.reset()
            episode_return, episode_length = 0.0, 0

        # 3. learn (one gradient step per environment step after warm-up)
        if step > config["warmup_steps"]:
            recent_losses.append(agent.update(buffer, config["batch_size"]))

        if step % 1000 == 0 and recent_losses:
            mean = {k: np.mean([l[k] for l in recent_losses]) for k in recent_losses[0]}
            loss_log.log(step, *(round(float(mean[k]), 5) for k in ["critic_loss", "actor_loss", "alpha", "entropy"]))
            recent_losses = []

        # 4. test the deterministic policy every now and then
        if step % config["eval_every"] == 0:
            returns = evaluate_policy(agent, eval_env, config["eval_episodes"])
            eval_log.log(step, round(returns.mean(), 2), round(returns.std(), 2))
            minutes = (time.time() - start) / 60
            print(f"[{run_name}] step {step:>7} | test return {returns.mean():7.1f} | {minutes:5.1f} min")

    agent.save(MODELS_DIR / f"{run_name}.pt")
    for logger in (episode_log, eval_log, loss_log):
        logger.close()
    env.close()
    eval_env.close()
    return agent


if __name__ == "__main__":
    for seed in CONFIG["seeds"]:
        train(CONFIG, run_name=f"sac_seed{seed}", seed=seed)
