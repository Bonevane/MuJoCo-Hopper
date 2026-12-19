"""
Random-action baseline: the lower bound we compare SAC against.

Run: `python random_baseline.py`
Saves results/random_baseline.csv (one row per episode).
"""

import numpy as np
import pandas as pd
from config import CONFIG, RANDOM_BASELINE_EPISODES, RESULTS_DIR
from hopper_env import make_env


def run_random_policy(env_id, episodes, seed=0):
    env = make_env(env_id)
    env.action_space.seed(seed)
    env.reset(seed=seed)
    rows = []
    for episode in range(episodes):
        env.reset()
        done, total, length = False, 0.0, 0
        while not done:
            _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            total += reward
            length += 1
            done = terminated or truncated
        rows.append({"episode": episode, "return": total, "length": length})
    env.close()
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = run_random_policy(CONFIG["env_id"], RANDOM_BASELINE_EPISODES)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "random_baseline.csv", index=False)
    print(f"random policy: {df['return'].mean():.1f} +- {df['return'].std():.1f} "
          f"(falls after {df['length'].mean():.0f} steps on average)")
