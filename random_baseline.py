"""
Random policy baseline: samples uniformly random actions and records the
episode returns. This is the "lower bound" we compare the trained agents to.

usage: python random_baseline.py --episodes 100
"""

import argparse
import json
import os

import numpy as np

from src.utils import make_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="Hopper-v4")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="results/random_baseline.json")
    args = parser.parse_args()

    env = make_env(args.env_id, seed=args.seed)
    returns, lengths = [], []
    for episode in range(args.episodes):
        env.reset(seed=args.seed + episode)
        done = False
        episode_return, episode_length = 0.0, 0
        while not done:
            _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            episode_return += reward
            episode_length += 1
            done = terminated or truncated
        returns.append(episode_return)
        lengths.append(episode_length)

    summary = {
        "env_id": args.env_id,
        "episodes": args.episodes,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "min_return": float(np.min(returns)),
        "max_return": float(np.max(returns)),
        "mean_length": float(np.mean(lengths)),
        "returns": [round(r, 3) for r in returns],
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"random policy on {args.env_id}: {summary['mean_return']:.1f} +- {summary['std_return']:.1f}"
          f" (mean length {summary['mean_length']:.1f} steps)")


if __name__ == "__main__":
    main()
