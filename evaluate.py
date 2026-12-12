"""
Evaluates trained models over many episodes (deterministic policy) and saves a
summary table. Can also record a short video / filmstrip of the agent.

usage:
    python evaluate.py                                   # evaluates all main runs
    python evaluate.py --models models/sac_main_seed0_final.pt --episodes 20
    python evaluate.py --models models/sac_main_seed0_final.pt --video videos/sac_hopper.mp4
"""

import argparse
import csv
import glob
import os
import re

import numpy as np
import torch

from src.sac import SACAgent
from src.td3 import TD3Agent
from src.utils import RunningMeanStd, evaluate_policy, make_env


def load_agent(model_path, env):
    """Works out from the file name whether this is a SAC or TD3 model and loads it."""
    observation_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    name = os.path.basename(model_path)
    agent = TD3Agent(observation_dim, action_dim) if name.startswith("td3") else SACAgent(observation_dim, action_dim)
    agent.load(model_path)

    normalizer = None
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if "normalizer" in checkpoint:
        normalizer = RunningMeanStd(observation_dim)
        normalizer.load_state_dict(checkpoint["normalizer"])
    return agent, normalizer


def record_video(agent, normalizer, env_id, path, seed=123, max_steps=1000):
    import imageio

    import gymnasium as gym

    # the "track" camera follows the robot, the default one stays put and the hopper runs off screen
    env = gym.make(env_id, render_mode="rgb_array", width=640, height=480, camera_name="track")
    observation, _ = env.reset(seed=seed)
    frames = []
    for _ in range(max_steps):
        frames.append(env.render())
        policy_input = normalizer.normalize(observation) if normalizer is not None else observation
        observation, _, terminated, _, _ = env.step(agent.select_action(policy_input, deterministic=True))
        if terminated:
            break
    env.close()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    imageio.mimsave(path, frames, fps=env.metadata.get("render_fps", 125) // 2)
    print(f"saved video with {len(frames)} frames to {path}")
    return frames


def save_filmstrip(frames, path, number_of_frames=7, start=400, gap=6):
    """Picks a few frames from the start of an episode and puts them side by side."""
    import imageio

    picked = [frames[min(start + i * gap, len(frames) - 1)] for i in range(number_of_frames)]
    # crop the sides a bit so the hopper fills more of each frame
    cropped = [frame[100:-40, 170:-170] for frame in picked]
    imageio.imwrite(path, np.concatenate(cropped, axis=1))
    print(f"saved filmstrip to {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--env-id", default="Hopper-v4")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--output", default="results/final_evaluation.csv")
    parser.add_argument("--video", default=None, help="path of an mp4/gif to record (first model only)")
    parser.add_argument("--filmstrip", default=None, help="also save a png strip of frames from the video")
    args = parser.parse_args()
    torch.set_num_threads(1)

    model_paths = args.models or sorted(glob.glob("models/*_main_seed*_*.pt"))
    env = make_env(args.env_id)

    if args.video:
        agent, normalizer = load_agent(model_paths[0], env)
        frames = record_video(agent, normalizer, args.env_id, args.video)
        if args.filmstrip:
            save_filmstrip(frames, args.filmstrip)
        return

    rows = []
    for path in model_paths:
        agent, normalizer = load_agent(path, env)
        returns, lengths = evaluate_policy(agent, env, args.episodes, normalizer, seed=10_000)
        match = re.match(r"(\w+?)_main_seed(\d+)_(final|best)\.pt", os.path.basename(path))
        algo, seed, kind = match.groups() if match else (os.path.basename(path), "-", "-")
        rows.append({
            "model": os.path.basename(path), "algo": algo, "seed": seed, "checkpoint": kind,
            "mean_return": round(returns.mean(), 2), "std_return": round(returns.std(), 2),
            "min_return": round(returns.min(), 2), "max_return": round(returns.max(), 2),
            "mean_length": round(lengths.mean(), 1),
            "success_rate": round(float(np.mean(lengths == 1000)), 3),  # never fell over
        })
        print(f"{os.path.basename(path):32s} {returns.mean():8.1f} +- {returns.std():6.1f}  length {lengths.mean():6.1f}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
