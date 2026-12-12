"""
Train a SAC or TD3 agent on a MuJoCo environment (Hopper-v4 by default).

Example:
    python train.py --algo sac --seed 0
    python train.py --algo sac --seed 0 --learning-rate 1e-3 --run-name sac_lr1e-3_seed0
    python train.py --algo td3 --seed 0

Everything for a run gets saved in results/<run-name>/:
    config.json        the arguments used
    episodes.csv       return and length of every training episode
    evaluations.csv    deterministic evaluation every --eval-interval steps
    training_stats.csv losses, Q values, alpha, entropy (averaged per 1000 steps)
and the final / best model weights go in models/<run-name>_final.pt and _best.pt
"""

import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from src.replay_buffer import ReplayBuffer
from src.sac import SACAgent
from src.td3 import TD3Agent
from src.utils import RunningMeanStd, evaluate_policy, make_env, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train SAC / TD3 on MuJoCo")
    parser.add_argument("--algo", choices=["sac", "td3"], default="sac")
    parser.add_argument("--env-id", default="Hopper-v4")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=300_000)
    parser.add_argument("--start-steps", type=int, default=10_000,
                        help="number of uniformly random actions at the start to fill the buffer")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--learning-rate", type=float, default=3e-4,
                        help="used for actor, critic and alpha")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--updates-per-step", type=int, default=1)
    # SAC specific
    parser.add_argument("--alpha", type=float, default=0.2, help="initial (or fixed) entropy temperature")
    parser.add_argument("--fixed-alpha", action="store_true", help="turn off automatic alpha tuning")
    # TD3 specific
    parser.add_argument("--exploration-noise", type=float, default=0.1)
    # environment handling
    parser.add_argument("--normalize-observations", action="store_true")
    parser.add_argument("--reward-scale", type=float, default=1.0)
    parser.add_argument("--timeout-as-terminal", action="store_true",
                        help="ablation: (wrongly) treat the 1000 step time limit as a terminal state")
    parser.add_argument("--randomize-physics", action="store_true",
                        help="domain randomisation: random mass and friction every episode (training env only)")
    # logging
    parser.add_argument("--eval-interval", type=int, default=5_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--models-dir", default="models")
    return parser.parse_args()


def build_agent(args, observation_dim, action_dim):
    hidden_sizes = (args.hidden_size, args.hidden_size)
    if args.algo == "sac":
        return SACAgent(
            observation_dim,
            action_dim,
            hidden_sizes=hidden_sizes,
            actor_learning_rate=args.learning_rate,
            critic_learning_rate=args.learning_rate,
            alpha_learning_rate=args.learning_rate,
            gamma=args.gamma,
            tau=args.tau,
            initial_alpha=args.alpha,
            auto_tune_alpha=not args.fixed_alpha,
        )
    return TD3Agent(
        observation_dim,
        action_dim,
        hidden_sizes=hidden_sizes,
        actor_learning_rate=args.learning_rate,
        critic_learning_rate=args.learning_rate,
        gamma=args.gamma,
        tau=args.tau,
        exploration_noise=args.exploration_noise,
    )


def main():
    args = parse_args()
    if args.run_name is None:
        args.run_name = f"{args.algo}_{args.env_id.split('-')[0].lower()}_seed{args.seed}"

    # each run uses a single CPU thread, so we can run several in parallel
    # (for these small networks this was faster than using the M2 GPU via MPS)
    torch.set_num_threads(1)
    set_seed(args.seed)

    run_dir = os.path.join(args.results_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(args.models_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    env = make_env(args.env_id, seed=args.seed, randomize_physics=args.randomize_physics)
    eval_env = make_env(args.env_id, seed=args.seed + 1000)
    observation_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    agent = build_agent(args, observation_dim, action_dim)
    replay_buffer = ReplayBuffer(observation_dim, action_dim, capacity=args.buffer_size)
    normalizer = None
    if args.normalize_observations:
        normalizer = RunningMeanStd(observation_dim)
        replay_buffer.normalizer = normalizer

    episode_file = open(os.path.join(run_dir, "episodes.csv"), "w", newline="")
    episode_writer = csv.writer(episode_file)
    episode_writer.writerow(["step", "episode", "return", "length"])
    eval_file = open(os.path.join(run_dir, "evaluations.csv"), "w", newline="")
    eval_writer = csv.writer(eval_file)
    eval_writer.writerow(["step", "mean_return", "std_return", "mean_length", "wall_time"])
    stats_file = open(os.path.join(run_dir, "training_stats.csv"), "w", newline="")
    stats_writer = None

    observation, _ = env.reset(seed=args.seed)
    if normalizer is not None:
        normalizer.update(observation)
    episode_return, episode_length, episode_count = 0.0, 0, 0
    best_eval_return = -np.inf
    stats_accumulator = {}
    start_time = time.time()

    for step in range(1, args.total_steps + 1):
        # 1. pick an action (random at the start for better exploration)
        if step <= args.start_steps:
            action = env.action_space.sample()
        else:
            policy_input = normalizer.normalize(observation) if normalizer is not None else observation
            action = agent.select_action(policy_input)

        # 2. step the environment and store the transition
        next_observation, reward, terminated, truncated, _ = env.step(action)
        # normally only a real fall counts as terminal, see the comment in replay_buffer.py
        done_for_buffer = (terminated or truncated) if args.timeout_as_terminal else terminated
        replay_buffer.add(observation, action, reward * args.reward_scale, next_observation, done_for_buffer)
        if normalizer is not None:
            normalizer.update(next_observation)

        observation = next_observation
        episode_return += reward
        episode_length += 1

        if terminated or truncated:
            episode_count += 1
            episode_writer.writerow([step, episode_count, round(episode_return, 3), episode_length])
            observation, _ = env.reset()
            if normalizer is not None:
                normalizer.update(observation)
            episode_return, episode_length = 0.0, 0

        # 3. gradient updates (only after we have some random data)
        if step > args.start_steps:
            for _ in range(args.updates_per_step):
                update_info = agent.update(replay_buffer, args.batch_size)
            for key, value in update_info.items():
                stats_accumulator.setdefault(key, []).append(value)

        if step % 1000 == 0 and stats_accumulator:
            averaged = {key: float(np.mean(values)) for key, values in stats_accumulator.items()}
            if stats_writer is None:
                stats_writer = csv.DictWriter(stats_file, fieldnames=["step"] + list(averaged.keys()))
                stats_writer.writeheader()
            stats_writer.writerow({"step": step, **{k: round(v, 5) for k, v in averaged.items()}})
            stats_accumulator = {}

        # 4. evaluate the deterministic policy every now and then
        if step % args.eval_interval == 0:
            returns, lengths = evaluate_policy(agent, eval_env, args.eval_episodes, normalizer)
            elapsed = time.time() - start_time
            eval_writer.writerow([step, round(returns.mean(), 3), round(returns.std(), 3), lengths.mean(), round(elapsed, 1)])
            eval_file.flush()
            episode_file.flush()
            stats_file.flush()
            print(f"[{args.run_name}] step {step:>7} | eval return {returns.mean():8.1f} +- {returns.std():6.1f}"
                  f" | {step / elapsed:5.0f} steps/s", flush=True)

            if returns.mean() > best_eval_return:
                best_eval_return = returns.mean()
                save_checkpoint(agent, normalizer, os.path.join(args.models_dir, f"{args.run_name}_best.pt"))

    save_checkpoint(agent, normalizer, os.path.join(args.models_dir, f"{args.run_name}_final.pt"))
    for f in (episode_file, eval_file, stats_file):
        f.close()
    print(f"done, best eval return {best_eval_return:.1f}, took {(time.time() - start_time) / 60:.1f} min")


def save_checkpoint(agent, normalizer, path):
    agent.save(path)
    if normalizer is not None:
        # stick the normaliser stats into the same file
        checkpoint = torch.load(path, weights_only=False)
        checkpoint["normalizer"] = normalizer.state_dict()
        torch.save(checkpoint, path)


if __name__ == "__main__":
    main()
