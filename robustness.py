"""
Robustness tests: take the trained policies (trained on the normal Hopper) and
run them in changed versions of the environment that they never saw.

We change one thing at a time:
    mass_scale         every body is heavier / lighter
    friction_scale     the floor and feet are more / less slippery
    gravity_scale      stronger / weaker gravity
    observation_noise  Gaussian noise on the sensor readings
    action_noise       Gaussian noise on the motor commands

usage: python robustness.py --episodes 10 --workers 6
"""

import argparse
import csv
import glob
import os
from multiprocessing import Pool

import torch

from evaluate import load_agent
from src.utils import evaluate_policy, make_env

PERTURBATIONS = {
    "mass_scale": [0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0],
    "friction_scale": [0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0],
    "gravity_scale": [0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5],
    "observation_noise": [0.0, 0.01, 0.025, 0.05, 0.1],
    "action_noise": [0.0, 0.1, 0.2, 0.3, 0.5],
}


def run_model(job):
    model_path, env_id, episodes = job
    torch.set_num_threads(1)
    rows = []
    base_name = os.path.basename(model_path).replace("_final.pt", "")
    # e.g. sac_main_seed0 -> sac, sac_randomized_seed0 -> sac_randomized
    algo = base_name.split("_seed")[0].replace("_main", "")
    seed = base_name.split("seed")[-1]
    for perturbation, values in PERTURBATIONS.items():
        for value in values:
            env = make_env(env_id, **{perturbation: value})
            agent, normalizer = load_agent(model_path, env)
            returns, lengths = evaluate_policy(agent, env, episodes, normalizer, seed=20_000)
            rows.append({
                "algo": algo, "seed": seed, "perturbation": perturbation, "value": value,
                "mean_return": round(returns.mean(), 2), "std_return": round(returns.std(), 2),
                "mean_length": round(lengths.mean(), 1),
            })
            env.close()
    print(f"finished {base_name}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="Hopper-v4")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", default="results/robustness.csv")
    parser.add_argument("--models", default=None, help="glob pattern of models to test")
    args = parser.parse_args()

    model_pattern = args.models or "models/*_main_seed*_final.pt"
    model_paths = sorted(glob.glob(model_pattern))
    jobs = [(path, args.env_id, args.episodes) for path in model_paths]
    with Pool(args.workers) as pool:
        all_rows = [row for rows in pool.map(run_model, jobs) for row in rows]

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"saved {len(all_rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
