from pathlib import Path

# all outputs are saved inside the code folder, next to this file
CODE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = CODE_DIR / "results"
MODELS_DIR = CODE_DIR / "models"
FIGURES_DIR = CODE_DIR / "figures"
VIDEOS_DIR = CODE_DIR / "videos"


# Main training settings (SAC on Hopper)
CONFIG = {
    "env_id": "Hopper-v4",
    "seeds": [0, 1, 2],
    "total_steps": 300_000,
    "warmup_steps": 10_000,
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "tau": 0.005,
    "batch_size": 256,
    "buffer_size": 300_000,  # = total_steps, so nothing is ever overwritten
    "hidden_size": 256,
    "initial_alpha": 0.2,
    "eval_every": 5_000,
    "eval_episodes": 5,
}


# For testing hyperparameter sensitivity (sensitivity.py)
# Each value replaces the default above, one at a time.
SENSITIVITY = {
    "learning_rate": [1e-4, 1e-3],
    "gamma": [0.95, 0.999],
    "batch_size": [64],
}
SENSITIVITY_SEEDS = [0, 1]  # fewer seeds to save time
PARALLEL_RUNS = 3  # how many sensitivity runs train at the same time (one CPU core each, ~1 GB RAM each)


# For testing robustness (robustness.py)
# Each list is tested on its own while the rest stays at the default.
ROBUSTNESS = {
    "mass_scale": [0.5, 0.75, 1.0, 1.25, 1.5],
    "friction_scale": [0.5, 0.75, 1.0, 1.25, 1.5],
    "obs_noise": [0.0, 0.05, 0.1, 0.2],
    "action_noise": [0.0, 0.1, 0.2, 0.3],
}
ROBUSTNESS_EPISODES = 10  # test episodes per setting and seed

# Final evaluation and baseline
FINAL_EVAL_EPISODES = 50  # evaluate.py
RANDOM_BASELINE_EPISODES = 100  # random_baseline.py
