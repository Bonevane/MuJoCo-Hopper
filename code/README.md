# Soft Actor-Critic on Hopper-v4

We train Gymnasium's one-legged `Hopper-v4` robot to hop forward without falling, using
**Soft Actor-Critic (SAC)** written from scratch in PyTorch, and compare it with a random policy.

## Files

```
code/
├── config.py               all settings: hyperparameters, seeds, sensitivity values, robustness tests
├── hopper_env.py           make_env, set_seed, RobustnessWrapper (mass, friction, noise)
├── train.py                trains one agent per seed and logs everything to csv
├── random_baseline.py      random-action baseline
├── evaluate.py             tests the trained agents (50 episodes each) and records a video
├── sensitivity.py          retrains with different hyperparameters
├── robustness.py           tests trained agents in changed environments
├── plot_results.py         makes all the figures
└── sac/                    the algorithm
    ├── networks.py         actor (squashed Gaussian policy) and critic (Q network)
    ├── replay_buffer.py    stores transitions and samples random batches
    └── agent.py            SAC agent: action selection, update step, save/load
```


## Setup

You need Python 3.10 or newer (we used 3.12).

> **Important:** every command below must be run from inside this `code` folder
> (the folder that contains `config.py` and `train.py`). The commands use short names like
> `python train.py` and `requirements.txt`, which are only found from inside this folder.

### 1. Go to the code folder

```bash
cd path/to/MuJoCo-Hopper/code
```

### 2. Create and activate a virtual environment

Create a Python virtual environment in this folder and activate it before installing anything.

### 3. Install the packages (only once)

```bash
pip install -r requirements.txt
```

`gymnasium[mujoco]` installs MuJoCo too. A warning that `Hopper-v4` is outdated is expected;
we use v4 because the project handout names it.

## Running the code

All settings (steps, seeds, hyperparameters, sensitivity values, robustness tests) are in
`config.py`. There are no command-line arguments, so to change something, edit `config.py`.

With the virtual environment active and **inside the `code` folder**, run the scripts in this order:

```bash
python train.py            # 1. trains SAC: 3 seeds x 300k steps (about 50 min per seed on one CPU core)
python random_baseline.py  # 2. random policy, 100 episodes (a few seconds)
python evaluate.py         # 3. tests each trained seed for 50 episodes + records a video
python sensitivity.py      # 4. 5 settings x 2 seeds = 10 more training runs (the longest step)
python robustness.py       # 5. tests the trained agents with changed mass / friction / noise
python plot_results.py     # 6. makes all the figures for the report
```

Steps 3 and 5 need the models from step 1. Step 6 needs the results of all the steps before it.

For a quick check that everything works, set `"total_steps": 20_000` in `config.py` first.


## What each script writes

| Script | Reads | Writes |
| --- | --- | --- |
| `train.py` | `config.py` | `results/sac_seed<N>/episodes.csv` (every training episode), `evaluations.csv` (test return every 5k steps), `losses.csv` (losses, alpha, entropy) and `models/sac_seed<N>.pt` |
| `random_baseline.py` | `config.py` | `results/random_baseline.csv` |
| `evaluate.py` | `models/sac_seed<N>.pt` | `results/final_evaluation.csv` and `videos/sac_hopper.mp4` |
| `sensitivity.py` | `config.py` | the same files as `train.py`, for runs named like `sac_learning_rate0.001_seed0` |
| `robustness.py` | `models/sac_seed<N>.pt` | `results/robustness.csv` |
| `plot_results.py` | everything in `results/` | `figures/fig1_learning_curves.png` to `fig5_robustness.png` |

Running a script again overwrites its old files. Folders are created automatically.

## Output

Everything is saved inside the `code` folder:

```
code/
├── results/   csv logs: one folder per run + final_evaluation, random_baseline, robustness
├── models/    trained weights (sac_seed0.pt, ...)
├── figures/   plots for the report
└── videos/    sac_hopper.mp4
```

## Implementation notes

- **Random warm-up.** The first 10,000 steps use random actions so the replay buffer starts with varied data.
- **Falls vs. time limit.** Only a real fall (`terminated`) is stored as "done". When an episode is
  cut at 1000 steps (`truncated`) the agent still bootstraps from the next state, because the state is not
  actually terminal.
- **Twin critics.** The smaller of two Q estimates is used, which reduces overestimation.
- **Automatic alpha.** The entropy temperature is learned so the policy entropy stays near `-action_dim`.
- **No reward shaping.** The default reward is kept so scores are comparable with published results.

## References

1. Haarnoja et al., *Soft Actor-Critic Algorithms and Applications*, arXiv:1812.05905, 2018.
2. Gymnasium documentation, Hopper: https://gymnasium.farama.org/environments/mujoco/hopper/
