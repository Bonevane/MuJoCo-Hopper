# Teaching a Hopper to Hop: Soft Actor-Critic on MuJoCo

CS-368 Reinforcement Learning, Semester Project (SEECS, NUST)

We train a one-legged robot (Gymnasium's `Hopper-v4`) to hop forward as fast as it can without falling over.
Our main algorithm is **Soft Actor-Critic (SAC)**, written from scratch in PyTorch. We also wrote **TD3** from
scratch to have a second actor-critic method to compare against, and a random policy as the lower bound.

Besides the main training runs, the repo contains everything for the analysis in the report:
hyperparameter sweeps, robustness tests in modified versions of the environment and a quick check that the
same SAC settings also work on `Walker2d-v4`.

## Results at a glance

Final policies, deterministic, 50 test episodes per seed (`results/final_evaluation.csv`):

| Agent | Test return (mean ± std over seeds) | Episodes without a fall | Training time per run |
| --- | --- | --- | --- |
| **SAC (ours)**, 3 seeds | **3083 ± 329** | 86% | ~26 min |
| TD3 (ours), 3 seeds | 1704 ± 1165 | 41% | ~16 min |
| Random policy, 100 episodes | 18 ± 18 | 0% | n/a |
| SAC on Walker2d-v4, 1 seed | 3534 ± 505 | 98% | ~26 min |
| SAC + domain randomisation, 2 seeds | 2219 (1430 / 3008) | 50% | ~22 min |

Domain randomisation (random mass ×0.75–1.25 and friction ×0.7–1.3 every episode) lowers the peak score but more
than doubles the return when friction or mass is off by 25%. See Section 5.4 of the report.

All Hopper runs use 300k environment steps. SAC passed a return of 2000 after 128k steps on average (all seeds),
TD3 after 185k (2 of 3 seeds). Figures are in `figures/` and the full analysis is in `report/report.pdf`.

![learning curves](figures/fig1_learning_curves.png)

## Repository layout

```
.
├── src/
│   ├── networks.py        actor (Gaussian + deterministic) and Q networks
│   ├── replay_buffer.py   numpy ring buffer, optional observation normalisation on sampling
│   ├── sac.py             Soft Actor-Critic (twin critics, auto-tuned alpha)
│   ├── td3.py             TD3 (twin critics, delayed actor, target policy smoothing)
│   └── utils.py           seeding, running mean/std, evaluation, PerturbedEnv wrapper
├── train.py               trains one agent, logs csv files, saves checkpoints
├── random_baseline.py     random policy baseline
├── evaluate.py            50-episode evaluation of trained models, video / filmstrip recording
├── robustness.py          evaluates trained policies with changed mass, friction, gravity and noise
├── plot_results.py        makes all figures and summary tables
├── scripts/
│   ├── run_experiments.sh every training run from the report (runs in parallel)
│   ├── run_one.sh         helper used by the script above
│   └── build_docs.sh      turns the report html into pdf with headless Chrome
├── results/               csv logs of every run + summary tables (already included)
├── models/                trained weights (final and best checkpoint of the main runs)
├── figures/               all plots (svg + png)
├── videos/                mp4s of the trained SAC agents (and the stuck TD3 seed)
├── report/                report source (html), report.pdf and report.docx (Word version)
└── slides/                slides.pptx (PowerPoint) and slides.pdf
```

## Setup

We used Python 3.12 on macOS (Apple M2 Pro, CPU only). Any OS that MuJoCo supports should work.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`gymnasium[mujoco]` pulls in the official `mujoco` bindings, so there is no separate MuJoCo install.
You will see a deprecation warning saying `Hopper-v4` is out of date. We kept v4 because it is the version named
in the project handout. `export PYTHONWARNINGS=ignore` hides the warning.

## Reproducing our results

**1. Train a single agent** (about 25 minutes on one CPU core):

```bash
python train.py --algo sac --seed 0
```

Useful flags: `--total-steps`, `--learning-rate`, `--gamma`, `--tau`, `--batch-size`, `--alpha` with
`--fixed-alpha`, `--normalize-observations`, `--env-id Walker2d-v4`, `--algo td3`. Run `python train.py -h` for the
full list. Logs go to `results/<run-name>/` and weights to `models/<run-name>_final.pt` / `_best.pt`.

**2. Run every experiment from the report** (27 training runs, about 9 CPU-hours, roughly 1.5 hours with 9 in parallel):

```bash
bash scripts/run_experiments.sh 9
```

The number is how many runs go at the same time, so lower it on a laptop with fewer cores.

**3. Evaluate, test robustness and make the plots:**

```bash
python evaluate.py --episodes 50
python robustness.py --episodes 10 --workers 6
python plot_results.py
```

The domain-randomised models are tested separately:

```bash
python robustness.py --models "models/sac_randomized_seed*_final.pt" --output results/robustness_randomized.csv
```

**4. Watch the agent:**

```bash
python evaluate.py --models models/sac_main_seed0_final.pt --video videos/sac_hopper.mp4
```

Since the csv logs and trained models are already in the repo, you can skip straight to step 3 or 4.

**5. Rebuild the report pdf** (needs Google Chrome and the Google Sans font). The slides are a normal PowerPoint file, export them to pdf from PowerPoint:

```bash
bash scripts/build_docs.sh
```

## Implementation notes

- **Time limits vs. falling over.** The replay buffer only stores `terminated` as "done". When an episode ends
  because of the 1000-step time limit (`truncated`) we still bootstrap from the next state, since the state itself
  is not terminal. We also ran the wrong version as an ablation (`--timeout-as-terminal`): it lowered the return after
  200k steps from 2271 to 1849 (2 seeds), a smaller effect than we expected but in the expected direction.
- **Warm-up.** The first 10,000 steps use uniformly random actions to fill the buffer before any updates.
- **Tanh squashing.** SAC samples from a Gaussian and squashes with `tanh`, and the log-probability includes the
  `log(1 - tanh(u)^2)` correction from the SAC paper.
- **Entropy temperature.** `alpha` is learned (in log space) towards a target entropy of `-action_dim = -3`.
- **Observation normalisation** is optional (`--normalize-observations`). Raw observations go in the buffer and
  are normalised at sampling time, so old samples always use the latest statistics.
- Each run uses a single CPU thread (`torch.set_num_threads(1)`). For 256x256 networks this was faster than the
  M2 GPU via MPS, and it lets us run many seeds in parallel.

## Team

| Member | Contributions |
| --- | --- |
| Member 1 (Rafay Ahmad) | SAC implementation, training pipeline, hyperparameter sweeps, report sections 3-4 |
| Member 2 (Subhan Khalid) | TD3 + baselines, robustness tests, plotting, report sections 1-2 and 5-6, slides |

## References

1. T. Haarnoja, A. Zhou, P. Abbeel, S. Levine. *Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a
   Stochastic Actor.* ICML 2018.
2. T. Haarnoja et al. *Soft Actor-Critic Algorithms and Applications.* arXiv:1812.05905, 2018.
3. S. Fujimoto, H. van Hoof, D. Meger. *Addressing Function Approximation Error in Actor-Critic Methods.* ICML 2018.
4. Gymnasium documentation, MuJoCo Hopper environment. https://gymnasium.farama.org/environments/mujoco/hopper/
5. E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IROS 2012.
