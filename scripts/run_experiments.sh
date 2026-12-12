#!/usr/bin/env bash
# Runs every training experiment used in the report.
# Each line in the job list is one training run. They are run in parallel with
# xargs (we used 9 at a time on an M2 Pro, each run uses one CPU thread).
# The whole thing took a bit over an hour for us.
#
# usage: bash scripts/run_experiments.sh [number_of_parallel_jobs]

set -e
cd "$(dirname "$0")/.."
PARALLEL_JOBS=${1:-9}
PYTHON=${PYTHON:-python}
export PYTHONWARNINGS=ignore
mkdir -p logs

JOBS=$(cat <<'EOF'
--algo sac --seed 0 --total-steps 300000 --run-name sac_main_seed0
--algo sac --seed 1 --total-steps 300000 --run-name sac_main_seed1
--algo sac --seed 2 --total-steps 300000 --run-name sac_main_seed2
--algo td3 --seed 0 --total-steps 300000 --run-name td3_main_seed0
--algo td3 --seed 1 --total-steps 300000 --run-name td3_main_seed1
--algo td3 --seed 2 --total-steps 300000 --run-name td3_main_seed2
--algo sac --env-id Walker2d-v4 --seed 0 --total-steps 300000 --run-name sac_walker2d_seed0
--algo sac --seed 0 --total-steps 200000 --learning-rate 1e-4 --run-name sac_lr1e-4_seed0
--algo sac --seed 1 --total-steps 200000 --learning-rate 1e-4 --run-name sac_lr1e-4_seed1
--algo sac --seed 0 --total-steps 200000 --learning-rate 1e-3 --run-name sac_lr1e-3_seed0
--algo sac --seed 1 --total-steps 200000 --learning-rate 1e-3 --run-name sac_lr1e-3_seed1
--algo sac --seed 0 --total-steps 200000 --fixed-alpha --alpha 0.05 --run-name sac_alpha0.05_seed0
--algo sac --seed 1 --total-steps 200000 --fixed-alpha --alpha 0.05 --run-name sac_alpha0.05_seed1
--algo sac --seed 0 --total-steps 200000 --fixed-alpha --alpha 0.2 --run-name sac_alpha0.2_seed0
--algo sac --seed 1 --total-steps 200000 --fixed-alpha --alpha 0.2 --run-name sac_alpha0.2_seed1
--algo sac --seed 0 --total-steps 200000 --gamma 0.95 --run-name sac_gamma0.95_seed0
--algo sac --seed 1 --total-steps 200000 --gamma 0.95 --run-name sac_gamma0.95_seed1
--algo sac --seed 0 --total-steps 200000 --gamma 0.999 --run-name sac_gamma0.999_seed0
--algo sac --seed 1 --total-steps 200000 --gamma 0.999 --run-name sac_gamma0.999_seed1
--algo sac --seed 0 --total-steps 200000 --batch-size 64 --run-name sac_batch64_seed0
--algo sac --seed 1 --total-steps 200000 --batch-size 64 --run-name sac_batch64_seed1
--algo sac --seed 0 --total-steps 200000 --normalize-observations --run-name sac_obsnorm_seed0
--algo sac --seed 1 --total-steps 200000 --normalize-observations --run-name sac_obsnorm_seed1
EOF
)

export PYTHON
echo "$JOBS" | xargs -P "$PARALLEL_JOBS" -L 1 bash scripts/run_one.sh

# random policy baseline (no training needed)
"$PYTHON" random_baseline.py --episodes 100

# extra experiment added later: SAC trained with domain randomisation (random mass + friction per episode)
"$PYTHON" train.py --algo sac --seed 0 --total-steps 300000 --randomize-physics --run-name sac_randomized_seed0 > logs/sac_randomized_seed0.log 2>&1 &
"$PYTHON" train.py --algo sac --seed 1 --total-steps 300000 --randomize-physics --run-name sac_randomized_seed1 > logs/sac_randomized_seed1.log 2>&1 &
wait

# ablation: what happens if the time limit is treated as a terminal state
"$PYTHON" train.py --algo sac --seed 0 --total-steps 200000 --timeout-as-terminal --run-name sac_timeoutterminal_seed0 > logs/sac_timeoutterminal_seed0.log 2>&1 &
"$PYTHON" train.py --algo sac --seed 1 --total-steps 200000 --timeout-as-terminal --run-name sac_timeoutterminal_seed1 > logs/sac_timeoutterminal_seed1.log 2>&1 &
wait

# evaluation, robustness tests and plots
"$PYTHON" evaluate.py --episodes 50
"$PYTHON" robustness.py --episodes 10 --workers 6
"$PYTHON" robustness.py --episodes 10 --workers 2 --models "models/sac_randomized_seed*_final.pt" --output results/robustness_randomized.csv
"$PYTHON" plot_results.py
