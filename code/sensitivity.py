"""
Hyperparameter sensitivity: retrains SAC with one setting changed at a time.

Runs train in parallel, PARALLEL_RUNS at a time (set in config.py), each in its
own process. Runs that already have a saved model are skipped, so if the script
stops halfway you can just start it again.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed

from config import CONFIG, MODELS_DIR, PARALLEL_RUNS, SENSITIVITY, SENSITIVITY_SEEDS
from train import train


def run_name(param, value, seed):
    return f"sac_{param}{value}_seed{seed}"


def run_one(param, value, seed):
    # Trains a single run with one hyperparameter changed
    config = dict(CONFIG)   # copy, so the defaults are not changed
    config[param] = value
    train(config, run_name(param, value, seed), seed)


if __name__ == "__main__":
    jobs = [(param, value, seed)
            for param, values in SENSITIVITY.items()
            for value in values
            for seed in SENSITIVITY_SEEDS]

    # the model is only saved at the end of training, so it marks a finished run
    todo = [job for job in jobs if not (MODELS_DIR / f"{run_name(*job)}.pt").exists()]
    print(f"{len(jobs) - len(todo)} runs already done, training {len(todo)}, {PARALLEL_RUNS} at a time")

    with ProcessPoolExecutor(max_workers=PARALLEL_RUNS) as pool:
        futures = {pool.submit(run_one, *job): run_name(*job) for job in todo}
        for future in as_completed(futures):
            # report each run as it ends; one failed run does not stop the others
            try:
                future.result()
                print(f"finished {futures[future]}")
            except Exception as error:
                print(f"FAILED {futures[future]}: {error}")
