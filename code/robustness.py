"""
Robustness tests: how well do the trained agents cope with a changed environment?

Changes one thing at a time (see config.ROBUSTNESS):
  mass_scale - heavier / lighter robot
  friction_scale - more slippery / more grippy ground
  obs_noise - noisy sensors
  action_noise - imperfect motors
Saves results/robustness.csv with one row per (test, value, seed).
"""

import pandas as pd
from config import CONFIG, MODELS_DIR, RESULTS_DIR, ROBUSTNESS, ROBUSTNESS_EPISODES
from hopper_env import RobustnessWrapper, make_env
from evaluate import evaluate_policy, load_agent

if __name__ == "__main__":
    rows = []
    for seed in CONFIG["seeds"]:
        agent = load_agent(MODELS_DIR / f"sac_seed{seed}.pt", make_env(CONFIG["env_id"]))

        for test, values in ROBUSTNESS.items():
            for value in values:
                # a fresh environment for every setting, so changes never add up
                env = RobustnessWrapper(make_env(CONFIG["env_id"]), **{test: value})
                env.reset(seed=20_000 + seed)
                returns = evaluate_policy(agent, env, ROBUSTNESS_EPISODES)
                env.close()

                rows.append({"test": test, "value": value, "seed": seed, "mean_return": returns.mean()})
                print(f"seed {seed} | {test} = {value:<5} | return {returns.mean():7.1f}")

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "robustness.csv", index=False)
