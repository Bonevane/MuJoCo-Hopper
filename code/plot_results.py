"""
Makes every figure for the report from the csv files in results/.

Run: python plot_results.py

  fig1_learning_curves.png -> test return vs. steps (mean +- std over seeds) + random baseline
  fig2_losses.png -> critic loss, actor loss, alpha and entropy during training
  fig3_final_comparison.png -> final SAC return vs. random policy
  fig4_sensitivity.png -> learning curves for each hyperparameter setting
  fig5_robustness.png -> return when mass, friction or noise is changed
"""

import matplotlib
matplotlib.use("Agg")  # save files only, no window

import matplotlib.pyplot as plt
import pandas as pd
from config import CONFIG, FIGURES_DIR, RESULTS_DIR, ROBUSTNESS, SENSITIVITY, SENSITIVITY_SEEDS
from sensitivity import run_name


def load_runs(names, file_name):
    # Reads results/<name>/<file_name> for every run that exists and stacks them
    frames = []
    for name in names:
        path = RESULTS_DIR / name / file_name
        if path.exists():
            frames.append(pd.read_csv(path).assign(run=name))
    return pd.concat(frames) if frames else None


def plot_mean_std(ax, df, column, label, color=None):
    # Plots the mean over runs at every step, with a +-1 std band
    stats = df.groupby("step")[column].agg(["mean", "std"]).fillna(0)
    ax.plot(stats.index, stats["mean"], label=label, color=color)
    ax.fill_between(stats.index, stats["mean"] - stats["std"], stats["mean"] + stats["std"], alpha=0.2, color=color)


def random_baseline_mean():
    path = RESULTS_DIR / "random_baseline.csv"
    return pd.read_csv(path)["return"].mean() if path.exists() else None


def save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=150)
    plt.close(fig)
    print(f"saved figures/{name}")


def main_runs():
    return [f"sac_seed{s}" for s in CONFIG["seeds"]]


def plot_learning_curves():
    df = load_runs(main_runs(), "evaluations.csv")
    if df is None:
        return print("skip fig1: no training results")
    fig, ax = plt.subplots(figsize=(7, 4))
    plot_mean_std(ax, df, "mean_return", f"SAC ({df.run.nunique()} seeds)")
    if (random_mean := random_baseline_mean()) is not None:
        ax.axhline(random_mean, color="gray", linestyle="--", label="random policy")
    ax.set(xlabel="environment steps", ylabel="test return", title="Hopper-v4: learning curve")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "fig1_learning_curves.png")


def plot_losses():
    df = load_runs(main_runs(), "losses.csv")
    if df is None:
        return print("skip fig2: no loss logs")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, column in zip(axes.flat, ["critic_loss", "actor_loss", "alpha", "entropy"]):
        plot_mean_std(ax, df, column, column)
        ax.set(xlabel="environment steps", title=column.replace("_", " "))
        ax.grid(alpha=0.3)
    save(fig, "fig2_losses.png")


def plot_final_comparison():
    sac_path = RESULTS_DIR / "final_evaluation.csv"
    random_mean = random_baseline_mean()
    if not sac_path.exists() or random_mean is None:
        return print("skip fig3: run evaluate.py and random_baseline.py first")
    sac = pd.read_csv(sac_path)["mean_return"]
    random_std = pd.read_csv(RESULTS_DIR / "random_baseline.csv")["return"].std()

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["Random", "SAC"], [random_mean, sac.mean()], yerr=[random_std, sac.std()],
                  capsize=6, color=["gray", "tab:blue"])
    ax.bar_label(bars, fmt="%.0f", padding=3)
    ax.set(ylabel="test return", title="Final performance")
    save(fig, "fig3_final_comparison.png")


def plot_sensitivity():
    params = list(SENSITIVITY)
    fig, axes = plt.subplots(1, len(params), figsize=(5 * len(params), 4), squeeze=False)
    found = False
    for ax, param in zip(axes[0], params):
        # reference: the default runs, using the same seeds as the sweep
        default = load_runs([f"sac_seed{s}" for s in SENSITIVITY_SEEDS], "evaluations.csv")
        if default is not None:
            plot_mean_std(ax, default, "mean_return", f"{param} = {CONFIG[param]} (default)")
        for value in SENSITIVITY[param]:
            df = load_runs([run_name(param, value, s) for s in SENSITIVITY_SEEDS], "evaluations.csv")
            if df is not None:
                plot_mean_std(ax, df, "mean_return", f"{param} = {value}")
                found = True
        ax.set(xlabel="environment steps", ylabel="test return", title=param)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    if not found:
        plt.close(fig)
        return print("skip fig4: run sensitivity.py first")
    save(fig, "fig4_sensitivity.png")


def plot_robustness():
    path = RESULTS_DIR / "robustness.csv"
    if not path.exists():
        return print("skip fig5: run robustness.py first")
    df = pd.read_csv(path)
    tests = list(ROBUSTNESS)
    fig, axes = plt.subplots(1, len(tests), figsize=(4 * len(tests), 3.5), sharey=True)
    for ax, test in zip(axes, tests):
        stats = df[df.test == test].groupby("value")["mean_return"].agg(["mean", "std"]).fillna(0)
        ax.errorbar(stats.index, stats["mean"], yerr=stats["std"], marker="o", capsize=4)
        ax.set(xlabel=test, title=test.replace("_", " "))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test return")
    save(fig, "fig5_robustness.png")


if __name__ == "__main__":
    plot_learning_curves()
    plot_losses()
    plot_final_comparison()
    plot_sensitivity()
    plot_robustness()
