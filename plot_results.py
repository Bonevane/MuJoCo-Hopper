"""
Makes every figure and summary table used in the report and slides.

Reads the csv logs from results/ and writes:
    figures/*.svg and figures/*.png
    results/summary_main.csv          final performance + convergence speed of SAC / TD3
    results/summary_sensitivity.csv   final performance of every hyperparameter setting

usage: python plot_results.py
"""

import glob
import json
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

RESULTS_DIR = "results"
FIGURES_DIR = "figures"

# colours picked to match the Material 3 style we used in the report
COLORS = {
    "sac": "#6D4BD8",      # violet (primary)
    "td3": "#E8603C",      # coral
    "random": "#79747E",   # neutral grey
    "teal": "#00897B",
    "amber": "#E8A100",
    "pink": "#C2185B",
}
SERIES = [COLORS["sac"], COLORS["teal"], COLORS["amber"], COLORS["pink"]]

plt.rcParams.update({
    "font.family": "Google Sans",
    "font.size": 11,
    "axes.titlesize": 12.5,
    "axes.titleweight": "normal",
    "axes.labelsize": 11,
    "axes.labelcolor": "#49454F",
    "axes.edgecolor": "#CAC4D0",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E7E0EC",
    "grid.linewidth": 0.8,
    "xtick.color": "#49454F",
    "ytick.color": "#49454F",
    "legend.frameon": False,
    "figure.dpi": 110,
    "savefig.bbox": "tight",
    "svg.fonttype": "none",  # keep text as text so the report font is used
})


def save(fig, name):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, f"{name}.svg"))
    fig.savefig(os.path.join(FIGURES_DIR, f"{name}.png"), dpi=200)
    plt.close(fig)
    print("saved", name)


def load_evaluations(prefix, max_step=None):
    """Returns a list of evaluation dataframes, one per seed, for runs starting with prefix."""
    frames = []
    for run_dir in sorted(glob.glob(os.path.join(RESULTS_DIR, f"{prefix}_seed*"))):
        path = os.path.join(run_dir, "evaluations.csv")
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            continue  # run hasn't started logging yet
        df = pd.read_csv(path)
        if max_step is not None:
            df = df[df.step <= max_step]
        if len(df):
            frames.append(df)
    return frames


def stack_metric(frames, column="mean_return"):
    """Lines up runs on the same steps and returns (steps, matrix [seeds x steps])."""
    shortest = min(len(f) for f in frames)
    steps = frames[0].step.values[:shortest]
    values = np.stack([f[column].values[:shortest] for f in frames])
    return steps, values


def final_performance(frames, last_n=5):
    """Average of the last few evaluations of each seed (so one lucky eval doesn't count)."""
    return np.array([f.mean_return.values[-last_n:].mean() for f in frames])


def steps_to_threshold(frame, threshold):
    reached = frame[frame.mean_return >= threshold]
    return int(reached.step.iloc[0]) if len(reached) else np.nan


def plot_mean_band(ax, frames, color, label, smooth=1):
    steps, values = stack_metric(frames)
    if smooth > 1:
        values = pd.DataFrame(values.T).rolling(smooth, min_periods=1).mean().values.T
    mean, std = values.mean(axis=0), values.std(axis=0)
    ax.plot(steps / 1000, mean, color=color, lw=2.2, label=label)
    ax.fill_between(steps / 1000, mean - std, mean + std, color=color, alpha=0.18, lw=0)


def random_baseline():
    with open(os.path.join(RESULTS_DIR, "random_baseline.json")) as f:
        return json.load(f)


# ---------------------------------------------------------------------------


def figure_learning_curves():
    sac, td3 = load_evaluations("sac_main"), load_evaluations("td3_main")
    random_stats = random_baseline()

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    plot_mean_band(ax, sac, COLORS["sac"], "SAC (ours)")
    plot_mean_band(ax, td3, COLORS["td3"], "TD3")
    ax.axhline(random_stats["mean_return"], color=COLORS["random"], ls="--", lw=1.5, label="Random policy")
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("Evaluation return")
    ax.set_title("Evaluation return, mean ± std over 3 seeds", loc="left")
    ax.legend(loc="upper left")

    ax = axes[1]
    for i, frame in enumerate(sac):
        ax.plot(frame.step / 1000, frame.mean_return, color=SERIES[i], lw=1.6, label=f"SAC seed {i}")
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_title("SAC: individual seeds", loc="left")
    ax.legend(loc="lower right")
    save(fig, "fig1_learning_curves")


def figure_training_episodes():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
    for ax, algo, title in ((axes[0], "sac", "SAC"), (axes[1], "td3", "TD3")):
        for i, run_dir in enumerate(sorted(glob.glob(os.path.join(RESULTS_DIR, f"{algo}_main_seed*")))):
            episodes = pd.read_csv(os.path.join(run_dir, "episodes.csv"))
            smoothed = episodes["return"].rolling(20, min_periods=1).mean()
            ax.plot(episodes.step / 1000, episodes["return"], color=SERIES[i], alpha=0.12, lw=0.6)
            ax.plot(episodes.step / 1000, smoothed, color=SERIES[i], lw=1.8, label=f"seed {i}")
        ax.set_title(f"{title}: training episode returns (20-episode moving average)", loc="left")
        ax.set_xlabel("Environment steps (thousands)")
        ax.legend(loc="upper left")
    axes[0].set_ylabel("Episode return")
    save(fig, "fig2_training_episodes")


def figure_sac_diagnostics():
    stats = [pd.read_csv(os.path.join(d, "training_stats.csv"))
             for d in sorted(glob.glob(os.path.join(RESULTS_DIR, "sac_main_seed*")))]
    td3_stats = [pd.read_csv(os.path.join(d, "training_stats.csv"))
                 for d in sorted(glob.glob(os.path.join(RESULTS_DIR, "td3_main_seed*")))]
    panels = [
        ("critic_loss", "Critic loss (sum of both Q losses)", True),
        ("q_value", "Mean Q value on sampled batch", False),
        ("alpha", "Entropy temperature alpha", True),
        ("entropy", "Policy entropy estimate", False),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
    for ax, (column, title, log_scale) in zip(axes, panels):
        for i, df in enumerate(stats):
            ax.plot(df.step / 1000, df[column].rolling(5, min_periods=1).mean(), color=SERIES[i], lw=1.5,
                    label=f"SAC seed {i}")
        if column in ("critic_loss", "q_value"):
            for i, df in enumerate(td3_stats):
                ax.plot(df.step / 1000, df[column].rolling(5, min_periods=1).mean(), color=COLORS["td3"],
                        lw=1.1, alpha=0.6, ls="--", label="TD3" if i == 0 else None)
        if column == "entropy":
            ax.axhline(-3, color=COLORS["random"], ls=":", lw=1.4, label="target entropy (-3)")
            ax.set_ylim(-3.6, 0.5)  # the first few thousand steps start way higher, cut them off
        if log_scale:
            ax.set_yscale("log")
        ax.set_title(title, loc="left", fontsize=11.5)
        ax.set_xlabel("Steps (thousands)")
    axes[0].legend(fontsize=9)
    axes[3].legend(fontsize=9)
    fig.tight_layout()
    save(fig, "fig3_sac_diagnostics")


SENSITIVITY_GROUPS = [
    ("Learning rate", [("sac_lr1e-4", "1e-4"), ("sac_main", "3e-4 (default)"), ("sac_lr1e-3", "1e-3")]),
    ("Entropy temperature", [("sac_main", "auto-tuned (default)"), ("sac_alpha0.05", "fixed 0.05"),
                             ("sac_alpha0.2", "fixed 0.2")]),
    ("Discount factor gamma", [("sac_gamma0.95", "0.95"), ("sac_main", "0.99 (default)"),
                               ("sac_gamma0.999", "0.999")]),
    ("Batch size", [("sac_batch64", "64"), ("sac_main", "256 (default)")]),
    ("Observation normalisation", [("sac_main", "off (default)"), ("sac_obsnorm", "running mean/std")]),
    ("Time-limit handling", [("sac_main", "bootstrap at time-out (default)"),
                             ("sac_timeoutterminal", "time-out as terminal")]),
]


def figure_sensitivity():
    fig, axes = plt.subplots(2, 4, figsize=(17, 7), layout="constrained")
    rows = []
    for ax, (group, settings) in zip(axes.flat, SENSITIVITY_GROUPS):
        other_colors = iter([COLORS["teal"], COLORS["td3"]])
        for prefix, label in settings:
            # the default setting is always violet so it's easy to spot in every panel
            color = COLORS["sac"] if "default" in label else next(other_colors)
            # only seeds 0 and 1 and the first 200k steps, so every setting gets the same budget
            frames = load_evaluations(prefix, max_step=200_000)[:2]
            if not frames:
                continue
            plot_mean_band(ax, frames, color, label, smooth=3)
            final = final_performance(frames)
            rows.append({"group": group, "setting": label, "final_mean": round(final.mean(), 1),
                         "final_std": round(final.std(), 1), "seeds": len(frames),
                         "steps_to_2000": np.nanmean([steps_to_threshold(f, 2000) for f in frames])})
        ax.set_title(group, loc="left")
        ax.set_xlabel("Steps (thousands)")
        ax.legend(loc="upper left", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Evaluation return")

    # last panel: summary of every setting as a bar chart
    summary = pd.DataFrame(rows)
    ax = axes.flat[6]
    axes.flat[7].remove()  # the bar chart gets two cells
    ax.remove()
    ax = fig.add_subplot(2, 4, (7, 8))
    short_names = {"Learning rate": "lr", "Entropy temperature": "alpha", "Discount factor gamma": "gamma",
                   "Batch size": "batch", "Observation normalisation": "obs norm",
                   "Time-limit handling": "time-out"}
    labels = [f"{short_names[r.group]} = {r.setting.replace(' (default)', '')}" for r in summary.itertuples()]
    is_default = summary.setting.str.contains("default")
    bar_colors = [COLORS["sac"] if d else "#B9A8F0" for d in is_default]
    y = np.arange(len(summary))
    ax.barh(y, summary.final_mean, xerr=summary.final_std, color=bar_colors, height=0.65,
            error_kw={"ecolor": "#49454F", "lw": 1, "capsize": 2})
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title("Final return (last 25k steps)", loc="left")
    ax.set_xlabel("Return")
    save(fig, "fig4_sensitivity")
    summary.to_csv(os.path.join(RESULTS_DIR, "summary_sensitivity.csv"), index=False)


PERTURBATION_LABELS = {
    "mass_scale": "Body mass multiplier",
    "friction_scale": "Friction multiplier",
    "gravity_scale": "Gravity multiplier",
    "observation_noise": "Observation noise (std)",
    "action_noise": "Action noise (std)",
}


def figure_robustness():
    path = os.path.join(RESULTS_DIR, "robustness.csv")
    if not os.path.exists(path):
        print("no robustness.csv yet, skipping")
        return
    df = pd.read_csv(path)
    randomized_path = os.path.join(RESULTS_DIR, "robustness_randomized.csv")
    if os.path.exists(randomized_path):
        df = pd.concat([df, pd.read_csv(randomized_path)])
    lines = [("sac", "SAC", COLORS["sac"]), ("td3", "TD3", COLORS["td3"]),
             ("sac_randomized", "SAC + domain randomisation", COLORS["teal"])]

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.3), sharey=True)
    for ax, (perturbation, label) in zip(axes, PERTURBATION_LABELS.items()):
        part = df[df.perturbation == perturbation]
        for algo, name, color in lines:
            grouped = part[part.algo == algo].groupby("value").mean_return
            if grouped.ngroups == 0:
                continue
            mean, std = grouped.mean(), grouped.std()
            ax.plot(mean.index, mean.values, "o-", color=color, lw=2, ms=4.5, label=name)
            ax.fill_between(mean.index, mean - std, mean + std, color=color, alpha=0.13, lw=0)
        default = 0.0 if "noise" in perturbation else 1.0
        ax.axvline(default, color=COLORS["random"], ls=":", lw=1.2)
        ax.set_xlabel(label)
    axes[0].set_ylabel("Return (mean over seeds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "fig5_robustness")

    # small table for the report: average return in each perturbation family
    table = df.groupby(["perturbation", "algo"]).mean_return.mean().unstack().round(0)
    table.to_csv(os.path.join(RESULTS_DIR, "summary_robustness.csv"))
    print(table.to_string())


def figure_final_comparison():
    path = os.path.join(RESULTS_DIR, "final_evaluation.csv")
    if not os.path.exists(path):
        print("no final_evaluation.csv yet, skipping")
        return
    df = pd.read_csv(path)
    final = df[df.checkpoint == "final"]
    random_stats = random_baseline()
    names = ["Random", "TD3", "SAC"]
    per_seed = [np.array([random_stats["mean_return"]]),
                final[final.algo == "td3"].mean_return.values,
                final[final.algo == "sac"].mean_return.values]
    means = [p.mean() for p in per_seed]
    stds = [random_stats["std_return"], per_seed[1].std(), per_seed[2].std()]

    fig, ax = plt.subplots(figsize=(6, 2.6))
    colors = [COLORS["random"], COLORS["td3"], COLORS["sac"]]
    ax.barh(names, means, xerr=stds, color=colors, height=0.6,
            error_kw={"ecolor": "#49454F", "lw": 1.2, "capsize": 3})
    for i, values in enumerate(per_seed[1:], start=1):
        ax.scatter(values, [i] * len(values), color="white", edgecolor="#1D1B20", zorder=3, s=22)
    for i, m in enumerate(means):
        ax.text(m + max(means) * 0.02 + stds[i], i, f"{m:.0f}", va="center", fontsize=10.5, color="#1D1B20")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Average return over 50 test episodes (final policy)")
    ax.set_xlim(0, max(means) * 1.25)
    save(fig, "fig6_final_comparison")


def figure_walker_and_randomized():
    walker = load_evaluations("sac_walker2d")
    randomized = load_evaluations("sac_randomized")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3))
    ax = axes[0]
    if walker:
        frame = walker[0]
        ax.plot(frame.step / 1000, frame.mean_return, color=COLORS["teal"], lw=2, label="SAC, seed 0")
        ax.fill_between(frame.step / 1000, frame.mean_return - frame.std_return,
                        frame.mean_return + frame.std_return, color=COLORS["teal"], alpha=0.18, lw=0)
    ax.set_title("Scalability: SAC on Walker2d-v4 (same settings)", loc="left")
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("Evaluation return")
    ax.legend(loc="upper left")

    ax = axes[1]
    plot_mean_band(ax, load_evaluations("sac_main")[:2], COLORS["sac"], "SAC (normal training)")
    if randomized:
        plot_mean_band(ax, randomized, COLORS["teal"], "SAC + domain randomisation")
    ax.set_title("Hopper-v4: effect of domain randomisation (2 seeds)", loc="left")
    ax.set_xlabel("Environment steps (thousands)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig7_walker_and_randomized")


def summary_table():
    random_stats = random_baseline()
    rows = []
    for algo in ("sac", "td3"):
        frames = load_evaluations(f"{algo}_main")
        final = final_performance(frames)
        best = np.array([f.mean_return.max() for f in frames])
        # stability: how much the eval return jumps around in the second half of training
        second_half_std = np.array([f.mean_return.values[len(f) // 2:].std() for f in frames])
        wall = np.array([f.wall_time.values[-1] / 60 for f in frames])
        row = {"algo": algo.upper(), "final_mean": final.mean(), "final_std": final.std(),
               "best_mean": best.mean(), "second_half_std": second_half_std.mean(), "minutes": wall.mean()}
        for threshold in (1000, 2000, 3000):
            hits = [steps_to_threshold(f, threshold) for f in frames]
            row[f"steps_to_{threshold}"] = np.nanmean(hits) if not all(np.isnan(hits)) else np.nan
            row[f"seeds_reached_{threshold}"] = int(np.sum(~np.isnan(hits)))
        rows.append(row)
    rows.append({"algo": "Random", "final_mean": random_stats["mean_return"], "final_std": random_stats["std_return"]})
    table = pd.DataFrame(rows).round(1)
    table.to_csv(os.path.join(RESULTS_DIR, "summary_main.csv"), index=False)
    print(table.to_string())


if __name__ == "__main__":
    figure_learning_curves()
    figure_training_episodes()
    figure_sac_diagnostics()
    figure_sensitivity()
    figure_robustness()
    figure_final_comparison()
    figure_walker_and_randomized()
    summary_table()
