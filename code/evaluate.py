import numpy as np
import pandas as pd
from sac.agent import SACAgent
from config import CONFIG, FINAL_EVAL_EPISODES, MODELS_DIR, RESULTS_DIR, VIDEOS_DIR
from hopper_env import make_env


def evaluate_policy(agent, env, episodes):
    # Runs `episodes` number of test episodes and returns an array of their returns
    returns = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done, total = False, 0.0
        while not done:
            obs, reward, terminated, truncated, _ = env.step(agent.select_action(obs, deterministic=True))
            total += reward
            done = terminated or truncated
        returns.append(total)
    return np.array(returns)


def load_agent(path, env):
    # Builds an agent with the right sizes for `env` and loads saved weights
    agent = SACAgent(env.observation_space.shape[0], env.action_space.shape[0], CONFIG)
    agent.load(path)
    return agent


def record_video(agent, path):
    # Plays one episode and saves it as an mp4
    import imageio

    env = make_env(CONFIG["env_id"], render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    frames, done = [env.render()], False
    while not done:
        obs, _, terminated, truncated, _ = env.step(agent.select_action(obs, deterministic=True))
        frames.append(env.render())
        done = terminated or truncated
    env.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=env.metadata.get("render_fps", 125))
    print(f"saved video to {path}")


if __name__ == "__main__":
    env = make_env(CONFIG["env_id"])
    rows = []
    for seed in CONFIG["seeds"]:
        path = MODELS_DIR / f"sac_seed{seed}.pt"
        agent = load_agent(path, env)
        env.reset(seed=10_000 + seed)
        returns = evaluate_policy(agent, env, FINAL_EVAL_EPISODES)
        rows.append({"seed": seed, "mean_return": returns.mean(), "std_return": returns.std()})
        print(f"seed {seed}: {returns.mean():.1f} +- {returns.std():.1f}")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "final_evaluation.csv", index=False)
    print(f"SAC over seeds: {df.mean_return.mean():.1f} +- {df.mean_return.std():.1f}")

    # record the video with the seed that scored highest in the test above
    best_seed = int(df.loc[df.mean_return.idxmax(), "seed"])
    print(f"recording video with the best seed ({best_seed})")
    best = MODELS_DIR / f"sac_seed{best_seed}.pt"
    record_video(load_agent(best, env), VIDEOS_DIR / "sac_hopper.mp4")
