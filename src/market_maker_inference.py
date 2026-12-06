#!/usr/bin/env python
# coding: utf-8

# In[2]:


from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
import matplotlib.pyplot as plt
import src.market_maker_env
from src.market_maker_env import MarketMakingEnv, config
from src.PPO_Market_Maker import MarketMaker


PROJECT_DIR = Path(market_maker_env.__file__).resolve().parent
CHECKPOINT = PROJECT_DIR / "ppo_market_maker_50iter.pt"

print(CHECKPOINT)
print("Checkpoint exists:", CHECKPOINT.is_file())

def run_day(env, seed, choose_action):
    obs, info = env.reset(seed=seed)
    initial_value = float(info["portfolio_value"])

    while True:
        obs, _, terminated, truncated, info = env.step(choose_action(obs))
        if terminated or truncated:
            return float(info["portfolio_value"]) - initial_value


def main(days=20, initial_seed=2000):

    if days < 1:
        raise ValueError("must be at least 1")

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    policy = MarketMaker(checkpoint["n_obs"])
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()

    @torch.inference_mode()
    def ppo_action(obs):
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
        mean, _ = policy(obs_tensor)
        scaled = (torch.tanh(mean) + 1.0) / 2.0
        return torch.stack((scaled[0], 0.5 + 1.5 * scaled[1])).numpy()

    fixed_action = np.array([config["nu"], config["spread_mult"]], dtype=np.float32)

    env = MarketMakingEnv(config)
    results = []

    try:
        if env.observation_space.shape != (checkpoint["n_obs"],):
            raise ValueError("Checkpoint observation size does not match the environment")

        for seed in range(initial_seed, initial_seed + days):
            ppo_pnl = run_day(env, seed, ppo_action)
            fixed_pnl = run_day(env, seed, lambda obs: fixed_action)
            difference = ppo_pnl - fixed_pnl
            results.append((seed, ppo_pnl, fixed_pnl, difference))
            print(
                f"Seed {seed} | PPO ${ppo_pnl:,.2f} | "
                f"Fixed ${fixed_pnl:,.2f} | Difference ${difference:+,.2f}",
                flush=True,
            )
    finally:
        env.close()

    seeds, ppo_pnls, fixed_pnls, differences = np.asarray(results).T
    rows = np.arange(len(seeds))
    mean_difference = differences.mean()

    print(f"Mean paired PnL difference: {mean_difference:+,.2f} USD")
    print(f"Days PPO beat fixed: {(differences > 0).sum()}/{len(seeds)}")

    fig, (ax_pnl, ax_diff) = plt.subplots(
        1, 2, figsize=(12, 7), sharey=True, layout="constrained"
    )

    ax_pnl.hlines(
        rows,
        np.minimum(fixed_pnls, ppo_pnls),
        np.maximum(fixed_pnls, ppo_pnls),
        color="lightgray",
    )
    ax_pnl.scatter(fixed_pnls, rows, color="tab:orange", label="Fixed AS + GM")
    ax_pnl.scatter(ppo_pnls, rows, color="tab:blue", label="PPO")
    ax_pnl.set_yticks(rows, labels=seeds.astype(int))
    ax_pnl.invert_yaxis()
    ax_pnl.set(
        title="Closing PnL by seed", xlabel="Closing PnL ($)", ylabel="Simulation seed")
    ax_pnl.legend()

    ax_diff.plot(differences, rows, marker="o", linestyle="-", color="tab:blue", label="Difference (PPO - Fixed)")
    ax_diff.axvline(mean_difference, color="black", linestyle="--", label=f"Mean difference: {mean_difference:+,.2f} USD")
    ax_diff.set(title="Paired PnL difference", xlabel="PPO minus fixed AS + GM ($)")
    ax_diff.legend()

    for ax in (ax_pnl, ax_diff):
        ax.axvline(0, color="gray", linewidth=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.25)

    plt.show()


if __name__ == "__main__":
    main(days=1)


# In[ ]:




