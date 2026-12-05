#!/usr/bin/env python
# coding: utf-8

# In[3]:


from pathlib import Path
import gymnasium as gym
import numpy as np
import torch

from market_maker_env import MarketMakingEnv, config
from PPO_Market_Maker import MarketMaker


CHECKPOINT = (Path(__file__).resolve().parent/ "checkpoints"/ "ppo_market_maker_50iter.pt")


def run_day(env, seed, choose_action):
    obs, info = env.reset(seed=seed)
    initial_value = float(info["portfolio_value"])

    while True:
        obs, _, terminated, truncated, info = env.step(choose_action(obs))
        if terminated or truncated:
            return float(info["portfolio_value"]) - initial_value


def main():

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

    fixed_action = np.array(
        [config["nu"], config["spread_mult"]], dtype=np.float32
    )

    env = MarketMakingEnv(config)
    differences = []

    try:
        for seed in range(1000, 1000 + days):
            ppo_pnl = run_day(env, seed, ppo_action)
            fixed_pnl = run_day(env, seed, lambda obs: fixed_action)
            difference = ppo_pnl - fixed_pnl
            differences.append(difference)
            print(
                f"Seed {seed} | PPO ${ppo_pnl:,.2f} | "
                f"Fixed ${fixed_pnl:,.2f} | Difference ${difference:+,.2f}",
                flush=True,
            )
    finally:
        env.close()

    differences = np.asarray(differences)
    print(f"Mean paired PnL difference: ${differences.mean():+,.2f}")
    print(f"Days PPO beat fixed: {(differences > 0).sum()}/{len(differences)}")


if __name__ == "__main__":
    main(days=1)


# In[ ]:




