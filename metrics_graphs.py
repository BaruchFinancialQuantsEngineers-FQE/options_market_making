#!/usr/bin/env python
# coding: utf-8

# In[12]:


import matplotlib.pyplot as plt
from market_maker_env import config, MarketMakingEnv
import numpy as np

action = np.array([
    config["nu"],
    config["spread_mult"]
], dtype=np.float64)
env = MarketMakingEnv(config)
obs, info = env.reset(seed=42)
observations = [obs.copy()]
observations = [obs.copy()]

for step in range(config["num_steps"]):

    obs, reward, terminated, truncated, info  = env.step(action)

    assert obs.shape == (16,)
    assert np.all(np.isfinite(obs))
    assert env.observation_space.contains(obs)

    observations.append(obs.copy())

    if terminated or truncated:
        break

observations = np.array(observations)

feature_names = [
    "Normalized inventory",
    "Scaled cash",
    "Fraction of day remaining",
    "Scaled call value",
    "Standardized moneyness",
    "Call delta",
    "Recent return × 1,000",
    "Scaled realized volatility",
    "GM fair value − call value (scaled)",
    "GM fair value − public fair value (scaled)",
    "Posterior standard deviation (scaled)",
    "Estimated probability of informed trading",
    "Order flow imbalance",
    "Trade intensity",
    "AS half-spread (scaled)",
    "GM half-spread (scaled)",
]

plt.style.use('dark_background')
fig, axes = plt.subplots(
    4, 4,
    figsize=(18, 12)
)

for i, ax in enumerate(axes.flat):

    ax.plot(observations[:, i])
    ax.set_title(feature_names[i])
    ax.set_xlabel("Step")
    ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()


# In[ ]:




