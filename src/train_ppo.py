#!/usr/bin/env python
# coding: utf-8

# In[2]:


from src.market_maker_env import MarketMakingEnv, config
from src.PPO_Market_Maker import MarketMaker
import torch
from torch import clamp
import numpy as np
from time import perf_counter
from pathlib import Path
import matplotlib.pyplot as plt


env = MarketMakingEnv(config)
n_obs = env.observation_space.shape[0]
torch.manual_seed(0)
agent = MarketMaker(n_obs)

optimizer = torch.optim.Adam(agent.parameters(), lr=3e-4)

def _get_data(env, agent, seed=None):
    obs, info = env.reset(seed=seed)
    opening_value = float(info["portfolio_value"])
    data = []

    while True:
        pre_obs = obs.copy()
        obs_tensor = torch.as_tensor(pre_obs, dtype=torch.float32)

        with torch.no_grad():
            action, raw_action, log_prob, values = agent.act(obs_tensor)

        next_obs, reward, terminated, truncated, info = env.step(action.cpu().numpy())
        data.append({
            "obs": pre_obs,
            "next_obs": next_obs.copy(),
            "raw_action": raw_action.cpu().numpy(),
            "old_log_prob": log_prob.item(),
            "value": values.item(),
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
        })

        if terminated or truncated:
            break
        obs = next_obs

    closing_pnl = float(info["portfolio_value"]) - opening_value

    spreads = np.asarray([row["spread"] for row in env.history], dtype=float)
    quoted_spreads = spreads[np.isfinite(spreads)]

    if quoted_spreads.size == 0:
        raise ValueError(f"No finite quoted spreads recorded for seed {seed}")

    mean_spread = float(quoted_spreads.mean())
    return data, closing_pnl, mean_spread


def compute_advantages(data, agent, gamma=0.99, lmbda=0.95):
    advantages = [0.0] * len(data)
    values = [0.0] * len(data)
    A_next = 0.0

    for t in range(len(data)-1, -1, -1):
        step = data[t]
        if step["terminated"]:
            V_next = 0.0

        elif step["truncated"]:
            next_obs = torch.as_tensor(step["next_obs"], dtype=torch.float32)
            with torch.no_grad():
                _, next_value = agent(next_obs)
            V_next = next_value.item()

        else:
            V_next = data[t+1]["value"]


        delta = step["reward"] + gamma*V_next - step["value"]
        A = delta + gamma*lmbda*A_next

        advantages[t] = A
        values[t] = A + step["value"]
        A_next = A

    return advantages, values


def actor_loss(new_log_probs, advantages, old_log_probs):

    ratio = torch.exp(new_log_probs - old_log_probs)
    unclip_obj = ratio*advantages
    clip_obj = ratio.clamp(0.8, 1.2) * advantages
    mini = torch.minimum(unclip_obj, clip_obj).mean()

    return -mini

def ppo_update(agent, optimizer, obs, raw_actions, old_log_probs, advantages, value_targets):
    new_log_probs, values = agent.evaluate_action(obs, raw_actions)

    policy_loss = actor_loss(new_log_probs, advantages, old_log_probs)
    value_loss = (values - value_targets).square().mean()
    loss = policy_loss + 0.5 * value_loss
    if not torch.isfinite(loss).item():
        raise RuntimeError("PPO loss is non-finite")

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
num_iterations = 50
days_per_iteration = 4
ppo_epochs = 2
minibatch_size = 256

episode_rewards = []
episode_pnls = []
episode_spreads = []
iteration_losses = []

for iteration in range(num_iterations):
    batch_steps = []
    batch_advantages = []
    batch_value_targets = []
    daily_rewards = []

    for day in range(days_per_iteration):
        seed = iteration * days_per_iteration + day
        day_steps, closing_pnl, mean_spread = _get_data(env, agent, seed=seed)

        day_advantages, day_value_targets = compute_advantages(day_steps, agent)

        batch_steps.extend(day_steps)
        batch_advantages.extend(day_advantages)
        batch_value_targets.extend(day_value_targets)
        episode_reward = sum(step["reward"] for step in day_steps)
        daily_rewards.append(episode_reward)
        episode_rewards.append(episode_reward)
        episode_pnls.append(closing_pnl)
        episode_spreads.append(mean_spread)

    obs = torch.as_tensor(np.stack([step["obs"] for step in batch_steps]), dtype=torch.float32)
    raw_actions = torch.as_tensor(np.stack([step["raw_action"] for step in batch_steps]), dtype=torch.float32)
    old_log_probs = torch.tensor([step["old_log_prob"] for step in batch_steps], dtype=torch.float32)
    advantages = torch.tensor(batch_advantages, dtype=torch.float32)
    value_targets = torch.tensor(batch_value_targets, dtype=torch.float32)

    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    with torch.no_grad():
        new_log_probs, _ = agent.evaluate_action(obs, raw_actions)
        ratio = torch.exp(new_log_probs - old_log_probs)
        torch.testing.assert_close(ratio, torch.ones_like(ratio), atol=1e-4, rtol=1e-4)

    minibatch_losses = []

    for _ in range(ppo_epochs):
        shuffled_indices = torch.randperm(len(batch_steps))

        for indices in shuffled_indices.split(minibatch_size):
            loss = ppo_update(
                agent,
                optimizer,
                obs[indices],
                raw_actions[indices],
                old_log_probs[indices],
                advantages[indices],
                value_targets[indices],
            )
            minibatch_losses.append(loss)

    iteration_losses.append(np.mean(minibatch_losses))

    print(
        f"Iteration {iteration + 1}/{num_iterations} | "
        f"steps={len(batch_steps)} | "
        f"mean daily reward={np.mean(daily_rewards):.4f}"
    )

episodes = np.arange(1, len(episode_rewards) + 1)
iterations = np.arange(1, len(iteration_losses) + 1)

fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")

axes[0, 0].plot(iterations, iteration_losses, color="tab:purple")
axes[0, 0].set(
    title="PPO loss",
    xlabel="Training iteration",
    ylabel="Mean minibatch loss",
)

axes[0, 1].plot(episodes, episode_rewards, color="tab:blue", alpha=0.65)
axes[0, 1].set(
    title="Reward per simulated day",
    xlabel="Episode",
    ylabel="Sum of step rewards",
)

axes[1, 0].plot(episodes, episode_pnls, color="tab:green", alpha=0.65)
axes[1, 0].axhline(0, color="gray", linestyle="--", linewidth=1)
axes[1, 0].set(
    title="Closing PnL per simulated day",
    xlabel="Episode",
    ylabel="Change in portfolio value",
)

axes[1, 1].plot(episodes, episode_spreads, color="tab:orange", alpha=0.65)
axes[1, 1].set(title="Average quoted spread per simulated day", xlabel="Episode", ylabel="Ask − bid (option price units)")

for ax in axes.flat:
    ax.grid(alpha=0.25)

plt.show()

checkpoint_path = Path("checkpoints") / "less_overfit_ppo.pt"
checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
torch.save({"n_obs": n_obs, "model_state_dict": agent.state_dict()},checkpoint_path)


# In[ ]:




