#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from market_maker_env import MarketMakerEnv, config
from PPO_Market_Maker import MarketMaker

env = MarketMakerEnv(config)
n_obs = env.observation_space.shape[0]
agent = MarketMaker(n_obs)

optimizer = torch.optim.Adam(agent.parameters(), lr=3e-4)

def _get_data(env, agent, seed=None):
    obs, _ = env.reset(seed=seed)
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
            "log_prob": log_prob.item(),
            "value": value.item(),
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
        })

        if terminated or truncated:
            break
        obs = next_obs

    return data


def advantages(data, agent, gamma=0.99, lmbda=0.95):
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

def clamp(x, min_v, max_v):
    return max(min_v, min(x, max_v))

def actor_loss(obs, agent, raw_actions, advantages, old_log_probs):

    new_log_probs, values = agent.evaluate_action(obs, raw_actions)
    ratio = torch.exp(new_log_probs - old_log_probs)
    unclip_obj = ratio*advantages
    clip_obj = clamp(ratio, 0.8, 1.2) * advantages
    mini = torch.minimum(unclip_obj, clip_obj).mean()

    return -mini

def ppo_update(agent, optimizer, obs, raw_actions, old_log_probs,
               advantages, value_targets):
    new_log_probs, values = agent.evaluate_action(obs, raw_actions)

    policy_loss = actor_loss(new_log_probs, old_log_probs, advantages)
    value_loss = (values - value_targets).square().mean()
    loss = policy_loss + 0.5 * value_loss

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()



