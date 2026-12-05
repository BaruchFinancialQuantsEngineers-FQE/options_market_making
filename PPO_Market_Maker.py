#!/usr/bin/env python
# coding: utf-8

# In[14]:


import gymnasium as gym
import numpy as np
import torch
from torch import nn
from scipy.stats import norm



class MarketMaker(nn.Module):
    def __init__(self, n_obs):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(n_obs, 16),
            nn.Tanh(),
            nn.Linear(16, 64),
            nn.Tanh()
        )

        self.actor = nn.Linear(64, 2)
        self.critic = nn.Linear(64, 1)
        self.log_std= nn.Parameter(torch.full((2,), -0.5))

    def forward(self, obs):
        features = self.model(obs)

        actor = self.actor(features)
        critic = self.critic(features)


        return actor, critic

    def act(self, obs):

        means, values = self.forward(obs)

        sig = self.log_std.exp()

        actor_dist = torch.distributions.Normal(means, sig)
        raw_action = actor_dist.sample()

        log_probs = actor_dist.log_prob(raw_action)
        log_prob = log_probs.sum(dim=-1)

        action = torch.tanh(raw_action)

        scale_nu = (action[...,0] + 1.0) / 2.0
        scale_spread_mult = (action[...,1] + 1.0) / 2

        nu = scale_nu                      
        spread_mult = 0.5 + (scale_spread_mult) * 1.5    

        env_action = torch.stack((nu, spread_mult), dim=-1)


        return env_action, raw_action, log_prob, values

    def evaluate_action(self, obs, action):
        means, values = self.forward(obs)           
        sig = self.log_std.exp()
        actor_dist = torch.distributions.Normal(means, sig)
        log_probs = actor_dist.log_prob(raw_action)
        log_prob = log_probs.sum(dim=-1)

        return log_prob, values.squeeze(-1)





# In[ ]:




