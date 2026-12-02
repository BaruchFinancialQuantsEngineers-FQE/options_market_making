#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import gymnasium as gym
from gymnasium import spaces
import numpy as npfrom market_making_agent import (
    simulate_day,
    config,
    simulate_stock_price,
    arrival_parameters,
    black_scholes,
    InformedTraders,
    _get_terminal_values,
    _get_public_likelihoods,
    _get_combined_beliefs,
    _update_public_beliefs,
    strategy,
    hybrid_quote,
    resting_sizes,
    _get_likelihoods,
    _get_uninformed_likelihoods,
    arrival_types,
    execute_special_order
)



class MarketMakingEnv(gym.env):
    def __init__(self, config):
        super().__init__()

        self.config = config.copy()

        self.num_steps = config["num_steps"]
        self.dt = config["step_minutes"]
        self.multiplier = config["contract_multiplier"]

        self.mature_step = (self.dt / 390) / 365

        self.total_rate = (config["arrival_rate"] + config["customer_arrival"])

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape = (2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(num_metrics,), dtype=np.float32)




    def _get_obs(self):

    def _get_info(self):

    def reset(self):
        super().reset(seed=seed)
        config = self.config

        self.current_step = 0

        self.stock_price = config["initial_stock_price"]
        self.tau = config["time_to_expiry_years"]

        self.cash = config["initial_cash"]
        self.inventory = config["initial_inventory"]

        self.history = []
        self.trades = []

        if seed is None:
            seed = int(
                self.np_random.integers(0, 2**32)
            )

        seed_sequence = np.random.SeedSequence(seed)

        seeds = seed_sequence.spawn(4)

        stock_rng = np.random.default_rng(seeds[0])
        particle_rng = np.random.default_rng(seeds[1])

        self.arrival_rng = np.random.default_rng(seeds[2])
        signal_rng = np.random.default_rng(seeds[3])

    def step(self, action):

