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
        normalized_inventory = self.inventory / self.config["max_inventory"]

        return [
            normalized_inventory,
            390 - self.minute,
            self.call,
            self.put,
            self._get_moneyness(),
            self._get_delta(),
            self._get_recent_return(),
            self._get_realized_volatility(),




    def _get_info(self):

        return {
            "minute": self.minute,
            "cash": self.cash,
            "inventory": self.inventory,
            "portfolio_value": self._get_PV()
        }

    def reset(self, seed=None):
        super().reset(seed=seed)
        config = self.config

        self.current_step = 0

        self.stock_price = config["initial_stock_price"]
        self.tau = config["time_to_expiry_years"]

        self.cash = config["initial_cash"]
        self.inventory = config["initial_inventory"]

        self.history = []
        self.trades = []

        self.current_step = 0
        self.minute = 0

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

        self.stock_path = [self.stock_price]

        for step in range(self.num_steps):

            self.stock_path.append(
                simulate_stock_price(
                    self.stock_path[-1],
                    config,
                    stock_rng
                )
            )

        terminal_tau = max(
            self.tau - self.num_steps * self.mature_step,
            0.0
        )

        _, self.mu = arrival_parameters(config)

        terminal_call, _ = black_scholes(
            self.stock_path[-1],
            config["strike"],
            terminal_tau,
            config["risk_free_rate"],
            config["annual_volatility"]
        )

        self.informed = InformedTraders(
            V=terminal_call,
            rng=signal_rng,
            sig=config["signal"]
        )

        self.call, self.put = black_scholes(
            self.stock_price,
            config["strike"],
            self.tau,
            config["risk_free_rate"],
            config["annual_volatility"]
        )

        self.possible_prices, self.possible_values, self.probabilities = _get_terminal_values(5000, self.stock_price, terminal_tau, particle_rng, config)
        self.old_likelihoods = _get_public_likelihoods(
            self.possible_prices,
            self.stock_price,
            0,
            config
        )

        self.initial_likelihoods = (self.old_likelihoods.copy())

        self.log_prior = np.log(self.probabilities)

        self.log_order_flow = np.zeros_like(self.possible_values, dtype=float)

        self.initial_pv = self._get_portfolio_value()

        self.bid, self.ask = strategy(self.call, config)

        self._update_market_state()

        return self._get_obs(), self._get_info()

    def step(self, action):
        config = self.config
        initial_pv = self._get_PV()

        self.current_step += 1
        self.minute = self.current_step * self.dt

        nu, spread_mult = action

        self.bid, self.ask = hybrid_quotes(
            nu,
            self.minute,
            self.S_t,
            self.C,
            self.inventory,
            self.tau,
            self.possible_values,
            self.probabilities,
            self.bid,
            self.ask,
            self.mu,
            spread_mult,
            config
        )

    def _update_market_state(self):

    def _get_PV(self):
        return self.cash + self.multiplier * self.inventory * self.C
    def _get_moneyness(self):
        strike = self.config["strike_price"]
        vol = self.config["annual_volatility"]
        denom = vol * np.sqrt(max(self.tau, 1e-8))
        std_moneyness = np.clip(np.log(self.stock_price / strike) / denom, -5.0, 5.0)

        return std_moneyness

    def _get_delta(self):
        S_t = self.config["stock_price"]
        sig = self.config["annual_volatility"]
        tau = self.config["time_to_expiry_years"]

        d_1 = (math.log(S_t/K) + (r + sig**2/2)*tau ) / (sig*math.sqrt(tau))

        return norm.cdf(d_1)

    def _get_recent_return(self, window=10):

        t = self.current_step

        if t == 0:
            return 0.0

        start = max(0, t - window)

        recent_return = np.log(self.stock_price / self.stock_path[start])

        return recent_return

    def _get_realized_volatility(self, window=20):

        t = self.current_step

        if t < 2:
            return self.config["annual_volatility"]

        start = max(0, t - window)

        prices = np.array(self.stock_path[start:t + 1])

        returns = np.diff(np.log(prices))

        step_vol = np.std(returns, ddof=1)

        steps_per_year = (self.config["trading_days_per_year"] * 390 / self.dt)

        annual_vol = (step_vol * np.sqrt(steps_per_year))

        return annual_vol






