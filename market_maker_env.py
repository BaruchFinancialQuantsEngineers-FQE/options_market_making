#!/usr/bin/env python
# coding: utf-8

# In[3]:


import gymnasium as gym
from gymnasium import spaces
from scipy.stats import norm
from collections import deque
import numpy as np
from market_making_agent import (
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
    avellaneda_stoikov,
    hybrid_quote,
    resting_sizes,
    _get_likelihoods,
    _get_uninformed_likelihoods,
    arrival_types,
    execute_special_order
)



class MarketMakingEnv(gym.Env):
    def __init__(self, config):
        super().__init__()

        self.config = config.copy()

        self.num_steps = config["num_steps"]
        self.dt = config["step_minutes"]
        self.multiplier = config["contract_multiplier"]

        self.mature_step = (self.dt / 390) / 365

        self.total_rate = (config["arrival_rate"] + config["customer_arrival"])

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape = (2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(16,), dtype=np.float32) # enter |obs vector| once done




    def _get_obs(self):

        config = self.config

        option_scale = max(self.initial_call, 1e-8)
        cash_scale = max(self.initial_cash, 1e-8)
        vol_scale = max(self.annual_vol, 1e-8)
        spread_scale = max(config["half_spread"], 1e-8)

        normalized_inventory = self.inventory / max(config["max_inventory"], 1)

        time_remaining = 1 - self.current_step / self.num_steps


        obs = np.array([
            normalized_inventory,
            self.cash / cash_scale,
            time_remaining,
            self.call / option_scale,
            self._get_moneyness(),
            self._get_delta(),
            self._get_recent_return() * 1000,
            self._get_realized_volatility() / vol_scale,
            (self.gm_fair_value - self.call) / option_scale,
            (self.gm_fair_value - self.public_fair_value) / option_scale,
            np.sqrt(self.belief_variance()) / option_scale,
            self._get_posterior_informed(),
            self._get_order_flow(),
            self._get_trade_intensity(),
            self._get_as_hfspread() / spread_scale,
            self._get_gm_hfspread() / spread_scale
        ], dtype=np.float32)

    return obs




    def _get_info(self):

        pv = self._get_PV()

        return {
            "minute": self.minute,
            "cash": self.cash,
            "inventory": self.inventory,
            "portfolio_value": pv,
            "PnL": pv - self.initial_pv,
            "total_fills": len(self.trades)
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        config = self.config

        self.stock_price = config["initial_stock_price"]
        self.tau = config["time_to_expiry_years"]
        self.annual_vol = config["annual_volatility"]

        self.cash = config["initial_cash"]
        self.initial_cash = config["initial_cash"]
        self.inventory = config["initial_inventory"]

        self.history = []
        self.trades = []
        self.order_flow = []
        self.informed_estimates = deque(maxlen=20)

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

        self.initial_call = self.call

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

        self.initial_pv = self._get_PV()

        self.bid, self.ask = strategy(self.call, config)

        self._update_market_state()

        return self._get_obs(), self._get_info()


    def step(self, action):

        config = self.config

        if self.current_step >= self.num_steps:
            raise RuntimeError("Episode finished, call reset()")

        initial_pv = self._get_PV()



        nu, spread_mult = self.action_choice(action)

        self.bid, self.ask = hybrid_quote(
            nu,
            self.minute,
            self.stock_price,
            self.call,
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

        bid_rs, ask_rs = resting_sizes(self.cash, self.inventory, self.bid, config)

        self._record_history(bid_size=bid_rs, ask_size=ask_rs)

        p_buy, p_sell = _get_likelihoods(
            self.possible_values,
            self.bid,
            self.ask,
            self.mu,
            self.call,
            config
        )

        u_buy, u_sell, _ = _get_uninformed_likelihoods(
            self.bid,
            self.ask,
            self.call,
            config
        )

        customers = (
            arrival_types(self.arrival_rng, config)
            if self.total_rate > 0
            else []
        )

        times = np.sort(self.arrival_rng.uniform(0.0, self.dt, size=len(customers)))

        last_fill_time = 0.0

        for arrival_time, customer in zip(times, customers):

            if customer == "uninformed":

                draw = self.arrival_rng.random()

                if draw < u_buy:

                    order = {
                        "position": "buy",
                        "price": self.ask,
                        "quantity": config["quote_size"]
                    }

                elif draw < u_buy + u_sell:

                    order = {
                        "position": "sell",
                        "price": self.bid,
                        "quantity": config["quote_size"]
                    }

                else:
                    order = None

            else:

                order = self.informed.fill_order(
                    self.bid,
                    self.ask,
                    config["kyle_beta"],
                    config["max_size"]
                )

            if order is None:
                continue

            customer_buys = order["position"] == "buy"

            available = (
                ask_rs if customer_buys else bid_rs
            )

            if available < 1:
                continue

            order["quantity"] = min(
                order["quantity"],
                available
            )

            self.cash, self.inventory, executed = (
                execute_special_order(
                    self.cash,
                    self.inventory,
                    order,
                    config
                )
            )

            if not executed:
                continue

            self.order_flow.append({
                "minute": (self.current_step * self.dt + arrival_time),
                "customer_buys": customer_buys,
                "quantity": sum(trade["quantity"] for trade in executed)
            })

            fill_rate = self.total_rate * (
                p_buy * (ask_rs > 0)
                + p_sell * (bid_rs > 0)
            )

            self.log_order_flow -= fill_rate * (
                arrival_time - last_fill_time
            )

            side_probability = (
                p_buy if customer_buys else p_sell
            )

            pre_fill_probs = _get_combined_beliefs(self.log_prior, self.log_order_flow, self.initial_likelihoods, self.old_likelihoods)

            uninformed_probability = (u_buy if customer_buys else u_sell)

            informed_estimate = self._get_informed_probability(side_probability, uninformed_probability, pre_fill_probs)

            self.informed_estimates.append(informed_estimate)

            with np.errstate(divide="ignore"):

                self.log_order_flow += np.log(side_probability)

            last_fill_time = arrival_time

            for trade in executed:

                if customer_buys:
                    ask_rs -= trade["quantity"]

                else:
                    bid_rs -= trade["quantity"]

                trade["minute"] = (
                    self.current_step * self.dt
                    + arrival_time
                )

                trade["source"] = customer

                self.trades.append(trade)

            self.current_step += 1
            self.minute = self.current_step * self.dt

        fill_rate = self.total_rate * (p_buy * (ask_left > 0) + p_sell * (bid_left > 0))

        self.log_order_flow -= fill_rate * (self.dt - last_fill_time)

        self.probabilities = _get_combined_beliefs(
            self.log_prior,
            self.log_order_flow,
            self.initial_likelihoods,
            self.old_likelihoods
        )

        self.current_step += 1

        self.minute = self.current_step * self.dt

        self.stock_price = self.stock_path[
            self.current_step
        ]

        self.tau = max(
            self.tau - self.mature_step,
            0.0
        )

        self._update_market_state()

        final_pv = self._get_PV()

        reward = final_pv - initial_pv

        terminated = self.current_step >= self.num_steps

        truncated = False

        if terminated:
            self._record_history(bid_size=0, ask_size=0)

        return (
            self._get_obs(),
            float(reward),
            terminated,
            truncated,
            self._get_info()
        )


    def _record_history(self, bid_size=0, ask_size=0):

        pv = self._get_PV()

        pnl = pv - self.initial_pv

        is_close = (self.current_step == self.num_steps)

        self.history.append({
            "gm_fair_value": self.gm_fair_value,
            "public_fair_value": self.public_fair_value,
            "ess": (
                np.nan if is_close
                else 1.0 / np.sum(self.probabilities**2)
            ),
            "belief_variance": (
                np.nan if is_close
                else self.belief_variance()
            ),
            "minute": self.current_step * self.dt,
            "stock_price": self.stock_price,
            "tau": self.tau,
            "call_value": self.call,
            "put_value": self.put,
            "bid": self.bid,
            "ask": self.ask,
            "spread": self.ask - self.bid,
            "cash": self.cash,
            "inventory": self.inventory,
            "portfolio_value": pv,
            "P&L": pnl,
            "bid_size": bid_size,
            "ask_size": ask_size
        })

    def belief_variance(self):
        if self.current_step >= self.num_steps:
            return 0.0

        return np.dot(self.probabilities, (self.possible_values - self.gm_fair_value)**2)


    def _update_market_state(self):

        config = self.config

        self.call, self.put = black_scholes(
            self.stock_price,
            config["strike"],
            self.tau,
            config["risk_free_rate"],
            config["annual_volatility"]
        )

        if self.current_step == self.num_steps:

            self.public_fair_value = self.call
            self.gm_fair_value = self.call

            self.bid = np.nan
            self.ask = np.nan

            return

        new_likelihoods = _get_public_likelihoods(
            self.possible_prices,
            self.stock_price,
            self.current_step,
            config
        )

        self.probabilities = _get_combined_beliefs(
            self.log_prior,
            self.log_order_flow,
            self.initial_likelihoods,
            new_likelihoods
        )

        self.old_likelihoods = new_likelihoods

        public_probs = _update_public_beliefs(
            np.full(len(self.possible_values), 1 / len(self.possible_values)),
            self.initial_likelihoods,
            self.old_likelihoods
        )

        self.public_fair_value = np.dot(self.possible_values, public_probs)

        self.gm_fair_value = np.dot(self.possible_values, self.probabilities)


    def _get_PV(self):
        return self.cash + self.multiplier * self.inventory * self.call

    def _get_moneyness(self):
        strike = self.config["strike"]
        vol = self.config["annual_volatility"]
        denom = max(vol * np.sqrt(max(self.tau, 0.0),1e-8))
        std_moneyness = np.log(self.stock_price / strike) / denom

        return float(np.clip(std_moneyness, -5.0, 5.0))

    def _get_delta(self):

        S_t = self.stock_price
        K = self.config["strike"]
        r = self.config["risk_free_rate"]
        sig = self.config["annual_volatility"]
        tau = self.tau

        if tau <= 0:
            if S_t == K:
                return 0.5
            return float(S_t > K)

        if sig <= 0:
            discounted_strike = K * np.exp(-r * tau)
            if S_t == discounted_strike:
                return 0.5
            return float(S_t > discounted_strike)

        d_1 = (np.log(S_t / K) + (r + sig**2 / 2) * tau) / (sig * np.sqrt(tau))

        return float(norm.cdf(d_1))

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

    def _get_informed_probability(self, side_likelihood, uninformed_likelihood, probabilities):

        total_probability = np.dot(probabilities, side_likelihood)

        if total_probability <= 1e-12:
            return self.mu

        informed_component = (total_probability - (1 - self.mu) * uninformed_likelihood)

        posterior = (informed_component / total_probability)

        return float(np.clip(posterior, 0.0, 1.0))

    def _get_posterior_informed(self):

        if len(self.informed_estimates) == 0:
            return self.mu

        return float(np.mean(self.informed_estimates))

    def _get_order_flow(self, window=20):
        now = self.current_step * self.dt
        recent_trades = [
            trade for trade in self.order_flow
            if now - window <= trade["minute"] < now
        ]

        buy_volume = sum(
            trade["quantity"]
            for trade in recent_trades
            if trade["customer_buys"]
        )

        sell_volume = sum(
            trade["quantity"]
            for trade in recent_trades
            if not trade["customer_buys"]
        )

        total_volume = buy_volume + sell_volume

        if total_volume == 0:
            return 0.0

        return (buy_volume - sell_volume) / total_volume

    def _get_trade_intensity(self, window=20):

        now = self.current_step * self.dt

        elapsed = min(now, window)

        if elapsed == 0:
            return 0.0

        recent_trades = [
            trade for trade in self.order_flow
            if now - window <= trade["minute"] < now
        ]

        return len(recent_trades) / elapsed

    def _get_as_hfspread(self):
        if self.current_step >= self.mum_steps:
            return 0.0

        bid, ask = avellaneda_stoikov(self.minute, self.stock_price, self.call, self.inventory, self.tau, self.config)

        return (ask - bid)/2

    def _get_gm_hfspread(self):
        if self.current_step >= self.mum_steps:
            return 0.0
        bid, ask = hybrid_quote(1.0, self.current_step * self.dt, self.stock_price, self.call, self.inventory, self.tau, self.possible_values, self.probabilities, self.bid, self.ask, self.mu, 1.0, self.config)

        return (ask - bid)/2


    def action_choice(self, action):

        action = np.asarray(action, dtype=np.float64)

        if action.shape != (2,) or not np.all(np.isfinite(action)):
            raise ValueError("Invalid action")

        action = np.clip(action, -1.0, 1.0)

        nu = (action[0] + 1.0) / 2.0

        spread_mult = 0.5 + 1.5 * (action[1] + 1.0) / 2.0

        return float(nu), float(spread_mult)

