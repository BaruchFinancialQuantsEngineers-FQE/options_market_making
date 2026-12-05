#!/usr/bin/env python
# coding: utf-8

# In[3]:


from pathlib import Path
import torch
from torch import clamp
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from scipy.stats import norm
import gymnasium as gym
from gymnasium import spaces
from scipy.stats import norm
from collections import deque
import numpy as np

import torch
import torch.nn as nn
from math import isfinite
import math
from scipy.stats import norm
from scipy.special import logsumexp
from scipy.optimize import brentq
import numpy as np
import matplotlib.pyplot as plt


# In[6]:


config = {
    # Underlying stock
    "initial_stock_price": 100.0,
    "annual_drift": 0.0,
    "annual_volatility": 0.20,

    # Call option
    "strike": 100.0,
    "time_to_expiry_years": 30 / 365,
    "risk_free_rate": 0.0,
    "contract_multiplier": 100,
    "as_gamma": 0.1,

    # Simulation clock
    "num_steps": 390,
    "step_minutes": 1,
    "trading_days_per_year": 252,

    # Starting account and limits
    "initial_cash": 10000,
    "initial_inventory": 0,
    "max_inventory": 10,
    "quote_size": 1,
    "half_spread": 0.10,
    "base_fill_rate": 0.5,
    "fill_sensitivity": 5.0,

    # informed traders parameters
    "uninformed_sensitivity": 5.0,
    "arrival_rate": 0.05, #random.random(),
    "signal": 0.10,
    "kyle_beta": 10.0,
    "max_size": 1.0,

    # Other
    "nu": 1.0,
    "spread_mult": 1.0,
    "customer_arrival": 0.45, #random.random(),
    "seed": 42,
}

class InformedTraders:
    def __init__(self, V, rng, sig=0.4):
        # market value at end of day
        self.V = V 
        self.sig = sig
        self.rng = rng


    def _get_signal(self):
        error = self.rng.normal(0, self.sig)
        S = self.V + error

        return S


    def fill_order(self, bid, ask, beta, max_size=10):

        # checks
        if bid > ask:
            raise ValueError("bid must be less than or equal to ask")
        if beta < 0 or max_size < 1:
            raise ValueError("beta must be nonnegative; max_size must be positive")

        S = self._get_signal()


        if S > ask:
            position = "buy"
            price = ask
            edge = S - ask

        elif S < bid:
            position = "sell"
            price = bid
            edge = bid - S

        else:
            return None

        quantity = min(int(beta * edge), max_size)

        if quantity == 0:
            return None
        else:
            return {
                "position": position,
                "price": price,
                "quantity": quantity,
            }

def pnl(cash, mult, inventory, option_value, initial_cash):
    return (cash + mult*inventory*option_value) - initial_cash

def black_scholes(S_t, K, tau, r, sig):
    if tau <= 0:
        C = max(S_t - K, 0.0)
        P = max(K - S_t, 0.0)
        return C, P

    d_1 = (math.log(S_t/K) + (r + sig**2/2)*tau ) / (sig*math.sqrt(tau))
    d_2 = d_1 - sig*math.sqrt(tau)

    FV_C = S_t * norm.cdf(d_1) - K * math.exp(-r*tau) * norm.cdf(d_2)
    FV_P = K * math.exp(-r*tau) * norm.cdf(-d_2) - S_t * norm.cdf(-d_1)

    return FV_C, FV_P

def delta(option_0, option_f, stock_0, stock_f):
    return (option_f - option_0)/(stock_f - stock_0)

def simulate_stock_price(S_t, config, rng):
    mu = config["annual_drift"] 
    sig = config["annual_volatility"]
    dt = config["step_minutes"] / (390 * config["trading_days_per_year"])
    Z = rng.standard_normal()

    exp = (mu - (sig**2 / 2)) * dt + sig * math.sqrt(dt) * Z

    return S_t * math.exp(exp)

def strategy(C, config):
    hf = config["half_spread"]


    bid = max(C - hf, 0.0)
    ask = C + hf

    return bid, ask

def fill_simulator(C, bid, ask, config, rng):
    dt = config["step_minutes"]
    A = config["base_fill_rate"]
    k = config["fill_sensitivity"]

    distance_b = C - bid
    distance_a = ask - C

    lambda_b = A*math.exp(-k*distance_b)
    lambda_a = A*math.exp(-k*distance_a)

    p_bid = 1 - math.exp(-lambda_b*dt)
    p_ask = 1 - math.exp(-lambda_a*dt)

    bid_fill = rng.random() < p_bid
    ask_fill = rng.random() < p_ask

    return bid_fill, ask_fill

def resting_sizes(cash, inventory, bid, config):
    limit = config["max_inventory"]
    size = config["quote_size"]
    mult = config["contract_multiplier"]

    bid_size = max(0, min(size, limit - inventory))
    ask_size = max(0, min(size, limit + inventory))

    if bid > 0:
        affordable = max(0, math.floor(cash / (mult * bid)))
        bid_size = min(bid_size, affordable)

    return bid_size, ask_size
def execute_order(cash, inventory, bid, ask, bid_fill, ask_fill, config):
    size = config["quote_size"]
    mult = config["contract_multiplier"]
    lim = config["max_inventory"]
    executed = []

    if bid_fill and inventory + size <= lim and cash >= mult*size*bid:
        cash -= mult*size*bid
        inventory += size
        executed.append({"side": "buy", "price": bid,"quantity": size})


    if ask_fill and inventory - size >= -lim:
        cash += mult*size*ask
        inventory -= size
        executed.append({"side": "sell", "price": ask, "quantity": size})


    return cash, inventory, executed

def avellaneda_stoikov(time, S_t, C, inventory, tau, config):
    k = config["fill_sensitivity"]
    vol = config["annual_volatility"]
    r = config["risk_free_rate"]
    K = config["strike"]
    gamma = config["as_gamma"]

    d_1 = (math.log(S_t/K) + (r + vol**2/2)*tau) / (vol*math.sqrt(tau))
    delta = norm.cdf(d_1)

    sig = abs(delta) * S_t * vol

    session_time = config["num_steps"] * config["step_minutes"]
    remaining = max(session_time - time, 0.0)
    H = remaining / (390*config["trading_days_per_year"])

    r = C - inventory * gamma * sig**2 * H
    s = gamma * sig**2 * H + (2/gamma) * math.log1p(gamma/k)

    bid = max(r - s/2, 0.0)
    ask = max(r + s/2, 0.0)

    return bid, ask

def execute_special_order(cash, inventory, order, config):
    if order is None:
        return cash, inventory, []

    mult = config["contract_multiplier"]
    limit = config["max_inventory"]
    price = order["price"]

    quantity = min(order["quantity"], config["quote_size"])

    if order["position"] == "buy":
        quantity = min(quantity, limit + inventory)

        if quantity <= 0:
            return cash, inventory, []

        cash += mult * quantity * price
        inventory -= quantity
        bot_side = "sell"

    else:

        quantity = min(quantity, limit - inventory)

        if price > 0:
            affordable = math.floor(cash / (mult * price))
            quantity = min(quantity, affordable)

        if quantity <= 0:
            return cash, inventory, []

        cash -= mult * quantity * price
        inventory += quantity
        bot_side = "buy"

    executed = [{
        "side": bot_side,
        "price": price,
        "quantity": quantity,
    }]

    return cash, inventory, executed

def glosten_milgrom(P_vh, mu, v_h, v_l):
    P_buy_vh = mu + (1-mu)*0.5
    P_buy_vl = (1-mu)*0.5

    num = P_buy_vh * P_vh
    denom = num + P_buy_vl * (1-P_vh)
    P_vh_buy = num / denom

    p_b = P_vh_buy

    ask = p_b*v_h + (1-p_b)*v_l

    P_sell_vh = 1 - P_buy_vh
    P_sell_vl = 1 - P_buy_vl

    num_sell = P_sell_vh * P_vh
    den_sell = num_sell + P_sell_vl * (1-P_vh)
    P_vh_sell = num_sell/den_sell

    p_s = P_vh_sell

    bid = (1-p_s)*v_l + p_s*v_h

    return bid, ask, P_vh_buy, P_vh_sell

def generate_customer_order(true_value, bid, ask, mu, rng):

    if rng.random() < mu:
        if true_value > ask:
            return "buy"
        elif true_value < bid:
            return "sell"
        return None

    return rng.choice(["buy", "sell"])  

def _get_terminal_values(n, stock_price, terminal_tau, rng, config):
    """
    initializes bot's initial beliefs for each terminal value of the option
    each value is equal
    """

    H = (config["num_steps"] * config["step_minutes"] / (390 * config["trading_days_per_year"]))

    Z = rng.standard_normal(n)

    possible_prices = stock_price * np.exp((config["annual_drift"] - 0.5 * config["annual_volatility"]**2) * H + config["annual_volatility"] * np.sqrt(H) * Z)

    strike = config["strike"]
    rate = config["risk_free_rate"]
    vol = config["annual_volatility"]

    if terminal_tau <= 0:
        possible_values = np.maximum(possible_prices - strike, 0.0)
    else:
        discounted_strike = strike * np.exp(-rate * terminal_tau)
        if vol == 0:
            possible_values = np.maximum(possible_prices - discounted_strike, 0.0)
        else:
            vol_sqrt_tau = vol * np.sqrt(terminal_tau)
            d1 = (
                np.log(possible_prices / strike)
                + (rate + 0.5 * vol**2) * terminal_tau
            ) / vol_sqrt_tau
            d2 = d1 - vol_sqrt_tau
            possible_values = (
                possible_prices * norm.cdf(d1)
                - discounted_strike * norm.cdf(d2)
            )

    probabilities = np.full(n, 1.0 / n)
    probabilities = np.full(n, 1.0 / n)

    return possible_prices, possible_values, probabilities

def _get_likelihoods(possible_values, bid, ask, mu, C, config):

    possible_values = np.asarray(
        possible_values, dtype=float
    )

    beta = config["kyle_beta"]
    signal = config["signal"]

    if not 0 <= mu <= 1:
        raise ValueError("mu must be between 0 and 1")

    if bid > ask:
        raise ValueError("bid cannot exceed ask")

    if beta < 0 or signal < 0:
        raise ValueError("Invalid beta or signal")

    if beta == 0:
        p_buy = np.zeros_like(possible_values)
        p_sell = np.zeros_like(possible_values)

    else:
        buy_threshold = ask + 1 / beta
        sell_threshold = bid - 1 / beta

        if signal == 0:
            p_buy = (
                possible_values >= buy_threshold
            ).astype(float)

            p_sell = (
                possible_values <= sell_threshold
            ).astype(float)

        else:
            p_buy = norm.sf(
                buy_threshold,
                loc=possible_values,
                scale=signal
            )

            p_sell = norm.cdf(
                sell_threshold,
                loc=possible_values,
                scale=signal
            )

    u_buy, u_sell, u_none = (_get_uninformed_likelihoods(bid, ask, C, config))

    P_buy_v = mu*p_buy + (1-mu)*u_buy

    P_sell_v = mu*p_sell + (1-mu)*u_sell

    return P_buy_v, P_sell_v

def _get_uninformed_likelihoods(bid, ask, C, config):

    k = config["uninformed_sensitivity"]

    distance_buy = max(ask - C, 0.0)
    distance_sell = max(C - bid, 0.0)

    p_buy = 0.5 * np.exp(-k * distance_buy)
    p_sell = 0.5 * np.exp(-k * distance_sell)

    p_none = max(1 - p_buy - p_sell, 0.0)

    return p_buy, p_sell, p_none

def _get_gm_quotes(possible_values, probabilities, P_buy_v, P_sell_v, config):

    possible_values = np.asarray(possible_values)
    probabilities = np.asarray(probabilities)

    buy_weights = probabilities * P_buy_v
    sell_weights = probabilities * P_sell_v

    buy_denom = np.sum(buy_weights)
    sell_denom = np.sum(sell_weights)

    if buy_denom <= 0 or sell_denom <= 0:
        raise ValueError("Cannot condition on an impossible event")

    buy_probs = buy_weights / buy_denom
    sell_probs = sell_weights / sell_denom

    ask = np.dot(possible_values, buy_probs)
    bid = np.dot(possible_values, sell_probs)

    return bid, ask, buy_probs, sell_probs

def solve_gm_quotes(possible_values, probabilities, bid, ask, mu, C, config, tol=1e-6, max_iter=100):

    values = np.asarray(possible_values)
    probs = np.asarray(probabilities)

    fair_value = np.dot(values, probs)

    if mu == 0.0:
        return fair_value, fair_value

    lower = float(np.min(values))
    upper = float(np.max(values))

    if upper - lower < tol:
        return fair_value, fair_value

    # Ask pricing equation
    def ask_equation(a):

        p_buy, _ = _get_likelihoods(
            values, lower, a, mu, C, config
        )

        weights = probs * p_buy

        return np.dot(weights, values - a)

    # Bid pricing equation
    def bid_equation(b):

        _, p_sell = _get_likelihoods(
            values, b, upper, mu, C, config
        )

        weights = probs * p_sell

        return np.dot(weights, values - b)

    new_ask = brentq(
        ask_equation,
        fair_value,
        upper,
        xtol=tol,
        maxiter=max_iter
    )

    new_bid = brentq(
        bid_equation,
        lower,
        fair_value,
        xtol=tol,
        maxiter=max_iter
    )

    return new_bid, new_ask

def arrival_parameters(config):
    informed = config["arrival_rate"]
    uninformed = config["customer_arrival"]

    if not all(np.isfinite(rate) and rate >= 0 for rate in (informed, uninformed)):
        raise ValueError("Customer arrival rates must be finite and nonnegative")

    total_rate = informed + uninformed
    mu = informed / total_rate if total_rate > 0 else 0.0
    return total_rate, mu


def arrival_types(rng, config):
    total_rate, mu = arrival_parameters(config)
    if total_rate == 0:
        return []

    n_customers = rng.poisson(total_rate * config["step_minutes"])
    return [
        "informed" if rng.random() < mu else "uninformed"
        for i in range(n_customers)
    ]

def _get_public_likelihoods(possible_prices, stock_price, step, config):

    drift = config["annual_drift"]
    vol = config["annual_volatility"]

    remaining_steps = config["num_steps"] - step

    H = (remaining_steps * config["step_minutes"] / (390 * config["trading_days_per_year"]))

    if H <= 0:
        raise ValueError("Trading session has ended")

    mean = (math.log(stock_price) + (drift - 0.5 * vol**2) * H)

    std = vol * math.sqrt(H)

    log_likelihoods = norm.logpdf(
        np.log(possible_prices),
        loc=mean,
        scale=std
    )

    return log_likelihoods

def update_beliefs(probabilities, likelihood):

    weights = probabilities * likelihood
    denom = np.sum(weights)

    if denom <= 0:
        raise ValueError("Observed an impossible event")

    return weights / denom


def _update_public_beliefs(probabilities, old_likelihoods, new_likelihoods):

    with np.errstate(divide="ignore"):
        log_probs = np.log(probabilities)

    log_weights = (log_probs + new_likelihoods - old_likelihoods)

    log_weights -= logsumexp(log_weights)

    new_probabilities = np.exp(log_weights)

    return new_probabilities

def _get_combined_beliefs(log_prior, log_order_flow, initial_likelihoods, current_likelihoods):

    log_weights = (
        log_prior
        + log_order_flow
        + current_likelihoods
        - initial_likelihoods
    )

    normalizer = logsumexp(log_weights)

    if not np.isfinite(normalizer):
        raise ValueError("All particle weights vanished")

    return np.exp(log_weights - normalizer) 

def hybrid_quote(nu, time, S_t, C, inventory, tau, possible_values, probabilities, bid, ask, mu, spread_mult, config):

    if not 0.0 <= nu <= 1.0:
        raise ValueError("nu must be between 0 and 1")
    if not isfinite(spread_mult) or spread_mult < 0.0:
        raise ValueError("spread_multiplier must be finite and nonnegative")


    as_bid, as_ask = avellaneda_stoikov(time, S_t, C, inventory, tau, config)
    if not (0.0 <= as_bid <= as_ask and np.isfinite(as_ask)):
        raise ValueError(f"Invalid AS quotes at step {time}: {(as_bid, as_ask)}")

    blended_bid, blended_ask = as_bid, as_ask

    if nu > 0.0:
        tol = 1e-6
        context = (
            f"seed={config.get('seed')}, step={time}, nu={nu}, "
            f"input_quotes=({bid}, {ask})"
        )

        try:
            gm_bid, gm_ask = solve_gm_quotes(
                possible_values, probabilities, bid, ask, mu, C, config, tol=tol
            )
            context += f", gm_quotes=({gm_bid}, {gm_ask})"

            if not (0.0 <= gm_bid <= gm_ask and np.isfinite(gm_ask)):
                raise ValueError("GM quotes must be finite, nonnegative, and ordered")

            p_buy, p_sell = _get_likelihoods(
                possible_values, gm_bid, gm_ask, mu, C, config
            )
            expected_bid, expected_ask, _, _ = _get_gm_quotes(
                possible_values, probabilities, p_buy, p_sell, config
            )

            if not np.allclose(
                [gm_bid, gm_ask], [expected_bid, expected_ask],
                rtol=0.0, atol=tol
            ):
                raise ValueError(
                    f"GM fixed-point check failed: "
                    f"E[V|sell]={expected_bid}, E[V|buy]={expected_ask}"
                )
        except (ValueError, RuntimeError) as exc:
            raise RuntimeError(f"GM quote failed ({context}): {exc}") from exc

        blended_bid = (1.0 - nu) * as_bid + nu * gm_bid
        blended_ask = (1.0 - nu) * as_ask + nu * gm_ask

    midpoint = (blended_bid + blended_ask) / 2
    half_spread = spread_mult * (blended_ask - blended_bid) / 2
    return max(midpoint - half_spread, 0.0), midpoint + half_spread

def simulate_day(config, *, seed=0):


    # Market
    stock_price = config["initial_stock_price"]
    tau = config["time_to_expiry_years"]


    # Account
    cash = config["initial_cash"]
    inventory = config["initial_inventory"]

    # Records
    history = []
    trades = []

    # Random shock
    seed_sequence = np.random.SeedSequence(seed)

    seeds = seed_sequence.spawn(4)

    stock_rng = np.random.default_rng(seeds[0])
    particle_rng = np.random.default_rng(seeds[1])
    arrival_rng = np.random.default_rng(seeds[2])
    signal_rng = np.random.default_rng(seeds[3])

    mature_step = (config["step_minutes"]/390) / 365

    stock_path = [stock_price]

    for hingadingadergen in range(config["num_steps"]):
        stock_path.append(
            simulate_stock_price(stock_path[-1], config, stock_rng)
        )

    terminal_tau = max(
        tau - config["num_steps"] * mature_step,
        0.0,
    )

    _, mu = arrival_parameters(config)
    nu = config["nu"]
    spread_mult = config["spread_mult"]

    terminal_call, _ = black_scholes(
        stock_path[-1],
        config["strike"],
        terminal_tau,
        config["risk_free_rate"],
        config["annual_volatility"],
    )

    informed = InformedTraders(
        V=terminal_call,
        rng=signal_rng,
        sig=config["signal"],
    )

    initial_ov = black_scholes(
        stock_price,
        config["strike"],
        tau,
        config["risk_free_rate"],
        config["annual_volatility"],
    )[0]

    possible_prices, possible_values, probabilities = _get_terminal_values(5000, stock_price, terminal_tau, particle_rng, config)

    old_likelihoods = _get_public_likelihoods(
        possible_prices,
        stock_price,
        0,
        config
    )
    initial_likelihoods = old_likelihoods.copy()
    log_prior = np.log(probabilities)

    log_order_flow = np.zeros_like(possible_values, dtype=float)
    initial_pv = (cash + config["contract_multiplier"] * inventory * initial_ov)

    bid, ask = strategy(initial_ov, config)

    for step in range(config["num_steps"] + 1):
        call, put = black_scholes(stock_price, config["strike"], tau, config["risk_free_rate"], config["annual_volatility"])


        if step < config["num_steps"]:

            new_likelihoods = _get_public_likelihoods(
                possible_prices,
                stock_price,
                step,
                config
            )

            probabilities = _get_combined_beliefs(
                log_prior,
                log_order_flow,
                initial_likelihoods,
                new_likelihoods
            )


            old_likelihoods = new_likelihoods

            public_probs = _update_public_beliefs(
                np.full(
                    len(possible_values),
                    1 / len(possible_values)
                ),
                initial_likelihoods,
                old_likelihoods
            )

            public_fair_value = np.dot(
                possible_values, public_probs
            )

            gm_fair_value = np.dot(
                possible_values, probabilities
            )

            bid, ask = hybrid_quote(nu, step*config["step_minutes"], stock_price, call, inventory, tau, possible_values, probabilities, bid, ask, mu, spread_mult, config)

        else:
            public_fair_value = call
            gm_fair_value = call
            bid, ask = np.nan, np.nan
        #bid, ask = avellaneda_stoikov(step*config["step_minutes"], stock_price, call, inventory, tau, config)


        pv = cash + config["contract_multiplier"] * inventory * call
        pnl = pv - initial_pv
        is_close = step == config["num_steps"]    

        history.append({
            "gm_fair_value": gm_fair_value,
            "public_fair_value": public_fair_value,
            "ess": np.nan if is_close else 1.0 / np.sum(probabilities**2),
            "belief_variance": (
                np.nan if is_close
                else np.dot(probabilities, (possible_values - gm_fair_value)**2)
            ),
            "minute": step * config["step_minutes"],
            "stock_price": stock_price,
            "tau": tau,
            "call_value": call,
            "put_value": put,
            "bid": bid,
            "ask": ask,
            "spread": ask - bid,
            "cash": cash,
            "inventory": inventory,
            "portfolio_value": pv,
            "P&L": pnl,
            "bid_size": 0,
            "ask_size": 0,
        })

        if step == config["num_steps"]:
            break

        dt = config["step_minutes"]
        total_rate = config["arrival_rate"] + config["customer_arrival"]

        bid_left, ask_left = resting_sizes(cash, inventory, bid, config)
        history[-1]["bid_size"] = bid_left
        history[-1]["ask_size"] = ask_left

        # Customer buy = fill at our ask. Customer sell = fill at our bid.
        p_buy, p_sell = _get_likelihoods(
            possible_values, bid, ask, mu, call, config
        )
        u_buy, u_sell, _ = _get_uninformed_likelihoods(
            bid, ask, call, config
        )

        # Given a Poisson arrival count, the arrival times within the
        # interval have the distribution of sorted uniform draws.
        customers = arrival_types(arrival_rng, config) if total_rate > 0 else []
        times = np.sort(arrival_rng.uniform(0.0, dt, size=len(customers)))

        # Only observable fills will advance this clock.
        last_fill_time = 0.0

        for arrival_time, customer in zip(times, customers):
            if customer == "uninformed":
                draw = arrival_rng.random()
                if draw < u_buy:
                    order = {
                        "position": "buy", "price": ask,
                        "quantity": config["quote_size"],
                    }
                elif draw < u_buy + u_sell:
                    order = {
                        "position": "sell", "price": bid,
                        "quantity": config["quote_size"],
                    }
                else:
                    order = None
            else:
                order = informed.fill_order(
                    bid, ask, config["kyle_beta"], config["max_size"]
                )

            if order is None:
                continue

            customer_buys = order["position"] == "buy"
            available = ask_left if customer_buys else bid_left
            if available < 1:
                continue

            order["quantity"] = min(order["quantity"], available)
            cash, inventory, executed = execute_special_order(
                cash, inventory, order, config
            )
            if not executed:
                continue

            # Use the sides that were live BEFORE this fill consumed size.
            fill_rate = total_rate * (
                p_buy * (ask_left > 0) + p_sell * (bid_left > 0)
            )
            log_order_flow -= fill_rate * (arrival_time - last_fill_time)

            side_probability = p_buy if customer_buys else p_sell
            with np.errstate(divide="ignore"):
                log_order_flow += np.log(side_probability)

            last_fill_time = arrival_time

            for trade in executed:
                if customer_buys:
                    ask_left -= trade["quantity"]
                else:
                    bid_left -= trade["quantity"]

                trade["minute"] = step * dt + arrival_time
                trade["source"] = customer  # Simulation diagnostics only.
                trades.append(trade)

        # Silence from the last fill to minute-end also carries information.
        # On a zero-fill minute, this covers the entire interval.
        fill_rate = total_rate * (
            p_buy * (ask_left > 0) + p_sell * (bid_left > 0)
        )
        log_order_flow -= fill_rate * (dt - last_fill_time)

        probabilities = _get_combined_beliefs(
            log_prior, log_order_flow, initial_likelihoods, old_likelihoods
        )
        stock_price = stock_path[step + 1]
        tau = max(tau - mature_step, 0.0)


    informed_trades = [
        trade for trade in trades
        if trade["source"] == "informed"
    ]


    return {
        "history": history,
        "trades": trades,
        "Data": {
            "PnL": history[-1]["P&L"],
            "Inventory": inventory,
            "Total Fills": len(trades),
            "Informed executions:": len(informed_trades),
        },
    }

result = simulate_day(config)
history = result["history"]
trades = result["trades"]

print(result["Data"])
def plot_it():
    minutes = [row["minute"] for row in history]

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    for key, label in [
        ("call_value", "Call value"),
        ("bid", "Bid"),
        ("ask", "Ask"),
    ]:
        axes[0].plot(
            minutes, [row[key] for row in history], label=label
        )

    axes[0].set_ylabel("Price ($ per share)")
    axes[0].legend()

    axes[1].step(
        minutes,
        [row["inventory"] for row in history],
        where="post",
    )
    axes[1].axhline(config["max_inventory"], color="red", linestyle="--")
    axes[1].axhline(-config["max_inventory"], color="red", linestyle="--")
    axes[1].set_ylabel("Inventory (contracts)")

    axes[2].plot(minutes, [row["P&L"] for row in history])
    axes[2].axhline(0, color="gray", linestyle="--")
    axes[2].set_ylabel("P&L ($)")
    axes[2].set_xlabel("Minutes since open")

    plt.tight_layout()
    plt.show()
"""
terminal_value = result["history"][-1]["call_value"]

informed_markout = sum(
    (terminal_value - trade["price"])
    * (1 if trade["side"] == "buy" else -1)
    * trade["quantity"]
    * config["contract_multiplier"]
    for trade in result["trades"]
    if trade["source"] == "informed"
)

print(f"Bot terminal markout from informed trades: ${informed_markout:.2f}")
plot_it()
"""
"""
class MarketMaker(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(
"""        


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



        fill_rate = self.total_rate * (p_buy * (ask_rs > 0) + p_sell * (bid_rs > 0))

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
        denom = max(vol * np.sqrt(max(self.tau, 0.0)), 1e-8)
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
        if self.current_step >= self.num_steps:
            return 0.0

        bid, ask = avellaneda_stoikov(self.minute, self.stock_price, self.call, self.inventory, self.tau, self.config)

        return (ask - bid)/2

    def _get_gm_hfspread(self):
        if self.current_step >= self.num_steps:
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
        log_probs = actor_dist.log_prob(action)
        log_prob = log_probs.sum(dim=-1)

        return log_prob, values.squeeze(-1)




env = MarketMakingEnv(config)
n_obs = env.observation_space.shape[0]
agent = MarketMaker(n_obs)

optimizer = torch.optim.Adam(agent.parameters(), lr=3e-4)

def _get_data(env, agent, seed=None):
    obs, info = env.reset(seed=seed)
    initial_value = float(info["portfolio_value"])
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

    closing_pnl = float(info["portfolio_value"]) - initial_value

    spreads = np.array([row["spread"] for row in env.history], dtype=float)
    spreads = spreads[np.isfinite(spreads)] 
    mean_spread = spreads.mean() if spreads.size else np.nan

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
ppo_epochs = 4
minibatch_size = 128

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
axes[1, 1].set(
    title="Average quoted spread per simulated day",
    xlabel="Episode",
    ylabel="Ask − bid (option price units)",
)

for ax in axes.flat:
    ax.grid(alpha=0.25)

plt.show()

checkpoint_path = Path("checkpoints") / "ppo_market_maker_50iter.pt"
checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

torch.save(
    {
        "model_state_dict": agent.state_dict(),
        "n_obs": env.observation_space.shape[0],
    },
    checkpoint_path,
)

print("Saved to", checkpoint_path.resolve())


# In[8]:





# In[9]:


checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
policy = MarketMaker(checkpoint["n_obs"])
policy.load_state_dict(checkpoint["model_state_dict"])
policy.eval()

@torch.inference_mode()
def ppo_action(obs):
    obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
    mean, _ = policy(obs_tensor)

    scaled = (torch.tanh(mean) + 1.0) / 2.0
    nu = scaled[0]
    spread_mult = 0.5 + 1.5 * scaled[1]
    return torch.stack((nu, spread_mult)).numpy()

fixed_action = np.array([config["nu"], config["spread_mult"]], dtype=np.float32)

def run_day(env, seed, choose_action):
    obs, info = env.reset(seed=seed)
    initial_value = float(info["portfolio_value"])

    while True:
        obs, _, terminated, truncated, info = env.step(choose_action(obs))
        if terminated or truncated:
            return float(info["portfolio_value"]) - initial_value

eval_env = MarketMakingEnv(config)
seed = 1000

ppo_pnl = run_day(eval_env, seed, ppo_action)
fixed_pnl = run_day(eval_env, seed, lambda obs: fixed_action)

print(f"PPO PnL:       ${ppo_pnl:,.2f}")
print(f"Fixed PnL:     ${fixed_pnl:,.2f}")
print(f"PPO − fixed:   ${ppo_pnl - fixed_pnl:,.2f}")


# In[ ]:




