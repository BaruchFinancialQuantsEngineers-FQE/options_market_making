#!/usr/bin/env python
# coding: utf-8

# In[21]:


import torch
import torch.nn as nn
from math import isfinite
import math
from scipy.stats import norm
from scipy.special import logsumexp
from scipy.optimize import brentq
import numpy as np
import matplotlib.pyplot as plt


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
class MarketMaker(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(
"""        

