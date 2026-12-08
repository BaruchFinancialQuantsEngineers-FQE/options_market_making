# Market Making Agent

<div align="center">
  <img width="480" height="360" alt="giphy" src="https://github.com/user-attachments/assets/be9aec51-33e7-48e6-9776-b18fd9b49748" />

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-RL-0081A5?logo=openai&logoColor=white)
![License](https://img.shields.io/github/license/BaruchFinancialQuantsEngineers-FQE/options_market_making?label=License)

</div>

## Project Description

This project was built to optimize the market making process. A market makers role in the market is to quote the bid and ask, from which their profit lies within the spread or the difference of the bid and ask. Throughout the day market makers have to constantly adjust the parameters of their models to accommodate for the evolving market conditions. This agent utilizes reinforcement learning to automate that process while attempting the optimize the spread for profit.

## Table of Contents

- [Project Description](#project-description)
- [Architecture](#architecture)
- [Objectives](#objectives)
- [Chronology](#chronology)
- [Methodology](#methodology)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Current Limitations](#current-limitations)
- [Future Improvements](#future-improvements)
- [References](#references)
- [License](#license)
- [Contact Me](#contact-me)

## Architecture
<div align="center">
  <img width="505" height="787" alt="image" src="https://github.com/user-attachments/assets/6d736efe-5318-46c8-9a81-9966655c7186" />
</div>

## Objectives

Rather than strictly reproducing the original theoretical frameworks, this project adapts their pricing and quoting mechanisms into a unified simulated market environment.

Avellaneda-Stoikov and Glosten-Milgrom serve as theoretically informed quoting references, while Proximal Policy Optimization learns to dynamically combine and adjust these references in response to observable market conditions.

My project is aimed towards the following objectives:

1. Automate the quoting process of the bid and ask
2. Optimize the spread
3. Account for the two biggest risk factors for market makers: inventory risk and adverse selection
4. Create a quoting strategy that doesn't require historical data

## Chronology

I organized the creation of this project into a ten phase process.

### What I've Completed
- **Phase 1** - _Define the market and experiment_ <br>
&emsp; Creating the underlying rules of the options market. This includes the underlying starting price, expiration, contract multiplier, tick size, order size, fees, simulation step length, maximum option inventory, the information the dealer observes, and liquidation after the expiration.

- **Phase 2** - _Build the underlying and option valuation_ <br>
&emsp; The purpose of this phase was to code the components that contribute to an instrument's value. I simulated the price of the underlying stock, tracked the time remaining until expiration, calculated a reference call value, and calculated several Greeks including delta, gamma, and vega.

- **Phase 3** - _Build execution, accounting, and a fixed-spread bot_ <br>
&emsp; Here we built a vanilla bot that quotes around an estimated option value. I built the simulator that generates orders, customer flow, and execution; which updates cash and inventory respectively, applies feeds, contract multipliers, inventory limits, portfolio wealth, and terminal liquidation.

- **Phase 4** - _Add Avellaneda-Stoikov model_ <br>
&emsp; This phase replaces the previous basic quoting bot with an inventory risk aware rule. It starts from the dealer's option-value estimate, and then adjusts quote position for inventory, and adjusts spread for price risk and execution likelihood.

- **Phase 5** - _Implemenet informed traders and Glosten-Milgrom model_ <br>
&emsp; In this stage, I gave traders a private signal - the value of a stock at the end of day with an adjustment for noise. I built a Bayesian belief updater which uses observed option buys and sells to update probabilites of a set of hidden states , and convert the updated beliefs into an estimated option value and uncertainty.

- **Phase 6** - _Combine Avellaneda-Stoikov and Glosten-Milgrom models_ <br>
&emsp; Here we connected the two models using a linear combination of the two where I derived the quotes for the bid and ask, multiplied by a constant (belonging to the set of real numbers from 0-1) and summed. I also included another factor into the spread called the spread multiplier which opens up and narrows the spread to further accommodate for the market condition and dealer's position.

- **Phase 7** - _Add and train PPO_ <br>
&emsp; Create the Proximal Policy Optimization algorithm and wrap the simulator in a reinforcement learning environment using Gymnasium. To do this I created an observation vector, defined the action space and reward function. I then moved on to create the PPO algorithm which is fed the observations and executes some action which is judged by the "critic" and returns the reward, the evolution of the metrics across the episodes, the PnL and the loss.

- **Phase 8** - _Evaluate and stress-test_ <br>
&emsp; Compare results of the PPO agent against the AS-GM hybrid quoting bot on different seed and using different parameters for the PPO agent. Here I varied underlying volatility, informed-trader share, and customer arrival rates. I also created plots to further visualize these tests.
  

### Where I'm at Now

- **Phase 9** - _Presentation_ <br>
&emsp; I'm currently working on the presentation of the project. This includes organizing the repository, evaluating the project at every stage, producing graphs, and creating a detailed README. With this section, I hope to bring the viewer a clear picture of the entire scope of my project regardless if that viewer is experienced with the concepts involved with the project.

### Where I Plan on Going

- **Phase 10** - _Applying the agent to the real world_ <br>
&emsp; In this phase, I hope to get my hands on real data and run the agent through a simulation of the respective days to assess its performance in the real-world.

  

## Methodology

After preparing for a market making competition hosted by Akuna Capital, and learning about market makers and market microstructure I was motivated to pursue this project. In my research, I found that the biggest risk factors that market makers face is insider trading as well as inventory risk.

This project uses a combination of different models to mitigate those risks as well as reinforcement learning to optimize the process. This also means our agent carries several assumptions from each model, but this will be talked about more in the [Limitations](#current-limitations) section.

First to simulate the underlying price, geometric Brownian motion was used. Then to calculate a reference call value Black-Scholes was used. I also used the Kyle's model in my informed traders implementation. This was used to calculate an informed trader's order size, and order aggressiveness. 

Furthermore, the Avellaneda-Stoikov model is used. This model handles the inventory risk by setting up a reservation price.

The project also utilizes the Glosten-Milgrom model which handles the adverse selection by using Bayesian probability to update beliefs on possible insider participation in the market.

After implementing these models, I decided to use a a Proximal Policy Optimization (PPO) algorithm since the combination of the model requires a continuous action space - meaning the model outputs an action that is infinite in its size (the set of the reals from 0-1). The PPO agent learns to dynamically adjust two continuous parameters:

- **Hybrid weighting parameter:** Controls the relative contribution of the Avellaneda–Stoikov and Glosten–Milgrom quoting models.
- **Spread multiplier:** Adjusts the width of the resulting bid–ask spread according to observed market conditions.

During training, the agent interacts with a simulated options market containing both informed and uninformed traders, learning a quoting policy through portfolio value-based rewards.



## Results

The performance of the reinforcement learning-based market-making agent is evaluated through statistics produced in training, severa; hyperparameter experiments, and out-of-sample simulations against the fixed Avellaneda-Stoikov and Glosten-Milgrom hybrid quoting strategy.

Once the model was built, and everything was running flawlessly, I ran an experiment to test different configurations, and see how it affects the performance of the agent, and assess if the expected effect occurs.

### Experimental Setup

Four different models with varying configurations were ran to investigate the effects of optimization intensity, rollout size, and training duration on the learned policy.

| Hyperparameter | Baseline | Reduced Optimization | Increased Rollout Size | Extended Training |
|---|---:|---:|---:|---:|
| Training iterations | 50 | 50 | 50 | 150 |
| Days per iteration | 4 | 4 | 16 | 8 |
| PPO epochs | 4 | 2 | 4 | 3 |
| Minibatch size | 128 | 256 | 256 | 256 |
| Total simulated days | 200 | 200 | 800 | 1,200 |
| Environment steps | 78,000 | 78,000 | 312,000 | 468,000 |

The baseline configuration serves as a reference for evaluating the alternative training configurations. The experiments investigate whether reduced optimization intensity, increased trajectory collection, or extended training improve policy stability and out-of-sample performance.

#### Training Performance

Training performance is evaluated using the following metrics:

- PPO optimization loss
- Mean reward per simulated trading day
- Closing daily profit and loss
- Average quoted bid-ask spread

These metrics are used to investigate the evolution of the learned policy, optimization stability, profitability, and quoting behavior throughout training.

#### Experiment 1: Baseline Configuration
<div p align="center">
  <img width="1209" height="727" alt="train_baseline" src="https://github.com/user-attachments/assets/f956bf54-8b75-4cc2-bd25-e009d39edc8e" />
</div>

#### Experiment 2: Reduced Optimization Intensity

This experiment investigates whether reducing the number of optimization epochs and increasing minibatch size improves policy generalization by reducing excessive optimization on individual rollout batches.

<div p align="center">
  <img width="1210" height="727" alt="train_lessoverfit" src="https://github.com/user-attachments/assets/00649d0b-6467-4cc4-a2ad-3916eca0cb9d" />
</div>

#### Experiment 3: Increased Rollout Size

This experiment investigates whether collecting a larger number of simulated trading trajectories per iteration reduces the variability of policy updates and improves training stability.

<div p align="center">
  <img width="1207" height="727" alt="train_lessvariance" src="https://github.com/user-attachments/assets/6fc4ad2a-1594-453d-be92-17e61ff6fb1f" />
</div>

#### Experiment 4: Extended Training

This experiment investigates whether increasing the total number of training iterations and simulated trading days allows the agent to develop a more effective quoting policy.

<div p align="center">
  <img width="1211" height="726" alt="train_longhorizon" src="https://github.com/user-attachments/assets/e0971fdb-0683-49b4-a029-f05b96bd7424" />
</div>

#### Out-of-Sample Performance

The trained PPO agent is evaluated against a fixed hybrid Avellaneda-Stoikov and Glosten-Milgrom quoting strategy using varying random seeds. Both strategies are evaluated using the same seeds and market configuration to reduce variability arising from exogenous market dynamics.

Preliminary evaluation across 20 held-out simulated trading days produced the following results:

<div align="center">
  <img width="1210" height="743" alt="baseline_vs_fixed_20" src="https://github.com/user-attachments/assets/f7f3289e-d611-4e6f-b2de-715b7499ec03" />
</div>

<div align="center">
  <img width="488" height="382" alt="perform_vs_baseline" src="https://github.com/user-attachments/assets/10888e0e-7611-4641-aee7-042423fd2196" />
</div>

| Performance Metric | Result |
|---|---:|
| PPO mean daily PnL | $1,195.00 |
| Fixed hybrid mean daily PnL | $293.73 |
| Mean paired PnL improvement | $901.28 |
| Mean difference | $917.22 |
| PPO outperformance rate | 100% |
| Simulated trading days | 20 |

These results indicate that the learned quoting policy outperformed the fixed hybrid strategy across all evaluated simulation seeds, generating a relative improvement in mean PnL of 306.8%.

I then expanded the simulation to 50 different seeds to confirm that the performance stays roughly the same, whic is shown below:

<div align="center">
  <img width="1210" height="742" alt="baseline_vs_fixed_50" src="https://github.com/user-attachments/assets/e3810570-bfd0-4d2b-95d4-17f14b15c00d" />
</div>

### Discussion

The results suggest that reinforcement learning confirm our hypothesis of improving a fixed hybrid quoting strategy within the simulated market environment. By structuring the action space around the theoretical models, the framework enables the agent to adjust its quoting behavior without learning bid and ask prices entirely from scratch.

However, these results are conditional on the assumptions and parameters of the synthetic market environment. Outperformance across held-out simulation seeds does not necessarily imply generalization across different market regimes or profitability in real financial markets. Additionally, to assess if our objectives are truly satisfied further evaluation is required; other than the model needing to be deployed in real market scenarios it needs to be tested against optimized fixed quoting strategies, alternative market configurations, and risk-adjusted performance metrics.

## Repository Structure 
```
options_market_making/
│
├── evaluation/                              # Evaluates effects of adding respective stage to simulation
│   ├── GM_strat_eval.py                                                                  
│   ├── informed_sim_evaluation.py
│   └── strat_evaluation.py
│
├── model/
│   └── ppo_market_maker_50iter.pt           # Model weights for baseline PPO agent
│
├── src/
│   ├── PPO_Market_Maker.py                  # Initializes PPO agent
│   ├── market_maker_env.py                  # Creates the environment for the agent
│   ├── market_maker_inference.py            # Applying the model to simulations with varying random seeds 
│   ├── market_making_agent.py               # Foundation code for initial quoting bots              
│   └── train_ppo.py
│
├── strategies/                              # Applies the respective strategy to the simulation
│   ├── as_market_maker.py                   
│   ├── basic_quote.py
│   └── vanilla_bot.py
│
├── tests/                                   # Testing accuracy of the respective implementation
│   ├── public_info_check.py                 
│   ├── GM_Tests.ipynb
│   ├── black_scholes_test.py
│   └── tuning/                              # Tests for different configurations of training parameters     
|       ├── baseline.py
|       ├── less_overfit.py
|       ├── less_variance.py
|       └── longer_timehorizon.py
│
├── metrics_graphs.py                        # Visualization of several metrics across the training
├── README.md
├── LICENSE
├── requirements.txt
└── .gitignore
```
## Getting Started

### Prerequisites

It is necessary that Python 3 and Git are installed on your system. The project relies on the following Python libraries:

- NumPy
- SciPy
- PyTorch
- Gymnasium
- Matplotlib

### 1. Clone the Repository

```bash
git clone https://github.com/hlekha/options_market_making.git
cd options_market_making
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

**Windows:**

```bash
.venv\Scripts\activate
```

**macOS/Linux:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Market-Making Agent

From the root directory, execute:

```bash
python -m src.train_ppo
```

Training hyperparameters, including the number of iterations, simulated trading days per iteration, PPO epochs, and minibatch size, can be modified in `src/train_ppo.py`.

### 5. Run the Pretrained Agent

A pretrained PPO checkpoint is provided in:

```text
model/ppo_market_maker_50iter.pt
```

To evaluate the trained agent without retraining:

```bash
python -m src.market_maker_inference
```

The inference script compares the trained PPO policy against a Avellaneda–Stoikov and Glosten–Milgrom hybrid quoting strategy using identical simulation seeds.

Performance is evaluated through:

- Closing daily profit and loss
- Average daily PnL
- Paired PnL differences between strategies

### 6. Evaluate the Market-Making Strategies

Individual components of the market-making framework can be evaluated independently.

**Baseline strategy evaluation:**

```bash
python -m evaluation.strat_evaluation
```

**Informed trader simulation:**

```bash
python -m evaluation.informed_sim_evaluation
```

**Glosten–Milgrom strategy evaluation:**

```bash
python -m evaluation.GM_strat_eval
```

### 7. Customize the Simulation

The simulation configuration can be modified to investigate the agent's behavior under different market conditions, including:

- Underlying asset volatility
- Option strike price and time to expiration
- Initial capital and inventory limits
- Order arrival rates and execution sensitivity
- Market maker risk aversion
- Informed trader arrival rates
- Private signal uncertainty
- Hybrid quoting weights

This allows users to investigate the effects of inventory risk, adverse selection, and changing market conditions on the agent's quoting behavior and profitability.

## Current Limitations

Due to this project relying on several models, it carries several of the assumptions made with those models as well. Below is a list of the models used and the accompanying assumptions that are carried forward into this project.

#### Black-Scholes
- Underlying asset follows geometric Brownian motion
- Returns are lognormally distributed
- Constant underlying volatility
- Constant risk-free rate
- European option
- No dividends
- No transaction costs

#### Avellaneda-Stoikov 
- Orders arrive under a Poisson process
- Execution intensity decreases with quote distance
- Exponential execution intensity
- Market maker is risk averse
- Finite market-making horizon
- Market maker has negligible market impact

#### Glosten-Milgrom
- Information asymmetry exists
- Informed and uninformed traders exist
- Market maker doesn't observe trader type
- Market make has a prior distribution over fundamental value
- Bid and ask reflect conditional expected value

#### Kyle 
- Traders possess private information
- Noise traders exist
- Informed order size depends on apparent pricing advantage and trader agressiveness

#### PPO 
- Market structure is of a single underlying and a European call option
- Initial stock price is $100
- Strike price is $100
- Trading horizon is 390 minutes
- Initial capital is $10,000
- Initial inventory is 0
- Market impact is negligible
- Execution is simulated probabilistically
- Inventory is bounded (at 10)
- The reward function is based on incremental changes in portfolio value.

This project's approach of combining models to serve as the foundation for the PPO agent to learn allows it to learn quoting policies where certain classical model assumptions no longer hold. However, since the resulting policy is optimized within the simulated environment it comes with its own limitations.

In its entirety, the most significant limitations of this project are:
- **Synthetic market environment**: The agent has not been tested against real market data yet.
- **Constant volatility**: The underlying has no stochastic volatility, or clustering.
- **Simplified execution**: There is no explexity limit order book, queue position, latency or competition.
- **Simplified informed trading**: Informed traders do not blend their private information into the market.


## Future Improvements
The first thing I hope to accomplish is to deploy the agent in a real market scenario using historical data, and test how its learned policies go up against the fluctuations and randomness of the market. This will give us a better idea of how practical the agent is, how well the simulation and environment prepares the agent for the real world, and how profitable the agent is in out-of-sample data.

Secondly, I hope to complicate the informed trading and expand the behavior of informed traders in my simulated market. The problem of the adverse selection implementation, is its simplicity; insider traders do not blend their specialist information into the market. In reality, insider traders know that a huge buy or sell order will signal to the dealer that they have private information about the value of the underlying asset. To hide that signal, they spread out their order across the day and using multiple dealers. This is not yet modelled in my simulation, but its addition will benefit the realism of the market and adverse selection, and in return (hypothetically) lead to the agent performing better in out-of-sample data.

I also plan to expand on the underlying asset's simulation; adding jumps, interventions, stochastic volatility, and clustering. Once these features are added. It will make my simulation all the more closer to how the actual market operates, and expose the agent to more realistic market conditions. Since the simulation is wrapped in the reinforcement learning environment, the environment will adopt this added complexity, and in doing so, will make the training more realistic for the agent - hypothetically improving its performance in out-of-sample data. 

Once, I have developed all these improvements, I will test the agent further. I'll deploy it in real-world scenarios using historical data, and use data analysis to assess how statistically significant the model is at doing its job, and compare it against the baseline (which will be the current release of this project).

## References
1. [Avellaneda, M., & Stoikov, S. (2008). High-frequency trading in a limit order book. Quantitative Finance, 8(3), 217–224](https://doi.org/10.1080/14697680701381228) </br>
2. [Glosten, L. R., & Milgrom, P. R. (1985). Bid, ask and transaction prices in a specialist market with heterogeneously informed traders. Journal of Financial Economics, 14(1), 71–100](https://doi.org/10.1016/0304-405x(85)90044-3)

## License
Distributed under the Apache-2.0 License. See [LICENSE](LICENSE) for more information.

## Contact Me
My LinkedIn: https://linkedin.com/in/hayden-lekha 

Project Link: https://github.com/BaruchFinancialQuantsEngineers-FQE/options_market_making

Organization Link: https://github.com/BaruchFinancialQuantsEngineers-FQE
