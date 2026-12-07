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

- Project Description
- Architecture
- Objectives
- Chronology
- Methodology
- Results
- Repository Structure
- Getting Started
- Limitations
- Future Improvements
- References
- License

## Objectives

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

This project uses a combination of different models. This also means our agent carries several assumptions from each model, but this will be talked about more in the [Limitations] section.

First to simulate the underlying price, geometric Brownian motion was used. Then to calculate a reference call value Black-Scholes was used. I also used the Kyle's model in my informed traders implementation. This was used to calculate an informed trader's order size, and order aggressiveness. 

