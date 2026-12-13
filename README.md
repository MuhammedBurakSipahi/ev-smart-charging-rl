# EV smart charging and energy arbitrage with PPO

[![Benchmark checks](https://github.com/MuhammedBurakSipahi/ev-smart-charging-rl/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/MuhammedBurakSipahi/ev-smart-charging-rl/actions/workflows/tests.yml)
[![License GPL-3.0-only](https://img.shields.io/badge/license-GPL--3.0--only-blue)](LICENSE)
[![Stable-Baselines3 2.7.1](https://img.shields.io/badge/Stable--Baselines3-2.7.1-26547c)](requirements.txt)
[![100 paired synthetic days](https://img.shields.io/badge/paired%20synthetic%20days-100-14786b)](results/summary.json)

**Can an EV trade electricity profitably and still leave with a full battery?** This project compares a Proximal Policy Optimization (PPO) agent with immediate charging in a custom Gymnasium environment. Both policies face the same initial energy and hourly prices on each test day.

PPO earned **USD 51.27 per day** after modeled battery wear and reached 60 kWh on **42 of 100 days**. Immediate charging cost **USD 18.65 per day** and met the target every day. The policy would be a poor fit for a driver who needs a guaranteed full battery.

[Install and run](#quick-start) · [Results](#results) · [Methods](METHODS.md) · [Download the trained PPO checkpoint](ppo_ev.zip)

## Results

PPO was trained with **seed 42**. The saved policy and the **immediate-charging baseline** were evaluated on the same **100 synthetic scenarios**, using test seeds 10000–10099. Each pair shared its initial battery level and hourly prices.

Net financial profit is trading cash flow minus modeled battery wear, in USD. RL return is the sum of step rewards, which also include penalties for infeasible actions and departure shortfalls. The table reports daily mean ± sample standard deviation and the count of full departures.

| Daily metric | PPO | Immediate charging |
| --- | ---: | ---: |
| Trading cash flow ($) | 68.92 ± 19.01 | -16.98 ± 13.08 |
| Degradation cost ($) | 17.65 ± 2.18 | 1.67 ± 1.11 |
| Net profit ($) | 51.27 ± 18.03 | -18.65 ± 14.09 |
| Invalid action penalty (points) | 0.10 ± 1.00 | 0.00 ± 0.00 |
| Departure penalty (points) | 11.40 ± 11.50 | 0.00 ± 0.00 |
| RL return (points) | 39.77 ± 16.47 | -18.65 ± 14.09 |
| Full at departure | 42/100 (42%) | 100/100 (100%) |

![Daily distributions of net profit, battery wear cost and RL return for PPO and immediate charging](results/comparison.png)

[Summary JSON](results/summary.json) · [200 daily records](results/daily.csv) · [4,800 hourly decisions](results/hourly.csv)

### What the difference means

PPO can sell energy, while the baseline charges immediately until full and never sells. Both start with the same energy, but they deliver different amounts at departure. PPO finished 42 days at 60 kWh, 42 at 40 kWh, 14 at 20 kWh and two empty. Its average shortfall was **15.2 kWh**. The difference in profit therefore combines trading gains with a difference in service.

Battery capacity is a **hard bound**. The 60 kWh departure target is a **soft constraint**. Each missing 20 kWh block costs 15 reward points at departure, and the episode can end below 60 kWh. With one empty block in the last hour, buying 20 kWh at USD 0.80/kWh costs USD 17 including wear. Waiting incurs a 15-point penalty. Under this reward function, waiting scores two points higher. This example illustrates the incentive, without attributing every missed target to the final decision.

![Synthetic transaction prices and end-of-hour energy for the first test day, seed 10000](result.png)

The first test day illustrates a successful departure. The [hourly log](results/hourly.csv) includes every test day, including all 58 missed targets.

## Quick start

The reference run used CPython 3.9.6, macOS arm64 and CPU PyTorch. The [CI workflow](.github/workflows/tests.yml) targets Python 3.11 on Linux. From the repository root, create an isolated environment and replay the supplied policy.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py --evaluate
```

On Windows, use `.venv\Scripts\Activate.ps1` in PowerShell to activate the environment. Evaluation prints the summary and writes two plots, two CSVs and a JSON file to `runs/evaluation/`. Compare them with the [reference statistics](results/summary.json). Plot rendering and numerical results can vary by platform.

| Command | Purpose |
| --- | --- |
| `python -m unittest -v` | Run environment tests and check the saved policy against all published records |
| `python main.py --evaluate` | Replay the reference checkpoint without training |
| `python main.py` | Train from scratch, save the new model and evaluate it under `runs/training/` |

Repeated runs replace files in their respective output directories. The original checkpoint, plots and tables stay in place.

## Scope and next experiments

Prices are synthetic independent draws with perfect three-hour lookahead. Trading is lossless, the EV is always connected and wear costs a fixed amount per transaction. The daily ledger assigns no acquisition cost to initial energy or residual value to final energy. These assumptions limit how far the simulated profits generalize to electricity markets.

The results describe one trained policy under the specified simulation and baseline. These runs provide no guarantee of optimality and measure variation across test scenarios for one training seed. A useful next experiment would compare several training seeds with a price-aware baseline at matched departure reliability, then repeat the evaluation on historical prices with forecast errors.

## Project guide

- [main.py](main.py) contains the environment, PPO configuration, baseline, evaluation and plotting code.
- [METHODS.md](METHODS.md) defines the observations, transitions, reward, units, sampling and output columns.
- [test_main.py](test_main.py) checks environment behavior. [test_benchmark.py](test_benchmark.py) checks the checkpoint against the published experiment.

For contributions, describe the experimental assumption being changed, add a focused test and run the suite before opening a pull request. Keep new experiments separate from the reference artifacts.

## Author and license

[Muhammed Burak Sipahi](https://github.com/MuhammedBurakSipahi) · Computer & Electrical Engineering Double Major

Released under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`).
