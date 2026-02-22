# Autonomous EV Smart Charging & Energy Arbitrage Agent using Deep RL

An intelligent Deep Reinforcement Learning (DRL) agent designed to optimize Electric Vehicle (EV) charging schedules and perform energy arbitrage in a simulated Day-Ahead Market (DAM). Built with Python, Gymnasium, and Stable-Baselines3 (PPO).


![24-Hour Performance](result.png)

## 🚀 Project Overview
This project bridges power grid economics and artificial intelligence. The autonomous agent learns to maximize profit by buying electricity when prices are low and selling (discharging) when prices are high, while strictly adhering to physical battery constraints and user departure schedules.

## ✨ Key Features
* **Lookahead Window (Proactive Planning):** The observation space includes current prices and a 3-hour price forecast, allowing the agent to wait for optimal market conditions rather than reacting myopically.
* **Battery Degradation Modeling:** Incorporates a degradation penalty for every charge/discharge cycle, forcing the agent to ignore low-margin trades and protect the battery's State of Health (SoH).
* **Hard Time Constraints:** Implements a strict end-of-day target State of Charge (SoC). The agent receives a massive penalty if the EV is not fully charged by the departure time (hour 24), simulating real-world user requirements.

## 🧠 Environment Architecture (Custom Gymnasium)
* **Action Space (Discrete):** `0` (Charge), `1` (Idle), `2` (Discharge)
* **Observation Space (6D Continuous):** `[Battery_Level, Current_Price, Price_+1h, Price_+2h, Price_+3h, Normalized_Time]`
* **Algorithm:** Proximal Policy Optimization (PPO) trained for 1,000,000 timesteps to overcome risk-aversion and achieve a robust global optimum.

## 📊 Results
Through deterministic benchmarking (starting with 0% battery), the agent successfully demonstrates complex behaviors:
1.  **Perfect Arbitrage:** Identifying and exploiting maximum price variances.
2.  **Risk Management:** Executing "panic charges" during high-price hours only if the departure deadline is approaching, effectively avoiding the heavy SoC penalty.

## 🛠️ Tech Stack
* **Python 3**
* **Gymnasium** (Custom Environment Design)
* **Stable-Baselines3** (PPO Implementation)
* **Matplotlib** (Dual-axis performance visualization)
* **NumPy**

## 👨‍💻 Author
**[Muhammed Burak Sipahi]** Computer & Electrical Engineering Double Major