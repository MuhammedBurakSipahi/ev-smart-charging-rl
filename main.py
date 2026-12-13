# SPDX-License-Identifier: GPL-3.0-only
"""Train and benchmark a discrete EV charging policy."""
import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO

HOURS, FULL, KWH = 24, 3, 20
CHARGE, IDLE, SELL = range(3)
SEED, STEPS = 42, 1_000_000
TEST_SEEDS = range(10_000, 10_100)
MODEL = Path(__file__).resolve().with_name("ppo_ev.zip")
RUNS = Path("runs")


class SmartChargingEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            np.array([0, .1, .1, .1, .1, 0], dtype=np.float32),
            np.array([FULL, .9, .9, .9, .9, 1], dtype=np.float32),
        )

    def _get_obs(self):
        return np.array([self.battery_level, *self.price_list[self.hour:self.hour + 4],
                         self.hour / HOURS], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.hour = 0
        self.battery_level = int(self.np_random.integers(FULL + 1))
        # Synthetic IID prices, including lookahead at the terminal observation.
        self.price_list = self.np_random.uniform(.10, .90, HOURS + 4)
        return self._get_obs(), {}

    def step(self, action):
        if self.hour >= HOURS:
            raise RuntimeError("Reset after departure")
        if not self.action_space.contains(action):
            raise ValueError("Unknown action")
        price = float(self.price_list[self.hour])
        before = self.battery_level
        requested = (1, 0, -1)[int(action)]
        self.battery_level = min(FULL, max(0, before + requested))
        delta = self.battery_level - before
        cash_flow = -delta * KWH * price
        degradation = float(abs(delta))
        profit = cash_flow - degradation
        invalid = 10 if delta != requested else 0
        self.hour += 1
        done = self.hour == HOURS
        shortfall = 15 * (FULL - self.battery_level) if done else 0
        reward = profit - invalid - shortfall
        info = dict(hour=self.hour, price=price, action=int(action), before=before,
                    after=self.battery_level, cash_flow=cash_flow, degradation=degradation,
                    profit=profit, invalid_penalty=invalid, departure_penalty=shortfall)
        return self._get_obs(), reward, done, False, info


def train(destination):
    torch.set_num_threads(1)
    model = PPO("MlpPolicy", SmartChargingEnv(), n_steps=240, batch_size=48,
                seed=SEED, device="cpu", verbose=1)
    model.learn(total_timesteps=STEPS, log_interval=100)
    model.save(destination)
    return model


def baseline(obs):
    """Charge immediately until full, then hold."""
    return CHARGE if obs[0] < FULL else IDLE


METRICS = ("cash_flow", "degradation", "profit", "invalid_penalty",
           "departure_penalty", "reward")


def simulate(policy, name, seed):
    env = SmartChargingEnv()
    obs, _ = env.reset(seed=seed)
    rows = []
    for _ in range(HOURS):
        action = policy(obs)
        obs, reward, done, truncated, info = env.step(action)
        rows.append(dict(seed=seed, method=name, **info, reward=reward))
        if done or truncated:
            break
    totals = {key: sum(row[key] for row in rows) for key in METRICS}
    day = dict(seed=seed, method=name, initial=rows[0]["before"],
               final=rows[-1]["after"], target_met=rows[-1]["after"] == FULL, **totals)
    return day, rows


def summarize(days):
    stats = {}
    for key in METRICS:
        values = [day[key] for day in days]
        stats[key] = dict(mean=float(np.mean(values)), std=float(np.std(values, ddof=1)))
    stats["target_rate"] = sum(day["target_met"] for day in days) / len(days)
    return stats


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(model, out):
    out.mkdir(parents=True, exist_ok=True)
    policies = {"PPO": lambda obs: int(model.predict(obs, deterministic=True)[0].item()),
                "Immediate": baseline}
    daily, hourly = [], []
    for seed in TEST_SEEDS:
        for name, policy in policies.items():
            day, rows = simulate(policy, name, seed)
            daily.append(day)
            hourly.extend(rows)
    summary = dict(training_seed=model.seed, requested_steps=STEPS,
                   actual_steps=model.num_timesteps, scenarios=len(TEST_SEEDS))
    for name in policies:
        summary[name] = summarize([d for d in daily if d["method"] == name])
    write_csv(out / "daily.csv", daily)
    write_csv(out / "hourly.csv", hourly)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    plot(hourly, daily, out)


def plot(hourly, daily, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"PPO": "#106696", "Immediate": "#c45822"}
    fig, (prices, battery) = plt.subplots(2, 1, figsize=(10, 5), sharex=True,
                                         layout="constrained")
    seed = TEST_SEEDS[0]
    hours = np.arange(1, HOURS + 1)
    for name, color in colors.items():
        rows = [r for r in hourly if r["seed"] == seed and r["method"] == name]
        if name == "PPO":
            prices.bar(hours, [r["price"] for r in rows], color="#536575", width=.65)
        battery.plot(hours, [r["after"] * KWH for r in rows], label=name,
                     color=color, marker="o" if name == "PPO" else "x",
                     linestyle="-" if name == "PPO" else "--", markersize=5)
    prices.set(title=f"Synthetic prices and charging decisions  /  Test seed {seed}",
               ylabel="Price ($/kWh)", ylim=(0, 1))
    battery.set(xticks=hours, yticks=[0, 20, 40, 60], ylabel="End-of-hour energy (kWh)",
                xlabel=f"Hour of transaction   ·   Initial energy {rows[0]['before'] * KWH} kWh",
                ylim=(-5, 80))
    battery.legend(ncol=2, loc="upper right", frameon=False)
    battery.grid(axis="y", alpha=.2)
    fig.savefig(out / "result.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
    for ax, key, label in zip(axes, ["profit", "degradation", "reward"],
                              ["Net profit ($)", "Wear cost ($)", "RL return (points)"]):
        data = [[d[key] for d in daily if d["method"] == n] for n in colors]
        boxes = ax.boxplot(data, tick_labels=list(colors), patch_artist=True,
                           medianprops={"color": "#121d25", "linewidth": 2})
        for box, color in zip(boxes["boxes"], colors.values()):
            box.set_facecolor(color)
            box.set_alpha(.65)
        ax.set_title(label)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle(f"Daily outcomes across {len(TEST_SEEDS)} paired synthetic scenarios")
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="Reuse the saved model")
    args = parser.parse_args()
    torch.set_num_threads(1)
    # Keep the reference checkpoint and its published results immutable.
    if args.evaluate:
        checkpoint = MODEL
        output = RUNS / "evaluation"
    else:
        output = RUNS / "training"
        output.mkdir(parents=True, exist_ok=True)
        checkpoint = output / MODEL.name
        train(checkpoint)
    evaluate(PPO.load(checkpoint, device="cpu"), output)
