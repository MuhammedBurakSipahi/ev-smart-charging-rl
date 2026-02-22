import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
import matplotlib.pyplot as plt


# --- 1. ENVIRONMENT DESIGN ---
class SmartChargingEnv(gym.Env):
    def __init__(self):
        super(SmartChargingEnv, self).__init__()
        self.action_space = spaces.Discrete(3)  # 0: Charge, 1: Idle, 2: Discharge

        # 6D Observation Space: [Battery_Level, Current_Price, Price_+1h, Price_+2h, Price_+3h, Normalized_Time]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.10, 0.10, 0.10, 0.10, 0.0], dtype=np.float32),
            high=np.array([3.0, 0.90, 0.90, 0.90, 0.90, 1.0], dtype=np.float32),
            dtype=np.float32)

    def _get_obs(self):
        # Lookahead window implementation for proactive trading
        return np.array([
            self.battery_level,
            self.price_list[self.hour],  # Current price
            self.price_list[self.hour + 1],  # Forecast +1h
            self.price_list[self.hour + 2],  # Forecast +2h
            self.price_list[self.hour + 3],  # Forecast +3h
            self.hour / 24.0  # Normalized time
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        self.hour = 0

        # Deterministic evaluation check (for benchmarking)
        if options is not None and options.get('test_mode') == True:
            self.battery_level = 0
        else:
            self.battery_level = np.random.randint(0, 4)

        # Generates Day-Ahead Market (DAM) prices (size=28 to prevent IndexError during lookahead)
        self.price_list = np.random.uniform(0.10, 0.90, size=28)

        return self._get_obs(), {}

    def step(self, action):
        reward = 0.0
        current_price = self.price_list[self.hour]

        if action == 0:  # Charge
            if self.battery_level < 3:
                self.battery_level += 1
                reward -= (current_price * 20) + 1  # Includes degradation penalty
            else:
                reward -= 10  # Penalty for overcharging

        elif action == 1:  # Idle
            reward = 0

        else:  # Discharge (Sell)
            if self.battery_level < 1:
                reward -= 10  # Penalty for discharging empty battery
            elif self.battery_level < 4 and self.battery_level > 0:
                reward += (current_price * 20) - 1  # Includes degradation penalty
                self.battery_level -= 1

        self.hour += 1
        terminated = False

        # End of day constraint: EV must be fully charged for departure
        if self.hour >= 24:
            terminated = True
            reward -= (3 - self.battery_level) * 15  # Proportional SoC penalty

        return self._get_obs(), reward, terminated, False, {}


# --- 2. TRAINING PHASE ---
env = SmartChargingEnv()
print("Training the agent... Please wait.")
model = PPO("MlpPolicy", env, n_steps=240, batch_size=48, verbose=0)
model.learn(total_timesteps=1000000)
print("Training completed!\n")

# --- 3. DETERMINISTIC EVALUATION (TESTING) ---
print("--- 24-HOUR BENCHMARK SIMULATION ---")
obs, info = env.reset(seed=42, options={'test_mode': True})

total_profit = 0
action_dict = {0: "Charge", 1: "Idle", 2: "Discharge"}

history_hour = []
history_price = []
history_battery = []

for hour in range(24):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    total_profit += reward

    curr_battery = obs[0]
    curr_price = obs[1]

    history_hour.append(hour + 1)
    history_price.append(curr_price)
    history_battery.append(curr_battery)

    action_name = action_dict[action.item()]
    print(
        f"Hour {hour + 1:02d} | Price: ${curr_price:.2f} | Battery SoC: {int(curr_battery)}/3 | Action: {action_name:10s} | Reward: {reward:.2f}")

print("-" * 50)
print(f"Total Net Profit (Daily): ${total_profit:.2f}")

# --- 4. VISUALIZATION (MATPLOTLIB) ---
fig, ax1 = plt.subplots(figsize=(14, 7))

# Left Axis: Battery State of Charge (SoC)
color_battery = 'tab:blue'
ax1.set_xlabel('Hour of Day (1-24)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Battery SoC (0-3)', color=color_battery, fontsize=12, fontweight='bold')
ax1.bar(history_hour, history_battery, color=color_battery, alpha=0.5, edgecolor='black', label='Battery Level')
ax1.tick_params(axis='y', labelcolor=color_battery)
ax1.set_yticks([0, 1, 2, 3])
ax1.set_xticks(history_hour)

# Right Axis: Day-Ahead Electricity Price
ax2 = ax1.twinx()
color_price = 'tab:red'
ax2.set_ylabel('Day-Ahead Electricity Price ($)', color=color_price, fontsize=12, fontweight='bold')
ax2.plot(history_hour, history_price, color=color_price, marker='o', linewidth=2.5, markersize=8, label='Price Trend')
ax2.tick_params(axis='y', labelcolor=color_price)

# Title & Grid
plt.title(f'Autonomous EV Smart Charging Agent - 24H Performance\nTotal Net Profit: ${total_profit:.2f}', fontsize=16,
          fontweight='bold', pad=15)
ax1.grid(axis='x', linestyle='--', alpha=0.6)

fig.tight_layout()
plt.show()