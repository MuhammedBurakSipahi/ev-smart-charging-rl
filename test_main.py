# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np
from stable_baselines3.common.env_checker import check_env

from main import (CHARGE, FULL, HOURS, IDLE, SELL, TEST_SEEDS, SmartChargingEnv,
                  baseline, simulate, summarize)


class ChargingTests(unittest.TestCase):
    def setUp(self):
        self.env = SmartChargingEnv()
        self.env.reset(seed=42)

    def test_gym_contract(self):
        check_env(self.env)

    def test_transaction_precedes_next_observation(self):
        self.env.battery_level = 1
        self.env.price_list[:2] = [.25, .75]
        obs, reward, _, _, info = self.env.step(CHARGE)
        self.assertEqual((info["hour"], info["price"], obs[1]), (1, .25, .75))
        self.assertEqual((info["cash_flow"], info["degradation"], info["profit"], reward),
                         (-5, 1, -6, -6))
        _, reward, _, _, info = self.env.step(SELL)
        self.assertEqual((info["after"], info["price"], info["cash_flow"], reward),
                         (1, .75, 15, 14))

    def test_blocked_actions_only_affect_reward(self):
        for level, action in [(FULL, CHARGE), (0, SELL)]:
            self.env.battery_level = level
            _, reward, _, _, info = self.env.step(action)
            self.assertEqual(info["after"], level)
            self.assertEqual((info["cash_flow"], info["degradation"], info["profit"]), (0, 0, 0))
            self.assertEqual(reward, -10)

    def test_departure_is_soft_and_uses_final_level(self):
        self.env.battery_level = 1
        for _ in range(HOURS - 1):
            _, reward, done, _, _ = self.env.step(IDLE)
            self.assertFalse(done)
            self.assertEqual(reward, 0)
        self.env.price_list[23:25] = [.2, .8]
        obs, reward, done, truncated, info = self.env.step(CHARGE)
        self.assertTrue(done)
        self.assertFalse(truncated)
        self.assertTrue(self.env.observation_space.contains(obs))
        self.assertEqual((info["after"], info["profit"], info["departure_penalty"], reward),
                         (2, -5, 15, -20))
        with self.assertRaises(RuntimeError):
            self.env.step(IDLE)

    def test_paired_scenarios_and_baseline(self):
        traces = set()
        self.assertEqual(len(TEST_SEEDS), 100)
        for seed in TEST_SEEDS:
            day, rows = simulate(baseline, "Immediate", seed)
            other, idle = simulate(lambda obs: IDLE, "Idle", seed)
            self.assertEqual(day["initial"], other["initial"])
            prices = tuple(r["price"] for r in rows)
            self.assertEqual(prices, tuple(r["price"] for r in idle))
            traces.add(prices)
            self.assertEqual(len(rows), HOURS)
            n = FULL - day["initial"]
            self.assertEqual([r["action"] for r in rows], [CHARGE] * n + [IDLE] * (HOURS - n))
            self.assertTrue(day["target_met"])
            self.assertAlmostEqual(day["profit"], -20 * sum(prices[:n]) - n)
            self.assertEqual(day["reward"], day["profit"])
        self.assertEqual(len(traces), 100)

    def test_sample_summary(self):
        day, _ = simulate(baseline, "Immediate", 333)
        stats = summarize([dict(day, profit=1), dict(day, profit=3, target_met=False)])
        self.assertEqual(stats["profit"]["mean"], 2)
        self.assertAlmostEqual(stats["profit"]["std"], np.sqrt(2))
        self.assertEqual(stats["target_rate"], .5)


if __name__ == "__main__":
    unittest.main()
