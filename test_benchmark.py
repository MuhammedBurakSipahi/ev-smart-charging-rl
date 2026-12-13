# SPDX-License-Identifier: GPL-3.0-only
"""Replay the saved policy and check both published CSVs and the summary."""
import csv
import json
import statistics
import unittest

import torch
from stable_baselines3 import PPO

from main import METRICS, MODEL, SEED, STEPS, TEST_SEEDS, baseline, simulate

RESULTS = MODEL.parent / "results"


class BenchmarkTests(unittest.TestCase):
    def check_rows(self, filename, rows):
        with (RESULTS / filename).open(encoding="utf-8", newline="") as file:
            expected = list(csv.DictReader(file))
        self.assertEqual(len(rows), len(expected))
        for line, (actual, saved) in enumerate(zip(rows, expected), start=2):
            self.assertEqual(set(actual), set(saved))
            for key, value in actual.items():
                location = f"{filename} line {line}, {key}"
                if isinstance(value, float):
                    self.assertAlmostEqual(value, float(saved[key]), places=9, msg=location)
                else:
                    self.assertEqual(str(value), saved[key], location)

    def test_checkpoint_reproduces_benchmark(self):
        torch.set_num_threads(1)
        model = PPO.load(MODEL, device="cpu")
        summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["training_seed"], model.seed)
        self.assertEqual(model.seed, SEED)
        self.assertEqual(summary["requested_steps"], STEPS)
        self.assertEqual(summary["actual_steps"], model.num_timesteps)
        self.assertEqual(summary["scenarios"], len(TEST_SEEDS))

        def predict(obs):
            return model.predict(obs, deterministic=True)[0].item()

        days, hours = [], []
        for seed in TEST_SEEDS:
            for name, policy in (("PPO", predict), ("Immediate", baseline)):
                day, rows = simulate(policy, name, seed)
                days.append(day)
                hours.extend(rows)
        self.check_rows("daily.csv", days)
        self.check_rows("hourly.csv", hours)
        for name in ("PPO", "Immediate"):
            group = [d for d in days if d["method"] == name]
            self.assertEqual(statistics.mean(d["target_met"] for d in group),
                             summary[name]["target_rate"])
            for key in METRICS:
                values = [d[key] for d in group]
                self.assertAlmostEqual(statistics.mean(values), summary[name][key]["mean"])
                self.assertAlmostEqual(statistics.stdev(values), summary[name][key]["std"])
