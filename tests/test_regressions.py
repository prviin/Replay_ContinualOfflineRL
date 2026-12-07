import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import run
import train
from aggregate import _replay_quality_row
from continual.data import _episode_statistics, load_shared_reward_scale
from continual.experiment import ExperimentConfig, run_directory, run_experiment
from continual.iql import IQLAgent, IQLConfig
from continual.quality_gap import spearman_summary
from continual.replay import HistoricalStore, ReplayBuffer
from figures import _build_stagewise_figure
from tests.test_pipeline import make_store


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_stratified_unequal_lengths_and_small_history(self):
        short = make_store(self.root / "short", "simple", [0], episode_length=1)
        long = make_store(self.root / "long", "medium", [1, 2], episode_length=20)
        for history in (
            [HistoricalStore(1, short)],
            [HistoricalStore(1, short), HistoricalStore(2, long)],
        ):
            for budget in (1, 20, 100):
                buffer = ReplayBuffer.build(
                    history,
                    mode="stratified",
                    budget=budget,
                    quality_fraction=0.2,
                    seed=3,
                    stage=3,
                )
                self.assertEqual(
                    buffer.n, min(budget, sum(item.store.n for item in history))
                )
                self.assertEqual(len(set(zip(buffer.slots, buffer.indices))), buffer.n)

    def test_aggregation_accepts_available_budget_and_rejects_underfill(self):
        store = make_store(self.root / "simple", "simple", [0, 1], episode_length=3)
        buffer = ReplayBuffer.build(
            [HistoricalStore(1, store)],
            mode="uniform",
            budget=100,
            quality_fraction=0.2,
            seed=1,
            stage=2,
        )
        payload = {
            "replay_statistics": pd.DataFrame(buffer.statistics_rows(6, 0.25)),
            "final": {"order": ["simple", "medium"]},
            "config": {"replay_budget": {"effective_replay_size": 100}},
            "run_dir": self.root,
        }
        row, sources = _replay_quality_row(payload, 2)
        self.assertEqual(row["actual_replay_size"], 6)
        self.assertEqual(sources, "simple")
        payload["replay_statistics"]["actual_replay_size"] = 5
        with self.assertRaises(ValueError):
            _replay_quality_row(payload, 2)

    def test_grid_restarts_only_incomplete_runs(self):
        args = argparse.Namespace(force=False, dry_run=False)
        config = ExperimentConfig("halfcheetah", ("simple",), results_root=self.root)
        output = run_directory(config)
        output.mkdir(parents=True)
        (output / "config.json").write_text("{}")
        command = ["python", "train.py"]
        with patch("run.subprocess.run") as launch:
            self.assertTrue(run._execute_or_skip(args, command, config))
            self.assertIn("--force", launch.call_args.args[0])
        self.assertNotIn("--force", command)
        (output / "final_metrics.json").write_text(json.dumps({"status": "complete"}))
        with patch("run.subprocess.run") as launch:
            self.assertTrue(run._execute_or_skip(args, command, config))
            launch.assert_not_called()

    def test_grid_continues_after_failure(self):
        args = argparse.Namespace(force=False, dry_run=False)
        config = ExperimentConfig("halfcheetah", ("simple",), results_root=self.root)
        with patch(
            "run.subprocess.run", side_effect=subprocess.CalledProcessError(1, "train")
        ):
            self.assertFalse(run._execute_or_skip(args, ["train"], config))
        with patch("run.subprocess.run") as launch:
            self.assertTrue(run._execute_or_skip(args, ["train"], config))
            launch.assert_called_once()

    def test_shared_preprocessing_is_identical_across_orders(self):
        transitions = self.root / "data"
        for quality, returns in (
            ("simple", [0, 10]),
            ("medium", [40, 60]),
            ("expert", [99, 100]),
        ):
            make_store(transitions / "halfcheetah" / quality, quality, returns)
        configs = []
        evaluation = [{"episode": 0, "return": 1.0, "episode_length": 1}]
        for order, run_type, replay_mode in (
            (("simple", "medium", "expert"), "continual", "none"),
            (("expert", "medium", "simple"), "continual", "uniform"),
            (("expert",), "single", "none"),
            (("simple", "medium", "expert"), "joint", "none"),
        ):
            config = ExperimentConfig(
                "halfcheetah",
                order,
                reward_scaling="shared",
                state_normalization="none",
                run_type=run_type,
                replay_mode=replay_mode,
                transitions_root=transitions,
                results_root=self.root / "results",
                prepare_missing_data=False,
                eval_episodes=1,
                iql=IQLConfig(steps_per_stage=1, batch_size=4, hidden_dim=8),
                device="cpu",
            )
            with patch("continual.experiment.evaluate_policy", return_value=evaluation):
                output = run_experiment(config)
            configs.append(json.loads((output / "config.json").read_text()))
        self.assertEqual(configs[0]["normalization"], configs[1]["normalization"])
        for config in configs:
            self.assertEqual(config["reward_scale"]["scale"], 10.0)
            self.assertEqual(config["reward_scale"], configs[0]["reward_scale"])
        calibration = self.root / "results" / "calibration"
        with patch(
            "continual.data.calculate_fixed_reward_scale",
            side_effect=AssertionError("Calibration recomputed"),
        ):
            scale, metadata = load_shared_reward_scale(
                "halfcheetah", transitions, calibration, prepare_missing=False
            )
        self.assertEqual(scale, 10.0)
        self.assertEqual(metadata, configs[0]["reward_scale"])
        relocated = self.root / "relocated"
        shutil.move(str(transitions), relocated)
        self.assertEqual(
            load_shared_reward_scale(
                "halfcheetah", relocated, calibration, prepare_missing=False
            ),
            (scale, metadata),
        )
        states_path = relocated / "halfcheetah" / "simple" / "states.npy"
        states = np.load(states_path)
        states[0, 0] += 1
        np.save(states_path, states)
        with self.assertRaisesRegex(ValueError, "Transition data differs"):
            load_shared_reward_scale(
                "halfcheetah", relocated, calibration, prepare_missing=False
            )
        metrics = pd.read_csv(output / "training_metrics.csv")
        self.assertIn("advantage_q05", metrics.columns)
        self.assertTrue(
            metrics["advantage_weight_clipped_fraction"].between(0, 1).all()
        )

    def test_legacy_calibration_migrates_after_move(self):
        transitions = self.root / "relocated"
        for quality, returns in (
            ("simple", [0, 10]),
            ("medium", [40, 60]),
            ("expert", [99, 100]),
        ):
            make_store(transitions / "halfcheetah" / quality, quality, returns)
        calibration = self.root / "calibration"
        scale, metadata = load_shared_reward_scale(
            "halfcheetah", transitions, calibration, prepare_missing=False
        )
        metadata.pop("transition_fingerprint")
        metadata["transitions_root"] = "/missing/old/location"
        path = calibration / "halfcheetah.json"
        path.write_text(json.dumps(metadata))
        loaded_scale, loaded = load_shared_reward_scale(
            "halfcheetah", transitions, calibration, prepare_missing=False
        )
        self.assertEqual(loaded_scale, scale)
        self.assertNotIn("transitions_root", loaded)
        self.assertIn("transition_fingerprint", loaded)
        self.assertEqual(json.loads(path.read_text()), loaded)
        metadata["max_episode_return"] = 101
        path.write_text(json.dumps(metadata))
        with self.assertRaises(ValueError):
            load_shared_reward_scale(
                "halfcheetah", transitions, calibration, prepare_missing=False
            )

    def test_paper_preprocessing_defaults(self):
        config = ExperimentConfig("hopper", ("simple", "expert"))
        self.assertEqual(config.reward_scaling, "fixed_at_start")
        self.assertEqual(config.state_normalization, "first_stage")
        for module, argv in (
            (train, ["train.py", "--env", "hopper", "--order", "simple", "expert"]),
            (run, ["run.py"]),
        ):
            with patch.object(sys, "argv", argv):
                args = module.parse_args()
            self.assertEqual(args.reward_scaling, config.reward_scaling)
            self.assertEqual(args.state_normalization, config.state_normalization)

    def test_actor_weight_diagnostics(self):
        agent = IQLAgent(
            3, 2, IQLConfig(hidden_dim=8, batch_size=4), torch.device("cpu")
        )
        batch = {
            "state": torch.zeros(4, 3),
            "next_state": torch.zeros(4, 3),
            "action": torch.zeros(4, 2),
            "reward": torch.zeros(4, 1),
            "terminated": torch.zeros(4, 1),
        }
        original = agent._actor_loss
        advantages = torch.tensor([-2.0, 0.0, 1.0, 2.0])
        weights = torch.exp(3 * advantages).clamp(max=100)

        def actor_loss(*args):
            loss, _, _ = original(*args)
            return loss, advantages, weights

        with patch.object(agent, "_actor_loss", side_effect=actor_loss):
            metrics = agent.train_step(batch, torch.zeros(3), torch.ones(3))
        self.assertEqual(metrics["advantage_weight_clipped_fraction"], 0.25)
        self.assertEqual(metrics["advantage_median"], 0.5)
        self.assertAlmostEqual(metrics["advantage_q05"], -1.7, places=5)
        self.assertAlmostEqual(metrics["advantage_q95"], 1.85, places=5)

    def test_transition_weighted_quality(self):
        stats = _episode_statistics(np.array([0.0, 10.0]), np.array([1, 9]))
        self.assertEqual(stats["mean_episode_return"], 5.0)
        self.assertEqual(stats["transition_weighted_return_mean"], 9.0)

    def test_partial_paper_figure(self):
        data = pd.DataFrame(
            [
                {
                    "environment": "hopper",
                    "order": "simple-medium-expert",
                    "stage": 1,
                    "replay": "uniform",
                    "return_mean": 1.0,
                    "return_std_across_seeds": 0.0,
                }
            ]
        )
        fig = _build_stagewise_figure(data)
        self.addCleanup(plt.close, fig)
        fig.savefig(self.root / "partial.png")
        self.assertEqual(len(fig.legends[0].get_texts()), 1)

    def test_spearman_is_descriptive(self):
        summary = spearman_summary(
            pd.DataFrame(
                {
                    "normalized_quality_gap_mean": [1, 2, 3],
                    "normalized_replay_effect_mean": [3, 2, 1],
                }
            )
        )
        self.assertAlmostEqual(summary["spearman_rho"], -1.0)
        self.assertNotIn("p_value", summary)
        self.assertEqual(summary["inference"], "descriptive")
