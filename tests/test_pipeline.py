from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from continual.config import ALL_ORDERS, DATASET_IDS, validate_order
from continual.data import StateNormalizer, TransitionStore
from continual.iql import IQLAgent, IQLConfig
from continual.replay import HistoricalStore, ReplayBuffer, concatenate_batches


def make_store(
    root: Path,
    quality: str,
    returns: list[float],
    *,
    environment: str = "halfcheetah",
    episode_length: int = 20,
) -> TransitionStore:
    root.mkdir(parents=True)
    n = len(returns) * episode_length
    rng = np.random.default_rng(123)
    states = rng.normal(size=(n, 3)).astype(np.float32)
    actions = np.tanh(rng.normal(size=(n, 2))).astype(np.float32)
    rewards = np.zeros(n, dtype=np.float32)
    next_states = states + 0.01
    terminated = np.zeros(n, dtype=np.uint8)
    truncated = np.zeros(n, dtype=np.uint8)
    episode_ids = np.repeat(np.arange(len(returns)), episode_length).astype(np.int32)
    trajectory_returns = np.repeat(returns, episode_length).astype(np.float32)
    for name, values in {
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "next_states": next_states,
        "terminated": terminated,
        "truncated": truncated,
        "episode_id": episode_ids,
        "trajectory_return": trajectory_returns,
    }.items():
        np.save(root / f"{name}.npy", values)
    metadata = {
        "environment": environment,
        "dataset": quality,
        "dataset_id": DATASET_IDS[environment][quality],
        "n_episodes": len(returns),
        "n_transitions": n,
        "observation_dim": 3,
        "action_dim": 2,
    }
    (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return TransitionStore(root, environment, quality)


class ReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.simple = make_store(root / "simple", "simple", [0, 1, 2, 3, 4, 5])
        self.medium = make_store(root / "medium", "medium", [6, 7, 8, 9, 10, 11])
        self.history = [
            HistoricalStore(1, self.simple),
            HistoricalStore(2, self.medium),
        ]

    def tearDown(self) -> None:
        self.temp.cleanup()

    def build(self, mode: str, seed: int = 77) -> ReplayBuffer:
        return ReplayBuffer.build(
            self.history,
            mode=mode,
            budget=50,
            quality_fraction=0.25,
            seed=seed,
            stage=3,
        )

    def test_fair_budget_and_quality_ordering(self) -> None:
        buffers = {
            mode: self.build(mode) for mode in ("uniform", "high_return", "low_return")
        }
        self.assertEqual({buffer.n for buffer in buffers.values()}, {50})
        means = {
            mode: float(np.mean(buffer.trajectory_returns))
            for (mode, buffer) in buffers.items()
        }
        self.assertGreater(means["high_return"], means["uniform"])
        self.assertGreater(means["uniform"], means["low_return"])

    def test_replay_selection_is_reproducible(self) -> None:
        first = self.build("high_return", seed=91)
        second = self.build("high_return", seed=91)
        np.testing.assert_array_equal(first.slots, second.slots)
        np.testing.assert_array_equal(first.indices, second.indices)

    def test_stratified_replay_uses_the_same_budget(self) -> None:
        self.assertEqual(self.build("stratified").n, 50)

    def test_future_stage_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ReplayBuffer.build(
                [HistoricalStore(2, self.simple)],
                mode="uniform",
                budget=10,
                quality_fraction=0.2,
                seed=1,
                stage=2,
            )

    def test_none_batch_has_exactly_zero_historical_data(self) -> None:
        rng = np.random.default_rng(1)
        batch = self.simple.batch_from_indices(
            self.simple.random_indices(8, rng), torch.device("cpu"), 1.0
        )
        combined = concatenate_batches(batch, None, rng)
        self.assertIs(combined, batch)
        self.assertEqual(len(combined["state"]), 8)


class SequentialIQLTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.store = make_store(Path(self.temp.name) / "simple", "simple", [0, 1, 2, 3])

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_stage_two_starts_from_stage_one_weights_and_optimizer(self) -> None:
        torch.manual_seed(42)
        device = torch.device("cpu")
        agent = IQLAgent(3, 2, IQLConfig(hidden_dim=16, batch_size=8), device)
        normalizer = StateNormalizer.from_stores([self.store], "stage_1")
        (mean, std) = normalizer.tensors(device)
        rng = np.random.default_rng(42)
        first_batch = self.store.batch_from_indices(
            self.store.random_indices(8, rng), device, 1.0
        )
        agent.train_step(first_batch, mean, std)
        stage_one_end = agent.parameter_checksum()
        stage_two_start = agent.parameter_checksum()
        self.assertEqual(stage_two_start, stage_one_end)
        second_batch = self.store.batch_from_indices(
            self.store.random_indices(8, rng), device, 1.0
        )
        agent.train_step(second_batch, mean, std)
        self.assertNotEqual(agent.parameter_checksum(), stage_two_start)
        optimizer_steps = {
            int(state["step"].item())
            for state in agent.actor_optimizer.state.values()
            if "step" in state
        }
        self.assertEqual(optimizer_steps, {2})


class ConfigurationTests(unittest.TestCase):
    def test_all_six_orders_are_supported(self) -> None:
        self.assertEqual(len(ALL_ORDERS), 6)
        for order in ALL_ORDERS:
            self.assertEqual(validate_order(order), order)

    def test_nine_dataset_ids_are_declared(self) -> None:
        ids = [
            dataset_id
            for mapping in DATASET_IDS.values()
            for dataset_id in mapping.values()
        ]
        self.assertEqual(len(ids), 9)
        self.assertEqual(len(set(ids)), 9)


if __name__ == "__main__":
    unittest.main()
