from __future__ import annotations

import math
import unittest

import pandas as pd

from continual.quality_gap import (
    MissingNoReplayBaselineError,
    aggregate_seed_conditions,
    attach_paired_replay_effects,
    calculate_quality_gap,
    pooled_environment_reference,
)


def synthetic_dataset_statistics() -> dict[str, dict]:
    sample_std = math.sqrt(2.0)
    return {
        "simple": {
            "environment": "halfcheetah",
            "n_episodes": 2,
            "mean_episode_return": 1.0,
            "std_episode_return": sample_std,
            "median_episode_return": 1.0,
        },
        "medium": {
            "environment": "halfcheetah",
            "n_episodes": 2,
            "mean_episode_return": 5.0,
            "std_episode_return": sample_std,
            "median_episode_return": 5.0,
        },
        "expert": {
            "environment": "halfcheetah",
            "n_episodes": 2,
            "mean_episode_return": 9.0,
            "std_episode_return": sample_std,
            "median_episode_return": 9.0,
        },
    }


def paired_frame(include_baseline: bool = True) -> pd.DataFrame:
    rows = []
    if include_baseline:
        rows.append(
            {
                "environment": "halfcheetah",
                "order": "simple-medium-expert",
                "stage": 2,
                "seed": 42,
                "replay_mode": "none",
                "evaluation_return": 10.0,
                "environment_reference_std": 2.0,
                "training_budget_fingerprint": "controlled",
                "current_dataset_quality_label": "medium",
            }
        )
    rows.append(
        {
            "environment": "halfcheetah",
            "order": "simple-medium-expert",
            "stage": 2,
            "seed": 42,
            "replay_mode": "uniform",
            "evaluation_return": 13.0,
            "environment_reference_std": 2.0,
            "training_budget_fingerprint": "controlled",
            "current_dataset_quality_label": "medium",
        }
    )
    return pd.DataFrame(rows)


class QualityGapCalculationTests(unittest.TestCase):
    def test_environment_normalization_uses_all_three_quality_datasets(self) -> None:
        reference = pooled_environment_reference(synthetic_dataset_statistics())
        self.assertEqual(reference.n_episodes, 6)
        self.assertAlmostEqual(reference.mean, 5.0)
        self.assertAlmostEqual(reference.std, math.sqrt(14.0))
        self.assertEqual(
            reference, pooled_environment_reference(synthetic_dataset_statistics())
        )

    def test_raw_quality_gap(self) -> None:
        reference = pooled_environment_reference(synthetic_dataset_statistics())
        result = calculate_quality_gap(
            replay_mean=7.0,
            replay_median=8.0,
            current_mean=5.0,
            current_median=4.0,
            reference=reference,
        )
        self.assertEqual(result["raw_quality_gap"], 2.0)
        self.assertEqual(result["raw_median_quality_gap"], 4.0)

    def test_normalized_quality_gap(self) -> None:
        reference = pooled_environment_reference(synthetic_dataset_statistics())
        result = calculate_quality_gap(
            replay_mean=7.0,
            replay_median=7.0,
            current_mean=5.0,
            current_median=5.0,
            reference=reference,
        )
        self.assertAlmostEqual(result["normalized_quality_gap"], 2.0 / math.sqrt(14.0))


class ReplayEffectMatchingTests(unittest.TestCase):
    def test_exact_stage_seed_baseline_match(self) -> None:
        matched = attach_paired_replay_effects(paired_frame())
        uniform = matched.loc[matched["replay_mode"] == "uniform"].iloc[0]
        self.assertEqual(uniform["matched_no_replay_return"], 10.0)
        self.assertEqual(uniform["replay_effect"], 3.0)
        self.assertEqual(uniform["normalized_replay_effect"], 1.5)

    def test_missing_no_replay_baseline_fails_loudly(self) -> None:
        with self.assertRaises(MissingNoReplayBaselineError):
            attach_paired_replay_effects(paired_frame(include_baseline=False))

    def test_training_budget_mismatch_is_rejected(self) -> None:
        frame = paired_frame()
        frame.loc[frame["replay_mode"] == "uniform", "training_budget_fingerprint"] = (
            "different"
        )
        with self.assertRaises(ValueError):
            attach_paired_replay_effects(frame)


class SeedAggregationTests(unittest.TestCase):
    def test_seeds_are_averaged_into_one_condition(self) -> None:
        rows = []
        for seed, gap, effect in ((42, 1.0, 2.0), (43, 3.0, 4.0)):
            rows.append(
                {
                    "environment": "halfcheetah",
                    "order": "simple-medium-expert",
                    "stage": 3,
                    "replay_mode": "uniform",
                    "current_dataset_quality_label": "expert",
                    "replay_source_datasets": "simple"
                    if seed == 42
                    else "simple+medium",
                    "seed": seed,
                    "raw_quality_gap": gap * 10.0,
                    "normalized_quality_gap": gap,
                    "replay_effect": effect * 10.0,
                    "normalized_replay_effect": effect,
                }
            )
        aggregated = aggregate_seed_conditions(pd.DataFrame(rows))
        self.assertEqual(len(aggregated), 1)
        condition = aggregated.iloc[0]
        self.assertEqual(condition["n_seeds"], 2)
        self.assertEqual(condition["replay_source_datasets"], "simple+medium")
        self.assertEqual(condition["normalized_quality_gap_mean"], 2.0)
        self.assertEqual(condition["normalized_replay_effect_mean"], 3.0)
        self.assertAlmostEqual(condition["normalized_quality_gap_std"], math.sqrt(2.0))


if __name__ == "__main__":
    unittest.main()
