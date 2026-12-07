from __future__ import annotations

import os
import unittest

import minari

from continual.config import DATASET_IDS, ENVIRONMENTS, QUALITIES


@unittest.skipUnless(
    os.environ.get("RUN_MINARI_INTEGRATION") == "1",
    "set RUN_MINARI_INTEGRATION=1 after downloading all datasets",
)
class MinariIntegrationTests(unittest.TestCase):
    def test_all_nine_datasets_load_and_spaces_match(self) -> None:
        for environment in ENVIRONMENTS:
            dimensions: set[tuple] = set()
            for quality in QUALITIES:
                dataset = minari.load_dataset(DATASET_IDS[environment][quality])
                dimensions.add(
                    (dataset.observation_space.shape, dataset.action_space.shape)
                )
            self.assertEqual(len(dimensions), 1)

    def test_evaluation_rollouts_complete_for_each_environment(self) -> None:
        for environment in ENVIRONMENTS:
            dataset = minari.load_dataset(DATASET_IDS[environment]["simple"])
            env = dataset.recover_environment(eval_env=True)
            try:
                (observation, _) = env.reset(seed=123)
                terminated = truncated = False
                steps = 0
                while not (terminated or truncated):
                    (observation, _, terminated, truncated, _) = env.step(
                        env.action_space.sample()
                    )
                    steps += 1
                self.assertGreater(steps, 0)
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
