from __future__ import annotations

import argparse
from pathlib import Path

import minari

from continual.config import DATASET_IDS, ENVIRONMENTS, QUALITIES
from continual.data import (
    ensure_local_dataset,
    prepare_environment_datasets,
    verify_remote_dataset_ids,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify the nine preferred Minari MuJoCo datasets."
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--prepare-transitions", action="store_true")
    parser.add_argument(
        "--transitions-dir", type=Path, default=Path("results/transitions")
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    availability = verify_remote_dataset_ids()
    missing = [dataset_id for (dataset_id, found) in availability.items() if not found]
    print(f"Minari version: {minari.__version__}")
    for environment in ENVIRONMENTS:
        for quality in QUALITIES:
            dataset_id = DATASET_IDS[environment][quality]
            status = "available" if availability[dataset_id] else "MISSING"
            print(f"{dataset_id}: {status}")
    if missing:
        raise RuntimeError(f"Required datasets are unavailable: {missing}")
    if args.download:
        for environment in ENVIRONMENTS:
            dimensions: set[tuple[int, int]] = set()
            for quality in QUALITIES:
                dataset_id = DATASET_IDS[environment][quality]
                dataset = ensure_local_dataset(dataset_id, download=True)
                dimensions.add(
                    (
                        int(dataset.observation_space.shape[0]),
                        int(dataset.action_space.shape[0]),
                    )
                )
                print(
                    f"loaded {dataset_id}: episodes={dataset.total_episodes}, steps={dataset.total_steps}"
                )
            if len(dimensions) != 1:
                raise RuntimeError(
                    f"Space mismatch within {environment}: {sorted(dimensions)}"
                )
    if args.prepare_transitions:
        for environment in ENVIRONMENTS:
            prepare_environment_datasets(
                environment, args.transitions_dir, download=True, force=args.force
            )
            print(f"prepared transition stores for {environment}")


if __name__ == "__main__":
    main()
