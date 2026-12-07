from __future__ import annotations

import argparse
from pathlib import Path

from continual.config import ENVIRONMENTS, QUALITIES, REPLAY_MODES
from continual.experiment import ExperimentConfig, run_experiment
from continual.iql import IQLConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train IQL sequentially with trajectory-quality replay."
    )
    parser.add_argument("--env", choices=ENVIRONMENTS, required=True)
    parser.add_argument("--order", nargs="+", choices=QUALITIES, required=True)
    parser.add_argument(
        "--replay-mode", "--replay_mode", choices=REPLAY_MODES, default="none"
    )
    parser.add_argument(
        "--run-type", choices=("continual", "single", "joint"), default="continual"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replay-seed", "--replay_seed", type=int)
    parser.add_argument("--evaluation-seed", "--evaluation_seed", type=int)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--replay-size", "--replay_size", type=int)
    budget.add_argument("--replay-ratio", "--replay_ratio", type=float)
    parser.add_argument(
        "--replay-batch-fraction", "--replay_batch_fraction", type=float, default=0.25
    )
    parser.add_argument(
        "--quality-fraction", "--quality_fraction", type=float, default=0.2
    )
    parser.add_argument(
        "--steps-per-stage", "--steps_per_stage", type=int, default=50000
    )
    parser.add_argument("--batch-size", "--batch_size", type=int, default=256)
    parser.add_argument("--hidden-dim", "--hidden_dim", type=int, default=256)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--expectile", type=float, default=0.7)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument(
        "--max-advantage-weight", "--max_advantage_weight", type=float, default=100.0
    )
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument(
        "--learning-rate", "--learning_rate", type=float, default=0.0003
    )
    parser.add_argument("--eval-episodes", "--eval_episodes", type=int, default=10)
    parser.add_argument("--log-every", "--log_every", type=int, default=1000)
    parser.add_argument(
        "--reward-scaling",
        choices=("shared", "none", "fixed_at_start"),
        default="fixed_at_start",
    )
    parser.add_argument(
        "--state-normalization", choices=("none", "first_stage"), default="first_stage"
    )
    parser.add_argument(
        "--joint-sampling",
        choices=("equal_quality", "uniform_transition"),
        default="equal_quality",
    )
    parser.add_argument("--reset-optimizers-between-stages", action="store_true")
    parser.add_argument("--gradient-diagnostic", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--transitions-dir", type=Path, default=Path("results/transitions")
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--no-prepare-data", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    replay_size = args.replay_size
    if replay_size is None and args.replay_ratio is None:
        replay_size = 100000
    iql = IQLConfig(
        steps_per_stage=args.steps_per_stage,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        discount=args.discount,
        expectile=args.expectile,
        temperature=args.temperature,
        max_advantage_weight=args.max_advantage_weight,
        tau=args.tau,
        learning_rate=args.learning_rate,
    )
    config = ExperimentConfig(
        environment=args.env,
        order=tuple(args.order),
        replay_mode=args.replay_mode,
        run_type=args.run_type,
        seed=args.seed,
        replay_seed=args.replay_seed,
        evaluation_seed=args.evaluation_seed,
        replay_size=replay_size,
        replay_ratio=args.replay_ratio,
        replay_batch_fraction=args.replay_batch_fraction,
        quality_fraction=args.quality_fraction,
        eval_episodes=args.eval_episodes,
        reward_scaling=args.reward_scaling,
        state_normalization=args.state_normalization,
        joint_sampling=args.joint_sampling,
        reset_optimizers_between_stages=args.reset_optimizers_between_stages,
        gradient_diagnostic=args.gradient_diagnostic,
        log_every=args.log_every,
        device=args.device,
        transitions_root=args.transitions_dir,
        results_root=args.results_dir,
        prepare_missing_data=not args.no_prepare_data,
        force=args.force,
        iql=iql,
    )
    output = run_experiment(config)
    print(f"Completed: {output}")


if __name__ == "__main__":
    main()
