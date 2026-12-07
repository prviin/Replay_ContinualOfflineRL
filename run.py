from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from continual.config import ALL_ORDERS, ENVIRONMENTS, MAIN_ORDERS, QUALITIES
from continual.experiment import (
    ExperimentConfig,
    is_completed_run,
    run_directory,
)

PRIMARY_REPLAY_MODES = ("none", "uniform", "high_return", "low_return")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the experiment grid.")
    parser.add_argument("--envs", nargs="+", choices=ENVIRONMENTS, default=ENVIRONMENTS)
    parser.add_argument(
        "--replay-modes",
        nargs="+",
        choices=(*PRIMARY_REPLAY_MODES, "stratified"),
        default=PRIMARY_REPLAY_MODES,
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=(42, 43, 44))
    parser.add_argument("--all-orders", action="store_true")
    parser.add_argument("--include-references", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps-per-stage", type=int, default=50000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--replay-size", type=int)
    budget.add_argument("--replay-ratio", type=float)
    parser.add_argument("--replay-batch-fraction", type=float, default=0.25)
    parser.add_argument("--quality-fraction", type=float, default=0.2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--transitions-dir", type=Path, default=Path("results/transitions")
    )
    parser.add_argument(
        "--state-normalization", choices=("none", "first_stage"), default="first_stage"
    )
    parser.add_argument(
        "--reward-scaling",
        choices=("shared", "none", "fixed_at_start"),
        default="fixed_at_start",
    )
    parser.add_argument(
        "--joint-sampling",
        choices=("equal_quality", "uniform_transition"),
        default="equal_quality",
    )
    parser.add_argument("--gradient-diagnostic", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _base_command(args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).with_name("train.py")),
        "--state-normalization",
        args.state_normalization,
        "--reward-scaling",
        args.reward_scaling,
        "--joint-sampling",
        args.joint_sampling,
        "--steps-per-stage",
        str(args.steps_per_stage),
        "--eval-episodes",
        str(args.eval_episodes),
        "--replay-batch-fraction",
        str(args.replay_batch_fraction),
        "--quality-fraction",
        str(args.quality_fraction),
        "--device",
        args.device,
        "--results-dir",
        str(args.results_dir),
        "--transitions-dir",
        str(args.transitions_dir),
    ]
    if args.replay_ratio is not None:
        command.extend(("--replay-ratio", str(args.replay_ratio)))
    else:
        command.extend(
            (
                "--replay-size",
                str(args.replay_size if args.replay_size is not None else 100000),
            )
        )
    if args.gradient_diagnostic:
        command.append("--gradient-diagnostic")
    if args.force:
        command.append("--force")
    return command


def _execute_or_skip(
    args: argparse.Namespace, command: list[str], config: ExperimentConfig
) -> bool:
    output = run_directory(config)
    if is_completed_run(output) and (not args.force):
        print(f"Skip: {output}")
        return True
    command = list(command)
    if output.is_dir() and any(output.iterdir()) and "--force" not in command:
        command.append("--force")
    if args.dry_run:
        print(" ".join(command))
        return True
    try:
        subprocess.run(command, check=True)
    except (subprocess.CalledProcessError, OSError):
        print(f"Failed: {output}", file=sys.stderr)
        return False
    return True


def main() -> None:
    args = parse_args()
    if args.smoke:
        if args.results_dir == Path("results"):
            args.results_dir = Path("results/smoke")
        args.envs = ("halfcheetah",)
        args.seeds = (42,)
        args.steps_per_stage = min(args.steps_per_stage, 100)
        args.eval_episodes = min(args.eval_episodes, 3)
        args.device = "cpu"
        orders = (MAIN_ORDERS[0],)
    else:
        orders = ALL_ORDERS if args.all_orders else MAIN_ORDERS
    failures = 0
    for environment in args.envs:
        for order in orders:
            for replay_mode in args.replay_modes:
                for seed in args.seeds:
                    command = _base_command(args)
                    command.extend(
                        (
                            "--env",
                            environment,
                            "--order",
                            *order,
                            "--replay-mode",
                            replay_mode,
                            "--seed",
                            str(seed),
                        )
                    )
                    config = ExperimentConfig(
                        environment=environment,
                        order=order,
                        replay_mode=replay_mode,
                        seed=seed,
                        results_root=args.results_dir,
                    )
                    failures += not _execute_or_skip(args, command, config)
        if args.include_references:
            for quality in QUALITIES:
                for seed in args.seeds:
                    command = _base_command(args)
                    command.extend(
                        (
                            "--env",
                            environment,
                            "--order",
                            quality,
                            "--run-type",
                            "single",
                            "--seed",
                            str(seed),
                        )
                    )
                    config = ExperimentConfig(
                        environment=environment,
                        order=(quality,),
                        run_type="single",
                        seed=seed,
                        results_root=args.results_dir,
                    )
                    failures += not _execute_or_skip(args, command, config)
            for seed in args.seeds:
                command = _base_command(args)
                command.extend(
                    (
                        "--env",
                        environment,
                        "--order",
                        *QUALITIES,
                        "--run-type",
                        "joint",
                        "--seed",
                        str(seed),
                    )
                )
                config = ExperimentConfig(
                    environment=environment,
                    order=QUALITIES,
                    run_type="joint",
                    seed=seed,
                    results_root=args.results_dir,
                )
                failures += not _execute_or_skip(args, command, config)

    if failures:
        raise SystemExit(f"Failed runs: {failures}")


if __name__ == "__main__":
    main()
