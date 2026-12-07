from __future__ import annotations

import csv
import json
import random
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .config import DATASET_IDS, order_name, validate_environment, validate_order
from .data import (
    StateNormalizer,
    TransitionStore,
    calculate_fixed_reward_scale,
    load_environment_stores,
    load_shared_reward_scale,
)
from .iql import (
    IQLAgent,
    IQLConfig,
    evaluate_policy,
    save_checkpoint,
    summarize_evaluation,
)
from .replay import HistoricalStore, ReplayBuffer, concatenate_batches


@dataclass
class ExperimentConfig:
    """Dataset order, replay policy, training settings, and output locations."""

    environment: str
    order: tuple[str, ...]
    replay_mode: str = "none"
    run_type: str = "continual"
    seed: int = 42
    replay_seed: int | None = None
    evaluation_seed: int | None = None
    replay_size: int | None = 100000
    replay_ratio: float | None = None
    replay_batch_fraction: float = 0.25
    quality_fraction: float = 0.2
    eval_episodes: int = 10
    reward_scaling: str = "fixed_at_start"
    state_normalization: str = "first_stage"
    joint_sampling: str = "equal_quality"
    reset_optimizers_between_stages: bool = False
    gradient_diagnostic: bool = False
    log_every: int = 1000
    device: str = "auto"
    transitions_root: Path = Path("results/transitions")
    results_root: Path = Path("results")
    prepare_missing_data: bool = True
    force: bool = False
    iql: IQLConfig = field(default_factory=IQLConfig)

    def validate(self) -> None:
        self.environment = validate_environment(self.environment)
        self.order = validate_order(self.order)
        if self.replay_mode not in {
            "none",
            "uniform",
            "high_return",
            "low_return",
            "stratified",
        }:
            raise ValueError(f"Unknown replay mode: {self.replay_mode}.")
        if self.run_type not in {"continual", "single", "joint"}:
            raise ValueError(f"Unknown run type: {self.run_type}.")
        if self.run_type == "single" and len(self.order) != 1:
            raise ValueError("Single-dataset runs require exactly one quality.")
        if self.run_type == "joint" and set(self.order) != {
            "simple",
            "medium",
            "expert",
        }:
            raise ValueError("Joint runs require simple, medium, and expert.")
        if self.run_type != "continual" and self.replay_mode != "none":
            raise ValueError("Replay is only defined for continual runs.")
        if self.replay_size is not None and self.replay_ratio is not None:
            raise ValueError("Choose either replay_size or replay_ratio, not both.")
        if self.replay_size is None and self.replay_ratio is None:
            raise ValueError("A fixed replay_size or replay_ratio is required.")
        if self.replay_size is not None and self.replay_size <= 0:
            raise ValueError("replay_size must be positive.")
        if self.replay_ratio is not None and (not 0.0 < self.replay_ratio <= 1.0):
            raise ValueError("replay_ratio must be in (0, 1].")
        if not 0.0 < self.replay_batch_fraction < 1.0:
            raise ValueError("replay_batch_fraction must be in (0, 1).")
        if not 0.0 < self.quality_fraction <= 1.0:
            raise ValueError("quality_fraction must be in (0, 1].")
        if self.eval_episodes <= 0:
            raise ValueError("eval_episodes must be positive.")
        if self.state_normalization not in {"none", "first_stage"}:
            raise ValueError("Unknown state normalization.")
        if self.joint_sampling not in {"equal_quality", "uniform_transition"}:
            raise ValueError("Unknown joint sampling mode.")
        if self.reward_scaling not in {"shared", "none", "fixed_at_start"}:
            raise ValueError("Unknown reward scaling mode.")
        if self.iql.steps_per_stage <= 0 or self.iql.batch_size <= 1:
            raise ValueError("Training steps and batch size must be positive.")

    @property
    def resolved_replay_seed(self) -> int:
        return self.replay_seed if self.replay_seed is not None else self.seed + 100000

    @property
    def resolved_evaluation_seed(self) -> int:
        return (
            self.evaluation_seed
            if self.evaluation_seed is not None
            else self.seed + 200000
        )


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(name)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_directory(config: ExperimentConfig) -> Path:
    if config.run_type == "continual":
        return (
            config.results_root
            / config.environment
            / order_name(config.order)
            / config.replay_mode
            / f"seed_{config.seed}"
        )
    if config.run_type == "single":
        return (
            config.results_root
            / config.environment
            / "single"
            / config.order[0]
            / f"seed_{config.seed}"
        )
    return (
        config.results_root
        / config.environment
        / "joint"
        / "all"
        / f"seed_{config.seed}"
    )


def is_completed_run(path: Path) -> bool:
    final_path = path / "final_metrics.json"
    if not final_path.is_file():
        return False
    try:
        with final_path.open(encoding="utf-8") as handle:
            return json.load(handle).get("status") == "complete"
    except (OSError, json.JSONDecodeError):
        return False


def _write_json(path: Path, values: dict | list) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(values, handle, indent=2, allow_nan=False)


def _json_ready(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return {key: _json_ready(item) for (key, item) in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    return value


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _prepare_run_directory(path: Path, force: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not force:
            raise FileExistsError(
                f"{path} already contains output. Use --force to replace it."
            )
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _sample_store(
    store: TransitionStore,
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
    reward_scale: float,
) -> dict[str, torch.Tensor]:
    indices = store.random_indices(batch_size, rng)
    return store.batch_from_indices(indices, device, reward_scale)


def _sample_mixture(
    stores: list[TransitionStore],
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
    reward_scale: float,
    sampling: str = "equal_quality",
) -> dict[str, torch.Tensor]:
    probabilities = np.asarray([store.n for store in stores], dtype=float)
    probabilities /= probabilities.sum()
    if sampling == "equal_quality":
        assignments = rng.integers(0, len(stores), size=batch_size)
    else:
        assignments = rng.choice(len(stores), size=batch_size, p=probabilities)
    output: dict[str, torch.Tensor] = {}
    for store_index in np.unique(assignments):
        positions = np.flatnonzero(assignments == store_index)
        store = stores[int(store_index)]
        batch = _sample_store(store, len(positions), rng, device, reward_scale)
        for key, values in batch.items():
            if key not in output:
                output[key] = torch.empty(
                    (batch_size, *values.shape[1:]), dtype=values.dtype, device=device
                )
            output[key][torch.as_tensor(positions, dtype=torch.long, device=device)] = (
                values
            )
    return output


def _zero_replay_row(
    stage: int,
    mode: str,
    current_transitions: int,
    requested_size: int,
    batch_fraction: float,
) -> dict:
    row = {
        "stage": stage,
        "replay_mode": mode,
        "source_dataset": "none",
        "source_stage": "none",
        "n_trajectories": 0,
        "n_transitions": 0,
        "requested_replay_size": requested_size,
        "actual_replay_size": 0,
        "current_transitions": current_transitions,
        "replay_percent_of_current": 0.0,
        "replay_batch_fraction": 0.0,
        "candidate_trajectories": 0,
        "candidate_transitions": 0,
        "historical_trajectories": 0,
        "historical_transitions": 0,
    }
    for key in (
        "return_mean",
        "return_std",
        "return_min",
        "return_q10",
        "return_q25",
        "return_median",
        "return_q75",
        "return_q90",
        "return_max",
        "transition_weighted_return_mean",
        "transition_weighted_return_std",
        "transition_weighted_return_min",
        "transition_weighted_return_q10",
        "transition_weighted_return_q25",
        "transition_weighted_return_median",
        "transition_weighted_return_q75",
        "transition_weighted_return_q90",
        "transition_weighted_return_max",
    ):
        row[key] = ""
    return row


def _evaluation(
    *,
    agent: IQLAgent,
    mean: torch.Tensor,
    std: torch.Tensor,
    dataset_id: str,
    episodes: int,
    evaluation_seed: int,
    stage: int,
    trained_on: str,
    global_step: int,
    output_rows: list[dict],
) -> dict[str, float]:
    episode_rows = evaluate_policy(
        agent, mean, std, dataset_id, episodes, evaluation_seed
    )
    for row in episode_rows:
        output_rows.append(
            {
                "stage": stage,
                "trained_on": trained_on,
                "global_step": global_step,
                **row,
            }
        )
    return summarize_evaluation(episode_rows)


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    denominator = torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right)
    if float(denominator) == 0.0:
        return float("nan")
    return float(torch.dot(left, right).div(denominator).detach().cpu())


def run_experiment(config: ExperimentConfig) -> Path:
    config.validate()
    output = run_directory(config)
    if is_completed_run(output) and (not config.force):
        print(f"Skip: {output}")
        return output
    _prepare_run_directory(output, config.force)
    device = resolve_device(config.device)
    set_global_seed(config.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"Output: {output}")
    stores_by_quality = load_environment_stores(
        config.environment,
        config.transitions_root,
        config.order,
        prepare_missing=config.prepare_missing_data,
    )
    ordered_stores = [stores_by_quality[quality] for quality in config.order]
    first_dimensions = (ordered_stores[0].obs_dim, ordered_stores[0].action_dim)
    if any(
        (store.obs_dim, store.action_dim) != first_dimensions
        for store in ordered_stores
    ):
        raise ValueError("Sequential datasets do not share observation/action spaces.")
    if config.run_type == "joint":
        normalization_stores = ordered_stores
        normalizer_source = "joint_all_available_at_start"
    else:
        normalization_stores = [ordered_stores[0]]
        normalizer_source = f"stage_1_{ordered_stores[0].quality}"
    if config.state_normalization == "none":
        normalizer = StateNormalizer(
            np.zeros(first_dimensions[0], dtype=np.float32),
            np.ones(first_dimensions[0], dtype=np.float32),
            "identity",
        )
    else:
        normalizer = StateNormalizer.from_stores(
            normalization_stores, source=normalizer_source
        )
    if config.reward_scaling == "shared":
        reward_scale, reward_scale_metadata = load_shared_reward_scale(
            config.environment,
            config.transitions_root,
            config.results_root / "calibration",
            prepare_missing=config.prepare_missing_data,
        )
    elif config.reward_scaling == "fixed_at_start":
        (reward_scale, reward_scale_metadata) = calculate_fixed_reward_scale(
            normalization_stores
        )
    else:
        reward_scale = 1.0
        reward_scale_metadata = {
            "mode": "none",
            "source_datasets": [store.quality for store in normalization_stores],
            "scale": 1.0,
        }
    if config.replay_size is not None:
        replay_budget = config.replay_size
        replay_budget_metadata = {"mechanism": "fixed_transitions"}
    else:
        replay_budget = int(round(config.replay_ratio * ordered_stores[0].n))
        replay_budget_metadata = {
            "mechanism": "fraction_of_stage_1_dataset",
            "ratio": config.replay_ratio,
            "stage_1_transitions": ordered_stores[0].n,
        }
    replay_budget_metadata["effective_replay_size"] = replay_budget
    config_payload = _json_ready(asdict(config))
    config_payload.update(
        {
            "resolved_device": str(device),
            "resolved_replay_seed": config.resolved_replay_seed,
            "resolved_evaluation_seed": config.resolved_evaluation_seed,
            "normalization": {
                "source": normalizer.source,
                "mean": normalizer.mean.tolist(),
                "std": normalizer.std.tolist(),
                "frozen_across_stages": True,
            },
            "reward_scale": reward_scale_metadata,
            "replay_budget": replay_budget_metadata,
        }
    )
    _write_json(output / "config.json", config_payload)
    _write_json(
        output / "dataset_statistics.json",
        {store.quality: store.statistics() for store in ordered_stores},
    )
    (mean, std) = normalizer.tensors(device)
    agent = IQLAgent(*first_dimensions, config.iql, device)
    training_rng = np.random.default_rng(config.seed + 10000)
    replay_sampling_rng = np.random.default_rng(config.resolved_replay_seed + 10000)
    diagnostic_rng = np.random.default_rng(config.resolved_replay_seed + 20000)
    agent_initial_checksum = agent.parameter_checksum()
    evaluation_rows: list[dict] = []
    stage_rows: list[dict] = []
    replay_rows: list[dict] = []
    training_rows: list[dict] = []
    gradient_rows: list[dict] = []
    eval_dataset_id = DATASET_IDS[config.environment][config.order[0]]
    initial_metrics = _evaluation(
        agent=agent,
        mean=mean,
        std=std,
        dataset_id=eval_dataset_id,
        episodes=config.eval_episodes,
        evaluation_seed=config.resolved_evaluation_seed,
        stage=0,
        trained_on="untrained",
        global_step=0,
        output_rows=evaluation_rows,
    )
    _write_csv(output / "evaluation_returns.csv", evaluation_rows)
    previous_return = initial_metrics["return_mean"]
    previous_checksum = agent_initial_checksum
    historical: list[HistoricalStore] = []
    global_step = 0
    if config.run_type == "joint":
        stage_plan: list[tuple[str, TransitionStore | None, int]] = [
            ("joint_all", None, config.iql.steps_per_stage * len(ordered_stores))
        ]
    else:
        stage_plan = [
            (store.quality, store, config.iql.steps_per_stage)
            for store in ordered_stores
        ]
    for stage, (trained_on, current_store, stage_steps) in enumerate(
        stage_plan, start=1
    ):
        print(f"Stage {stage}/{len(stage_plan)}")
        stage_start_checksum = agent.parameter_checksum()
        if stage_start_checksum != previous_checksum:
            raise RuntimeError("Stage did not start from the previous stage's weights.")
        optimizer_continued = stage == 1 or not config.reset_optimizers_between_stages
        if stage > 1 and config.reset_optimizers_between_stages:
            agent.reset_optimizers()
        current_transitions = (
            sum(store.n for store in ordered_stores)
            if current_store is None
            else current_store.n
        )
        buffer: ReplayBuffer | None = None
        if (
            config.run_type == "continual"
            and stage > 1
            and (config.replay_mode != "none")
        ):
            buffer = ReplayBuffer.build(
                historical,
                mode=config.replay_mode,
                budget=replay_budget,
                quality_fraction=config.quality_fraction,
                seed=config.resolved_replay_seed + stage,
                stage=stage,
            )
            if buffer.n != min(replay_budget, buffer.historical_transitions):
                raise RuntimeError("Replay selection did not satisfy its fixed budget.")
            replay_rows.extend(
                buffer.statistics_rows(
                    current_transitions, config.replay_batch_fraction
                )
            )
        else:
            replay_rows.append(
                _zero_replay_row(
                    stage,
                    config.replay_mode,
                    current_transitions,
                    replay_budget,
                    config.replay_batch_fraction,
                )
            )
        replay_batch_size = (
            int(round(config.iql.batch_size * config.replay_batch_fraction))
            if buffer is not None
            else 0
        )
        current_batch_size = config.iql.batch_size - replay_batch_size
        if current_batch_size <= 0:
            raise ValueError("Replay fraction leaves no current-data samples.")
        gradient_cosine = None
        if config.gradient_diagnostic and buffer is not None:
            diagnostic_size = min(256, config.iql.batch_size)
            if current_store is None:
                current_diagnostic = _sample_mixture(
                    ordered_stores,
                    diagnostic_size,
                    diagnostic_rng,
                    device,
                    reward_scale,
                    sampling=config.joint_sampling,
                )
            else:
                current_diagnostic = _sample_store(
                    current_store, diagnostic_size, diagnostic_rng, device, reward_scale
                )
            replay_diagnostic = buffer.sample(
                diagnostic_size, diagnostic_rng, device, reward_scale
            )
            current_gradient = agent.actor_gradient_vector(
                current_diagnostic, mean, std
            )
            replay_gradient = agent.actor_gradient_vector(replay_diagnostic, mean, std)
            gradient_cosine = _cosine(current_gradient, replay_gradient)
            gradient_rows.append(
                {
                    "stage": stage,
                    "trained_on": trained_on,
                    "replay_mode": config.replay_mode,
                    "actor_gradient_cosine": gradient_cosine,
                    "diagnostic_batch_size": diagnostic_size,
                }
            )
        for stage_step in range(1, stage_steps + 1):
            global_step += 1
            if current_store is None:
                current_batch = _sample_mixture(
                    ordered_stores,
                    current_batch_size,
                    training_rng,
                    device,
                    reward_scale,
                    sampling=config.joint_sampling,
                )
            else:
                current_batch = _sample_store(
                    current_store,
                    current_batch_size,
                    training_rng,
                    device,
                    reward_scale,
                )
            replay_batch = (
                buffer.sample(
                    replay_batch_size, replay_sampling_rng, device, reward_scale
                )
                if buffer is not None
                else None
            )
            batch = concatenate_batches(current_batch, replay_batch, training_rng)
            metrics = agent.train_step(batch, mean, std)
            if (
                stage_step == 1
                or stage_step == stage_steps
                or (config.log_every > 0 and stage_step % config.log_every == 0)
            ):
                training_rows.append(
                    {
                        "stage": stage,
                        "trained_on": trained_on,
                        "stage_step": stage_step,
                        "global_step": global_step,
                        "current_batch_size": current_batch_size,
                        "replay_batch_size": replay_batch_size,
                        "actual_replay_batch_fraction": replay_batch_size
                        / config.iql.batch_size,
                        **metrics,
                    }
                )
                _write_csv(output / "training_metrics.csv", training_rows)
                print(f"Step {stage_step}/{stage_steps}")
        evaluation_metrics = _evaluation(
            agent=agent,
            mean=mean,
            std=std,
            dataset_id=eval_dataset_id,
            episodes=config.eval_episodes,
            evaluation_seed=config.resolved_evaluation_seed,
            stage=stage,
            trained_on=trained_on,
            global_step=global_step,
            output_rows=evaluation_rows,
        )
        end_checksum = agent.parameter_checksum()
        delta = evaluation_metrics["return_mean"] - previous_return
        stage_rows.append(
            {
                "seed": config.seed,
                "stage": stage,
                "trained_on": trained_on,
                "global_step": global_step,
                "optimization_steps": stage_steps,
                "current_transitions": current_transitions,
                "replay_transitions": buffer.n if buffer is not None else 0,
                "current_batch_size": current_batch_size,
                "replay_batch_size": replay_batch_size,
                "actual_replay_batch_fraction": replay_batch_size
                / config.iql.batch_size,
                "performance_before_stage": previous_return,
                "performance_delta": delta,
                "optimizer_state_continued": optimizer_continued,
                "stage_start_parameter_checksum": stage_start_checksum,
                "stage_end_parameter_checksum": end_checksum,
                "actor_gradient_cosine": gradient_cosine
                if gradient_cosine is not None
                else "",
                **evaluation_metrics,
            }
        )
        checkpoint_metadata = {
            "environment": config.environment,
            "order": list(config.order),
            "replay_mode": config.replay_mode,
            "run_type": config.run_type,
            "seed": config.seed,
            "stage": stage,
            "trained_on": trained_on,
            "global_step": global_step,
            "stage_start_parameter_checksum": stage_start_checksum,
        }
        save_checkpoint(
            output / f"checkpoint_stage{stage}.pt",
            agent,
            normalizer,
            reward_scale_metadata,
            checkpoint_metadata,
        )
        _write_csv(output / "stage_metrics.csv", stage_rows)
        _write_csv(output / "evaluation_returns.csv", evaluation_rows)
        _write_csv(output / "replay_statistics.csv", replay_rows)
        if gradient_rows:
            _write_csv(output / "gradient_conflict.csv", gradient_rows)
        previous_return = evaluation_metrics["return_mean"]
        previous_checksum = end_checksum
        if current_store is not None:
            historical.append(HistoricalStore(stage, current_store))
    first_stage_return = stage_rows[0]["return_mean"]
    final_return = stage_rows[-1]["return_mean"]
    retention_ratio = None
    if config.order[0] == "expert" and first_stage_return > 0 and (final_return >= 0):
        retention_ratio = final_return / first_stage_return
    final_metrics = {
        "status": "complete",
        "environment": config.environment,
        "order": list(config.order),
        "run_type": config.run_type,
        "replay_mode": config.replay_mode,
        "seed": config.seed,
        "training_seed": config.seed,
        "replay_seed": config.resolved_replay_seed,
        "evaluation_seed": config.resolved_evaluation_seed,
        "initial_return_mean": initial_metrics["return_mean"],
        "final_return_mean": final_return,
        "final_return_std": stage_rows[-1]["return_std"],
        "stage_deltas": [row["performance_delta"] for row in stage_rows],
        "performance_change_from_stage_1": final_return - first_stage_return,
        "retention_ratio": retention_ratio,
        "absolute_performance_change_after_stage_1": final_return - first_stage_return,
        "effective_replay_size": replay_budget,
        "replay_batch_fraction": config.replay_batch_fraction,
        "steps_per_stage": config.iql.steps_per_stage,
        "total_optimization_steps": global_step,
        "final_parameter_checksum": previous_checksum,
    }
    _write_json(output / "final_metrics.json", final_metrics)
    return output
