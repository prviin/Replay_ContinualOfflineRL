from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from continual.config import DISPLAY_NAMES
from continual.quality_gap import (
    PRIMARY_REPLAY_MODES,
    EnvironmentReference,
    aggregate_seed_conditions,
    attach_paired_replay_effects,
    calculate_quality_gap,
    pooled_environment_reference,
    spearman_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate completed runs.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/aggregated"))
    return parser.parse_args()


def _load_completed_runs(results_dir: Path) -> list[dict]:
    runs: list[dict] = []
    for final_path in sorted(results_dir.glob("*/*/*/seed_*/final_metrics.json")):
        with final_path.open(encoding="utf-8") as handle:
            final = json.load(handle)
        if final.get("status") != "complete" or final.get("run_type") != "continual":
            continue
        run_dir = final_path.parent
        config_path = run_dir / "config.json"
        stage_path = run_dir / "stage_metrics.csv"
        dataset_path = run_dir / "dataset_statistics.json"
        replay_path = run_dir / "replay_statistics.csv"
        required_paths = (config_path, stage_path, dataset_path, replay_path)
        if not all(path.is_file() for path in required_paths):
            raise FileNotFoundError(f"Incomplete completed-run outputs in {run_dir}.")
        with config_path.open(encoding="utf-8") as handle:
            config = json.load(handle)
        with dataset_path.open(encoding="utf-8") as handle:
            dataset_statistics = json.load(handle)
        stage = pd.read_csv(stage_path)
        replay_statistics = pd.read_csv(replay_path)
        runs.append(
            {
                "run_dir": run_dir,
                "final": final,
                "config": config,
                "stage": stage,
                "dataset_statistics": dataset_statistics,
                "replay_statistics": replay_statistics,
            }
        )
    if not runs:
        raise FileNotFoundError(
            f"No completed continual runs were found below {results_dir}."
        )
    return runs


def _fairness_fingerprint(config: dict) -> dict:
    iql = config["iql"]
    return {
        "steps_per_stage": iql["steps_per_stage"],
        "batch_size": iql["batch_size"],
        "hidden_dim": iql["hidden_dim"],
        "discount": iql["discount"],
        "expectile": iql["expectile"],
        "temperature": iql["temperature"],
        "max_advantage_weight": iql["max_advantage_weight"],
        "tau": iql["tau"],
        "learning_rate": iql["learning_rate"],
        "replay_size": config["replay_budget"]["effective_replay_size"],
        "replay_batch_fraction": config["replay_batch_fraction"],
        "quality_fraction": config["quality_fraction"],
        "normalization_mean": config["normalization"].get("mean"),
        "normalization_std": config["normalization"].get("std"),
        "normalization_source": config["normalization"]["source"],
        "reward_scale": config["reward_scale"]["scale"],
    }


def _check_fairness(runs: list[dict]) -> None:
    groups: dict[tuple, list[dict]] = {}
    for run in runs:
        final = run["final"]
        key = (final["environment"], tuple(final["order"]), int(final["seed"]))
        groups.setdefault(key, []).append(run)
    for key, group in groups.items():
        fingerprints = {
            json.dumps(_fairness_fingerprint(run["config"]), sort_keys=True)
            for run in group
        }
        if len(fingerprints) != 1:
            raise ValueError(f"Unfair configuration mismatch for {key}.")


def _environment_references(
    runs: list[dict],
) -> tuple[dict[str, EnvironmentReference], dict[str, dict]]:
    references: dict[str, EnvironmentReference] = {}
    normalization_metadata: dict[str, dict] = {}
    source_fingerprints: dict[str, str] = {}
    for run in runs:
        environment = run["final"]["environment"]
        statistics = run["dataset_statistics"]
        reference = pooled_environment_reference(statistics)
        source_summary = {
            quality: {
                "dataset_id": statistics[quality]["dataset_id"],
                "n_episodes": int(statistics[quality]["n_episodes"]),
                "mean_episode_return": float(
                    statistics[quality]["mean_episode_return"]
                ),
                "std_episode_return": float(statistics[quality]["std_episode_return"]),
                "median_episode_return": float(
                    statistics[quality]["median_episode_return"]
                ),
            }
            for quality in ("simple", "medium", "expert")
        }
        fingerprint = json.dumps(source_summary, sort_keys=True)
        if (
            environment in source_fingerprints
            and source_fingerprints[environment] != fingerprint
        ):
            raise ValueError(
                f"Offline normalization statistics changed across {environment} runs."
            )
        source_fingerprints[environment] = fingerprint
        if environment in references:
            previous = references[environment]
            if not (
                previous.n_episodes == reference.n_episodes
                and np.isclose(previous.mean, reference.mean, rtol=0.0, atol=1e-12)
                and np.isclose(previous.std, reference.std, rtol=0.0, atol=1e-12)
            ):
                raise ValueError(
                    f"Environment normalization is not reproducible for {environment}."
                )
        references[environment] = reference
        normalization_metadata[environment] = {
            **reference.as_dict(),
            "source_dataset_statistics": source_summary,
            "uses_evaluation_rollouts": False,
        }
    return (references, normalization_metadata)


def _stage_budget_fingerprint(run: dict, stage_row: dict) -> str:
    config = run["config"]
    values = {
        **_fairness_fingerprint(config),
        "stage_optimization_steps": int(stage_row["optimization_steps"]),
        "eval_episodes": int(config["eval_episodes"]),
        "evaluation_seed": int(config["resolved_evaluation_seed"]),
        "reset_optimizers_between_stages": bool(
            config["reset_optimizers_between_stages"]
        ),
    }
    return json.dumps(values, sort_keys=True)


def _replay_quality_row(run: dict, stage: int) -> tuple[pd.Series, str]:
    replay = run["replay_statistics"]
    stage_rows = replay.loc[replay["stage"] == stage]
    aggregate = stage_rows.loc[stage_rows["source_dataset"] == "all_historical"]
    if len(aggregate) != 1:
        raise ValueError(
            f"Expected one aggregate replay row for stage {stage} in {run['run_dir']}."
        )
    source_rows = stage_rows.loc[
        ~stage_rows["source_dataset"].isin(("all_historical", "none"))
    ]
    if source_rows.empty:
        raise ValueError(f"Replay stage {stage} has no historical sources.")
    order = list(run["final"]["order"])
    source_names: list[str] = []
    for _, source in source_rows.iterrows():
        source_stage = int(float(source["source_stage"]))
        source_name = str(source["source_dataset"])
        if source_stage >= stage:
            raise ValueError(
                f"Replay quality for stage {stage} includes non-historical stage {source_stage} in {run['run_dir']}."
            )
        if source_name != order[source_stage - 1]:
            raise ValueError(
                f"Replay source {source_name} does not match completed stage {source_stage} in {run['run_dir']}."
            )
        if source_name not in order[: stage - 1]:
            raise ValueError(f"Future/current dataset {source_name} entered replay.")
        source_names.append(source_name)
    aggregate_row = aggregate.iloc[0]
    if int(source_rows["n_transitions"].sum()) != int(aggregate_row["n_transitions"]):
        raise ValueError(f"Per-source replay counts do not match stage {stage} total.")
    expected_budget = int(run["config"]["replay_budget"]["effective_replay_size"])
    available = int(aggregate_row["historical_transitions"])
    if int(aggregate_row["actual_replay_size"]) != min(expected_budget, available):
        raise ValueError(
            f"Replay size differs from its controlled budget in {run['run_dir']}, stage {stage}."
        )
    ordered_sources = [
        quality for quality in order[: stage - 1] if quality in source_names
    ]
    return (aggregate_row, "+".join(ordered_sources))


def _build_quality_gap_frame(
    runs: list[dict], references: dict[str, EnvironmentReference]
) -> pd.DataFrame:
    rows: list[dict] = []
    for run in runs:
        final = run["final"]
        environment = final["environment"]
        order_values = list(final["order"])
        order = "-".join(order_values)
        replay_mode = final["replay_mode"]
        seed = int(final["seed"])
        reference = references[environment]
        for stage_row in run["stage"].to_dict(orient="records"):
            stage = int(stage_row["stage"])
            if stage <= 1:
                continue
            current_label = str(stage_row["trained_on"])
            if current_label != order_values[stage - 1]:
                raise ValueError(
                    f"Current dataset {current_label} disagrees with order at stage {stage}."
                )
            current = run["dataset_statistics"][current_label]
            common = {
                "environment": environment,
                "order": order,
                "stage": stage,
                "seed": seed,
                "replay_mode": replay_mode,
                "current_dataset_quality_label": current_label,
                "current_mean_episode_return": float(current["mean_episode_return"]),
                "current_median_episode_return": float(
                    current["median_episode_return"]
                ),
                "current_transition_weighted_return": float(
                    current.get("transition_weighted_return_mean", np.nan)
                ),
                "replay_transition_weighted_return": np.nan,
                "transition_weighted_quality_gap": np.nan,
                "normalized_transition_weighted_quality_gap": np.nan,
                "current_normalized_return": (
                    float(current["mean_episode_return"]) - reference.mean
                )
                / reference.std,
                "environment_reference_mean": reference.mean,
                "environment_reference_std": reference.std,
                "environment_reference_n_episodes": reference.n_episodes,
                "evaluation_return": float(stage_row["return_mean"]),
                "training_budget_fingerprint": _stage_budget_fingerprint(
                    run, stage_row
                ),
                "optimization_steps": int(stage_row["optimization_steps"]),
                "configured_replay_size": int(
                    run["config"]["replay_budget"]["effective_replay_size"]
                ),
            }
            if replay_mode == "none":
                rows.append(
                    {
                        **common,
                        "replay_source_datasets": "",
                        "replay_mean_episode_return": np.nan,
                        "replay_median_episode_return": np.nan,
                        "replay_normalized_return": np.nan,
                        "raw_quality_gap": np.nan,
                        "raw_median_quality_gap": np.nan,
                        "normalized_quality_gap": np.nan,
                        "actual_replay_size": 0,
                    }
                )
                continue
            (aggregate_replay, source_names) = _replay_quality_row(run, stage)
            gap = calculate_quality_gap(
                replay_mean=float(aggregate_replay["return_mean"]),
                replay_median=float(aggregate_replay["return_median"]),
                current_mean=float(current["mean_episode_return"]),
                current_median=float(current["median_episode_return"]),
                reference=reference,
            )
            rows.append(
                {
                    **common,
                    "replay_source_datasets": source_names,
                    **gap,
                    "replay_transition_weighted_return": float(
                        aggregate_replay["transition_weighted_return_mean"]
                    ),
                    "transition_weighted_quality_gap": float(
                        aggregate_replay["transition_weighted_return_mean"]
                    )
                    - common["current_transition_weighted_return"],
                    "normalized_transition_weighted_quality_gap": (
                        float(aggregate_replay["transition_weighted_return_mean"])
                        - common["current_transition_weighted_return"]
                    )
                    / reference.std,
                    "actual_replay_size": int(aggregate_replay["actual_replay_size"]),
                }
            )
    frame = attach_paired_replay_effects(pd.DataFrame(rows))
    mode_order = {
        "none": 0,
        "uniform": 1,
        "high_return": 2,
        "low_return": 3,
        "stratified": 4,
    }
    frame["_mode_order"] = frame["replay_mode"].map(mode_order).fillna(99)
    frame = frame.sort_values(
        ["environment", "order", "stage", "seed", "_mode_order"]
    ).drop(columns="_mode_order")
    replay_rows = frame.loc[frame["replay_mode"].isin(PRIMARY_REPLAY_MODES)]
    budget_counts = replay_rows.groupby(["environment", "order", "stage", "seed"])[
        "actual_replay_size"
    ].nunique()
    if (budget_counts > 1).any():
        raise ValueError("Uniform/high/low replay sizes differ within a condition.")
    return frame


def _quality_gap_statistics(condition_frame: pd.DataFrame) -> dict:
    statistics = {
        "analysis_unit": "environment × order × stage × replay_mode; seed-level values are averaged before correlation",
        "causal_interpretation": False,
        "overall": spearman_summary(condition_frame),
        "by_environment": {},
        "by_order": {},
    }
    for environment, group in condition_frame.groupby("environment", sort=True):
        statistics["by_environment"][environment] = spearman_summary(group)
    for order, group in condition_frame.groupby("order", sort=True):
        statistics["by_order"][order] = spearman_summary(group)
    return statistics


def _mean_std(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        "n": int(len(array)),
    }


def _format(mean: float, std: float) -> str:
    return f"{mean:.1f} ± {std:.1f}"


def aggregate(runs: list[dict], output_dir: Path) -> None:
    _check_fairness(runs)
    output_dir.mkdir(parents=True, exist_ok=True)
    (references, normalization_metadata) = _environment_references(runs)
    quality_gap_frame = _build_quality_gap_frame(runs, references)
    quality_columns = [
        "environment",
        "order",
        "stage",
        "seed",
        "replay_mode",
        "current_dataset_quality_label",
        "current_mean_episode_return",
        "current_median_episode_return",
        "current_transition_weighted_return",
        "replay_transition_weighted_return",
        "transition_weighted_quality_gap",
        "normalized_transition_weighted_quality_gap",
        "current_normalized_return",
        "replay_source_datasets",
        "replay_mean_episode_return",
        "replay_median_episode_return",
        "replay_normalized_return",
        "raw_quality_gap",
        "raw_median_quality_gap",
        "normalized_quality_gap",
        "evaluation_return",
        "matched_no_replay_return",
        "replay_effect",
        "normalized_replay_effect",
        "environment_reference_mean",
        "environment_reference_std",
        "environment_reference_n_episodes",
        "configured_replay_size",
        "actual_replay_size",
        "optimization_steps",
        "training_budget_fingerprint",
    ]
    quality_gap_frame[quality_columns].to_csv(
        output_dir / "quality_gap_analysis.csv", index=False, na_rep=""
    )
    primary_seed_rows = quality_gap_frame.loc[
        quality_gap_frame["replay_mode"].isin(PRIMARY_REPLAY_MODES)
    ].copy()
    condition_frame = aggregate_seed_conditions(primary_seed_rows)
    condition_frame.to_csv(output_dir / "quality_gap_conditions.csv", index=False)
    quality_statistics = _quality_gap_statistics(condition_frame)
    with (output_dir / "quality_gap_statistics.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(quality_statistics, handle, indent=2, allow_nan=False)
    with (output_dir / "environment_quality_normalization.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(normalization_metadata, handle, indent=2, allow_nan=False)
    compact_rows: list[dict] = []
    for row in condition_frame.to_dict(orient="records"):
        compact_rows.append(
            {
                "Environment": DISPLAY_NAMES[row["environment"]],
                "Order": "→".join(row["order"].split("-")),
                "Stage": int(row["stage"]),
                "Current dataset": row["current_dataset_quality_label"],
                "Replay": DISPLAY_NAMES[row["replay_mode"]],
                "Quality gap": f"{row['normalized_quality_gap_mean']:.3f} ± {row['normalized_quality_gap_std']:.3f}",
                "Replay effect": f"{row['normalized_replay_effect_mean']:.3f} ± {row['normalized_replay_effect_std']:.3f}",
                "Seeds": int(row["n_seeds"]),
            }
        )
    pd.DataFrame(compact_rows).to_csv(
        output_dir / "quality_gap_summary.csv", index=False
    )
    long_rows: list[dict] = []
    final_by_run: dict[tuple[str, str, str, int], dict] = {}
    for run in runs:
        final = run["final"]
        environment = final["environment"]
        order = "-".join(final["order"])
        replay = final["replay_mode"]
        seed = int(final["seed"])
        final_by_run[environment, order, replay, seed] = final
        for row in run["stage"].to_dict(orient="records"):
            long_rows.append(
                {
                    "environment": environment,
                    "order": order,
                    "replay": replay,
                    "seed": seed,
                    "stage": int(row["stage"]),
                    "trained_on": row["trained_on"],
                    "return_mean": float(row["return_mean"]),
                    "return_std_within_run": float(row["return_std"]),
                    "performance_delta": float(row["performance_delta"]),
                }
            )
    long = pd.DataFrame(long_rows)
    long.to_csv(output_dir / "all_stage_runs.csv", index=False)
    aggregate_rows: list[dict] = []
    for keys, group in long.groupby(
        ["environment", "order", "replay", "stage", "trained_on"], sort=True
    ):
        (environment, order, replay, stage, trained_on) = keys
        returns = group["return_mean"].to_numpy(dtype=float)
        deltas = group["performance_delta"].to_numpy(dtype=float)
        aggregate_rows.append(
            {
                "environment": environment,
                "order": order,
                "replay": replay,
                "stage": int(stage),
                "trained_on": trained_on,
                "return_mean": float(returns.mean()),
                "return_std_across_seeds": float(returns.std(ddof=1))
                if len(returns) > 1
                else 0.0,
                "delta_mean": float(deltas.mean()),
                "delta_std_across_seeds": float(deltas.std(ddof=1))
                if len(deltas) > 1
                else 0.0,
                "n_seeds": int(len(returns)),
            }
        )
    aggregate_frame = pd.DataFrame(aggregate_rows)
    aggregate_frame.to_csv(output_dir / "aggregate_table.csv", index=False)
    wide_rows: list[dict] = []
    for keys, group in aggregate_frame.groupby(
        ["environment", "order", "replay"], sort=True
    ):
        (environment, order, replay) = keys
        group = group.sort_values("stage")
        row = {
            "Environment": DISPLAY_NAMES[environment],
            "Order": "→".join(order.split("-")),
            "Replay": DISPLAY_NAMES[replay],
        }
        for _, stage_row in group.iterrows():
            stage = int(stage_row["stage"])
            label = "Final" if stage == int(group["stage"].max()) else f"Stage{stage}"
            row[label] = _format(
                stage_row["return_mean"], stage_row["return_std_across_seeds"]
            )
        wide_rows.append(row)
    pd.DataFrame(wide_rows).to_csv(output_dir / "stage_table.csv", index=False)
    final_groups: dict[tuple[str, str, str], dict] = {}
    for (environment, order, replay), group in long.groupby(
        ["environment", "order", "replay"], sort=True
    ):
        last_stage = group["stage"].max()
        values = group.loc[group["stage"] == last_stage, "return_mean"].tolist()
        final_groups[environment, order, replay] = _mean_std(values)
    paper_rows: list[dict] = []
    environment_orders = sorted({(key[0], key[1]) for key in final_groups})
    paper_columns = {
        "none": "None final",
        "uniform": "Uniform final",
        "high_return": "High-return final",
        "low_return": "Low-return final",
    }
    for environment, order in environment_orders:
        row = {
            "Environment": DISPLAY_NAMES[environment],
            "Order": "→".join(order.split("-")),
        }
        replay_candidates: dict[str, float] = {}
        for replay, column in paper_columns.items():
            summary = final_groups.get((environment, order, replay))
            row[column] = _format(summary["mean"], summary["std"]) if summary else ""
            if replay != "none" and summary:
                replay_candidates[replay] = float(summary["mean"])
        row["Best replay strategy"] = (
            DISPLAY_NAMES[max(replay_candidates, key=replay_candidates.get)]
            if replay_candidates
            else ""
        )
        paper_rows.append(row)
    paper = pd.DataFrame(paper_rows)
    paper.to_csv(output_dir / "paper_table.csv", index=False)
    effect_rows: list[dict] = []
    for environment, order in environment_orders:
        seeds = sorted(
            {
                key[3]
                for key in final_by_run
                if key[0] == environment and key[1] == order and (key[2] == "none")
            }
        )
        for replay in ("uniform", "high_return", "low_return", "stratified"):
            paired_effects: list[float] = []
            protection_effects: list[float] = []
            paired_seeds: list[int] = []
            for seed in seeds:
                baseline = final_by_run.get((environment, order, "none", seed))
                replayed = final_by_run.get((environment, order, replay, seed))
                if baseline is None or replayed is None:
                    continue
                paired_effects.append(
                    replayed["final_return_mean"] - baseline["final_return_mean"]
                )
                protection_effects.append(
                    replayed["performance_change_from_stage_1"]
                    - baseline["performance_change_from_stage_1"]
                )
                paired_seeds.append(seed)
            if paired_effects:
                replay_summary = _mean_std(paired_effects)
                protection_summary = _mean_std(protection_effects)
                effect_rows.append(
                    {
                        "environment": environment,
                        "order": order,
                        "replay": replay,
                        "paired_seeds": paired_seeds,
                        "replay_effect_mean": replay_summary["mean"],
                        "replay_effect_std": replay_summary["std"],
                        "protection_effect_mean": protection_summary["mean"],
                        "protection_effect_std": protection_summary["std"],
                        "n": replay_summary["n"],
                    }
                )
    pd.DataFrame(effect_rows).to_csv(output_dir / "replay_effects.csv", index=False)
    summary = {
        "completed_runs": len(runs),
        "stage_aggregates": aggregate_rows,
        "final_aggregates": [
            {"environment": key[0], "order": key[1], "replay": key[2], **value}
            for (key, value) in sorted(final_groups.items())
        ],
        "paired_replay_effects": effect_rows,
        "quality_gap_statistics": quality_statistics,
        "environment_quality_normalization": normalization_metadata,
        "definitions": {
            "replay_effect": "final_return_with_replay - final_return_without_replay, paired by seed",
            "protection_effect": "post-stage-1 change with replay minus post-stage-1 change without replay, paired by seed",
            "raw_quality_gap": "replay mean offline episode return - current dataset mean offline episode return",
            "normalized_quality_gap": "raw quality gap / pooled environment offline-episode return standard deviation",
            "normalized_replay_effect": "paired evaluation-return effect / pooled environment offline-episode return standard deviation",
        },
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)


def main() -> None:
    args = parse_args()
    runs = _load_completed_runs(args.results_dir)
    aggregate(runs, args.output_dir)
    print(f"Saved: {args.output_dir}")


if __name__ == "__main__":
    main()
