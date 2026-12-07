from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import QUALITIES

PAIR_KEYS = ("environment", "order", "stage", "seed")
CONDITION_KEYS = ("environment", "order", "stage", "replay_mode")
PRIMARY_REPLAY_MODES = ("uniform", "high_return", "low_return")


class MissingNoReplayBaselineError(ValueError):
    pass


@dataclass(frozen=True)
class EnvironmentReference:
    mean: float
    std: float
    n_episodes: int
    ddof: int = 1
    method: str = "pooled_offline_episode_return_zscore"

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "source_qualities": list(QUALITIES),
            "n_episodes": self.n_episodes,
            "mean_episode_return": self.mean,
            "std_episode_return": self.std,
            "ddof": self.ddof,
        }


def pooled_environment_reference(
    dataset_statistics: dict[str, dict],
) -> EnvironmentReference:
    missing = set(QUALITIES) - set(dataset_statistics)
    if missing:
        raise ValueError(
            f"Environment statistics are missing qualities: {sorted(missing)}"
        )
    counts: list[int] = []
    means: list[float] = []
    standard_deviations: list[float] = []
    environments: set[str] = set()
    for quality in QUALITIES:
        statistics = dataset_statistics[quality]
        counts.append(int(statistics["n_episodes"]))
        means.append(float(statistics["mean_episode_return"]))
        standard_deviations.append(float(statistics["std_episode_return"]))
        if "environment" in statistics:
            environments.add(str(statistics["environment"]))
    if len(environments) > 1:
        raise ValueError(
            f"Statistics mix multiple environments: {sorted(environments)}"
        )
    if any(count <= 0 for count in counts):
        raise ValueError("Every quality must contain at least one episode.")
    total = int(sum(counts))
    if total <= 1:
        raise ValueError("At least two pooled episodes are required.")
    pooled_mean = float(np.average(means, weights=counts))
    sum_squared_deviations = sum(
        (count - 1) * std**2 + count * (mean - pooled_mean) ** 2
        for (count, mean, std) in zip(counts, means, standard_deviations)
    )
    pooled_std = float(np.sqrt(sum_squared_deviations / (total - 1)))
    if not np.isfinite(pooled_std) or pooled_std <= 0:
        raise ValueError("Environment reference standard deviation is not positive.")
    return EnvironmentReference(pooled_mean, pooled_std, total)


def normalize_return(value: float, reference: EnvironmentReference) -> float:
    return (float(value) - reference.mean) / reference.std


def calculate_quality_gap(
    *,
    replay_mean: float,
    replay_median: float,
    current_mean: float,
    current_median: float,
    reference: EnvironmentReference,
) -> dict[str, float]:
    replay_normalized = normalize_return(replay_mean, reference)
    current_normalized = normalize_return(current_mean, reference)
    return {
        "replay_mean_episode_return": float(replay_mean),
        "replay_median_episode_return": float(replay_median),
        "current_mean_episode_return": float(current_mean),
        "current_median_episode_return": float(current_median),
        "replay_normalized_return": replay_normalized,
        "current_normalized_return": current_normalized,
        "raw_quality_gap": float(replay_mean - current_mean),
        "raw_median_quality_gap": float(replay_median - current_median),
        "normalized_quality_gap": replay_normalized - current_normalized,
    }


def attach_paired_replay_effects(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        *PAIR_KEYS,
        "replay_mode",
        "evaluation_return",
        "environment_reference_std",
        "training_budget_fingerprint",
        "current_dataset_quality_label",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Quality-gap frame is missing columns: {sorted(missing)}")
    output = frame.copy()
    baselines = output.loc[output["replay_mode"] == "none"]
    if baselines.duplicated(list(PAIR_KEYS)).any():
        duplicates = baselines.loc[
            baselines.duplicated(list(PAIR_KEYS), keep=False), list(PAIR_KEYS)
        ]
        raise ValueError(f"Duplicate no-replay baselines:\n{duplicates}")
    baseline_index = {
        tuple(row[key] for key in PAIR_KEYS): row for (_, row) in baselines.iterrows()
    }
    matched_returns: list[float] = []
    replay_effects: list[float] = []
    normalized_effects: list[float] = []
    for _, row in output.iterrows():
        key = tuple(row[item] for item in PAIR_KEYS)
        baseline = baseline_index.get(key)
        if baseline is None:
            raise MissingNoReplayBaselineError(
                "Missing no-replay baseline for "
                + ", ".join(f"{name}={value}" for (name, value) in zip(PAIR_KEYS, key))
            )
        if (
            row["training_budget_fingerprint"]
            != baseline["training_budget_fingerprint"]
        ):
            raise ValueError(f"Training-budget mismatch for paired condition {key}.")
        if (
            row["current_dataset_quality_label"]
            != baseline["current_dataset_quality_label"]
        ):
            raise ValueError(f"Current-dataset mismatch for paired condition {key}.")
        reference_std = float(row["environment_reference_std"])
        if not np.isclose(
            reference_std,
            float(baseline["environment_reference_std"]),
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(f"Environment-normalization mismatch for {key}.")
        effect = float(row["evaluation_return"] - baseline["evaluation_return"])
        matched_returns.append(float(baseline["evaluation_return"]))
        replay_effects.append(effect)
        normalized_effects.append(effect / reference_std)
    output["matched_no_replay_return"] = matched_returns
    output["replay_effect"] = replay_effects
    output["normalized_replay_effect"] = normalized_effects
    return output


def aggregate_seed_conditions(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        *CONDITION_KEYS,
        "seed",
        "raw_quality_gap",
        "normalized_quality_gap",
        "replay_effect",
        "normalized_replay_effect",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Seed-level frame is missing columns: {sorted(missing)}")
    rows: list[dict] = []
    numeric_columns = (
        "raw_quality_gap",
        "normalized_quality_gap",
        "replay_effect",
        "normalized_replay_effect",
    )
    for keys, group in frame.groupby(list(CONDITION_KEYS), sort=True, dropna=False):
        row = dict(zip(CONDITION_KEYS, keys))
        current_labels = group["current_dataset_quality_label"].dropna().unique()
        if len(current_labels) != 1:
            raise ValueError(f"Current dataset changes within condition {keys}.")
        row["current_dataset_quality_label"] = current_labels[0]
        represented_sources = {
            source
            for value in group["replay_source_datasets"].dropna().astype(str)
            for source in value.split("+")
            if source
        }
        historical_order = str(row["order"]).split("-")[: int(row["stage"]) - 1]
        row["replay_source_datasets"] = "+".join(
            source for source in historical_order if source in represented_sources
        )
        row["n_seeds"] = int(group["seed"].nunique())
        for column in numeric_columns:
            values = group[column].to_numpy(dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {column} values in condition {keys}.")
            row[f"{column}_mean"] = float(np.mean(values))
            row[f"{column}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)


def spearman_summary(
    condition_frame: pd.DataFrame,
    *,
    x_column: str = "normalized_quality_gap_mean",
    y_column: str = "normalized_replay_effect_mean",
) -> dict:
    finite = (
        condition_frame[[x_column, y_column]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    count = int(len(finite))
    result = {
        "number_of_conditions": count,
        "spearman_rho": None,
        "inference": "descriptive",
    }
    if count < 3:
        return result
    x = finite[x_column].to_numpy(dtype=np.float64)
    y = finite[y_column].to_numpy(dtype=np.float64)
    if np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
        return result
    result["spearman_rho"] = float(pd.Series(x).rank().corr(pd.Series(y).rank()))
    return result
