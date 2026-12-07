from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .data import EpisodeInfo, TransitionStore


@dataclass(frozen=True)
class HistoricalStore:
    stage: int
    store: TransitionStore


@dataclass(frozen=True)
class ReplayEpisode:
    store_slot: int
    source_stage: int
    source_quality: str
    episode: EpisodeInfo


def _return_summary(values: np.ndarray, prefix: str = "") -> dict[str, float]:
    if len(values) == 0:
        return {
            f"{prefix}return_mean": float("nan"),
            f"{prefix}return_std": float("nan"),
            f"{prefix}return_min": float("nan"),
            f"{prefix}return_q10": float("nan"),
            f"{prefix}return_q25": float("nan"),
            f"{prefix}return_median": float("nan"),
            f"{prefix}return_q75": float("nan"),
            f"{prefix}return_q90": float("nan"),
            f"{prefix}return_max": float("nan"),
        }
    return {
        f"{prefix}return_mean": float(np.mean(values)),
        f"{prefix}return_std": float(np.std(values, ddof=1))
        if len(values) > 1
        else 0.0,
        f"{prefix}return_min": float(np.min(values)),
        f"{prefix}return_q10": float(np.quantile(values, 0.1)),
        f"{prefix}return_q25": float(np.quantile(values, 0.25)),
        f"{prefix}return_median": float(np.median(values)),
        f"{prefix}return_q75": float(np.quantile(values, 0.75)),
        f"{prefix}return_q90": float(np.quantile(values, 0.9)),
        f"{prefix}return_max": float(np.max(values)),
    }


def _candidate_episodes(
    all_episodes: list[ReplayEpisode], mode: str, quality_fraction: float, budget: int
) -> list[ReplayEpisode]:
    if mode == "uniform":
        return list(all_episodes)
    reverse = mode == "high_return"
    ranked = sorted(
        all_episodes, key=lambda item: item.episode.episode_return, reverse=reverse
    )
    target_count = max(1, int(np.ceil(len(ranked) * quality_fraction)))
    candidates = ranked[:target_count]
    candidate_transitions = sum(item.episode.length for item in candidates)
    while candidate_transitions < budget and target_count < len(ranked):
        candidate_transitions += ranked[target_count].episode.length
        target_count += 1
    return ranked[:target_count]


def _sample_from_episodes(
    candidates: list[ReplayEpisode], budget: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not candidates or budget <= 0:
        return (
            np.empty(0, dtype=np.int16),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    lengths = np.asarray([item.episode.length for item in candidates], dtype=np.int64)
    cumulative = np.cumsum(lengths)
    total = int(cumulative[-1])
    sample_size = min(budget, total)
    positions = rng.choice(total, size=sample_size, replace=False)
    episode_positions = np.searchsorted(cumulative, positions, side="right")
    previous = np.where(episode_positions == 0, 0, cumulative[episode_positions - 1])
    offsets = positions - previous
    slots = np.asarray(
        [candidates[position].store_slot for position in episode_positions],
        dtype=np.int16,
    )
    indices = np.asarray(
        [
            candidates[position].episode.start + int(offset)
            for (position, offset) in zip(episode_positions, offsets)
        ],
        dtype=np.int64,
    )
    episode_ids = np.asarray(
        [candidates[position].episode.episode_id for position in episode_positions],
        dtype=np.int64,
    )
    returns = np.asarray(
        [candidates[position].episode.episode_return for position in episode_positions],
        dtype=np.float64,
    )
    return (slots, indices, episode_ids, returns)


class ReplayBuffer:
    """A fixed selection of transitions from completed historical stages."""

    def __init__(
        self,
        *,
        stores: list[HistoricalStore],
        slots: np.ndarray,
        indices: np.ndarray,
        episode_ids: np.ndarray,
        trajectory_returns: np.ndarray,
        mode: str,
        requested_budget: int,
        candidate_episodes: int,
        candidate_transitions: int,
        historical_episodes: int,
        historical_transitions: int,
        stage: int,
    ) -> None:
        self.stores = stores
        self.slots = slots
        self.indices = indices
        self.episode_ids = episode_ids
        self.trajectory_returns = trajectory_returns
        self.mode = mode
        self.requested_budget = requested_budget
        self.candidate_episodes = candidate_episodes
        self.candidate_transitions = candidate_transitions
        self.historical_episodes = historical_episodes
        self.historical_transitions = historical_transitions
        self.stage = stage
        if (
            not len(slots)
            == len(indices)
            == len(episode_ids)
            == len(trajectory_returns)
        ):
            raise ValueError("Replay buffer arrays have different lengths.")
        if any(source.stage >= stage for source in stores):
            raise ValueError("Replay contains current- or future-stage data.")

    @property
    def n(self) -> int:
        return int(len(self.indices))

    @classmethod
    def build(
        cls,
        historical: list[HistoricalStore],
        *,
        mode: str,
        budget: int,
        quality_fraction: float,
        seed: int,
        stage: int,
    ) -> ReplayBuffer:
        if mode not in {"uniform", "high_return", "low_return", "stratified"}:
            raise ValueError(f"Cannot build a replay buffer for mode {mode!r}.")
        if not historical:
            raise ValueError("Replay requires at least one completed historical stage.")
        if budget <= 0:
            raise ValueError("Replay budget must be positive.")
        if not 0.0 < quality_fraction <= 1.0:
            raise ValueError("quality_fraction must be in (0, 1].")
        if any(item.stage >= stage for item in historical):
            raise ValueError("Historical replay input includes current/future data.")
        all_episodes = [
            ReplayEpisode(slot, item.stage, item.store.quality, episode)
            for (slot, item) in enumerate(historical)
            for episode in item.store.episodes()
        ]
        historical_transitions = sum(item.episode.length for item in all_episodes)
        if historical_transitions == 0:
            raise ValueError("Historical replay data is empty.")
        rng = np.random.default_rng(seed)
        if mode == "stratified":
            ranked = sorted(all_episodes, key=lambda item: item.episode.episode_return)
            strata = [list(group) for group in np.array_split(ranked, 3)]
            capacities = np.asarray(
                [sum(item.episode.length for item in group) for group in strata]
            )
            allocations = np.zeros(len(strata), dtype=np.int64)
            remaining = min(budget, historical_transitions)
            while remaining:
                active = np.flatnonzero(allocations < capacities)
                base, extra = divmod(remaining, len(active))
                increments = np.minimum(
                    base + (np.arange(len(active)) < extra),
                    capacities[active] - allocations[active],
                )
                allocations[active] += increments
                remaining -= int(increments.sum())
            parts = [
                _sample_from_episodes(group, int(size), rng)
                for group, size in zip(strata, allocations)
            ]
            (slots, indices, episode_ids, returns) = (
                np.concatenate([part[field] for part in parts]) for field in range(4)
            )
            candidates = all_episodes
        else:
            candidates = _candidate_episodes(
                all_episodes, mode, quality_fraction, budget
            )
            (slots, indices, episode_ids, returns) = _sample_from_episodes(
                candidates, budget, rng
            )
        candidate_transitions = sum(item.episode.length for item in candidates)
        return cls(
            stores=historical,
            slots=slots,
            indices=indices,
            episode_ids=episode_ids,
            trajectory_returns=returns,
            mode=mode,
            requested_budget=budget,
            candidate_episodes=len(candidates),
            candidate_transitions=candidate_transitions,
            historical_episodes=len(all_episodes),
            historical_transitions=historical_transitions,
            stage=stage,
        )

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
        reward_scale: float,
    ) -> dict[str, torch.Tensor]:
        memory_positions = rng.integers(0, self.n, size=batch_size)
        selected_slots = self.slots[memory_positions]
        keys = ("state", "action", "reward", "next_state", "terminated")
        output: dict[str, torch.Tensor] = {}
        for slot in np.unique(selected_slots):
            batch_positions = np.flatnonzero(selected_slots == slot)
            transition_indices = self.indices[memory_positions[batch_positions]]
            batch = self.stores[int(slot)].store.batch_from_indices(
                transition_indices, device, reward_scale
            )
            for key in keys:
                if key not in output:
                    shape = (batch_size, *batch[key].shape[1:])
                    output[key] = torch.empty(
                        shape, dtype=batch[key].dtype, device=device
                    )
                positions_tensor = torch.as_tensor(
                    batch_positions, dtype=torch.long, device=device
                )
                output[key][positions_tensor] = batch[key]
        return output

    def statistics_rows(
        self, current_transitions: int, replay_batch_fraction: float
    ) -> list[dict]:
        rows: list[dict] = []
        for slot_value, source in [(None, None)] + [
            (slot, item) for (slot, item) in enumerate(self.stores)
        ]:
            if slot_value is None:
                mask = np.ones(self.n, dtype=bool)
                source_dataset = "all_historical"
                source_stage: int | str = "all"
            else:
                mask = self.slots == slot_value
                source_dataset = source.store.quality
                source_stage = source.stage
            buffer_returns = self.trajectory_returns[mask]
            pairs = {
                (int(slot), int(episode_id)): float(value)
                for (slot, episode_id, value) in zip(
                    self.slots[mask], self.episode_ids[mask], buffer_returns
                )
            }
            trajectory_returns = np.asarray(list(pairs.values()), dtype=np.float64)
            row = {
                "stage": self.stage,
                "replay_mode": self.mode,
                "source_dataset": source_dataset,
                "source_stage": source_stage,
                "n_trajectories": int(len(pairs)),
                "n_transitions": int(mask.sum()),
                "requested_replay_size": self.requested_budget,
                "actual_replay_size": self.n,
                "current_transitions": current_transitions,
                "replay_percent_of_current": 100.0 * self.n / current_transitions,
                "replay_batch_fraction": replay_batch_fraction,
                "candidate_trajectories": self.candidate_episodes,
                "candidate_transitions": self.candidate_transitions,
                "historical_trajectories": self.historical_episodes,
                "historical_transitions": self.historical_transitions,
                **_return_summary(trajectory_returns),
                **_return_summary(buffer_returns, prefix="transition_weighted_"),
            }
            rows.append(row)
        return rows


def concatenate_batches(
    current: dict[str, torch.Tensor],
    replay: dict[str, torch.Tensor] | None,
    rng: np.random.Generator,
) -> dict[str, torch.Tensor]:
    if replay is None:
        return current
    batch = {key: torch.cat((current[key], replay[key]), dim=0) for key in current}
    permutation = torch.as_tensor(
        rng.permutation(len(next(iter(batch.values())))),
        dtype=torch.long,
        device=next(iter(batch.values())).device,
    )
    return {key: values[permutation] for (key, values) in batch.items()}
