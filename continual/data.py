from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import minari
import numpy as np
import torch

from .config import DATASET_IDS, QUALITIES, transition_store_path

REQUIRED_ARRAYS = (
    "states.npy",
    "actions.npy",
    "rewards.npy",
    "next_states.npy",
    "terminated.npy",
    "truncated.npy",
    "episode_id.npy",
    "trajectory_return.npy",
)


def verify_remote_dataset_ids() -> dict[str, bool]:
    remote = minari.list_remote_datasets(
        prefix="mujoco", compatible_minari_version=True
    )
    return {
        dataset_id: dataset_id in remote
        for quality_map in DATASET_IDS.values()
        for dataset_id in quality_map.values()
    }


def ensure_local_dataset(dataset_id: str, download: bool = True):
    local = minari.list_local_datasets()
    if dataset_id not in local:
        if not download:
            raise FileNotFoundError(
                f"Minari dataset {dataset_id!r} is not local. Run prepare.py --download."
            )
        minari.download_dataset(dataset_id)
    return minari.load_dataset(dataset_id)


def store_is_complete(path: Path) -> bool:
    return (path / "metadata.json").is_file() and all(
        (path / name).is_file() for name in REQUIRED_ARRAYS
    )


def _create_memmap(path: Path, dtype, shape):
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def _episode_statistics(returns: np.ndarray, lengths: np.ndarray) -> dict:
    if len(returns) == 0:
        raise ValueError("Cannot summarize a dataset with no episodes.")
    return {
        "n_episodes": int(len(returns)),
        "n_transitions": int(lengths.sum()),
        "mean_episode_return": float(np.mean(returns)),
        "transition_weighted_return_mean": float(np.average(returns, weights=lengths)),
        "std_episode_return": float(np.std(returns, ddof=1))
        if len(returns) > 1
        else 0.0,
        "median_episode_return": float(np.median(returns)),
        "return_q25": float(np.quantile(returns, 0.25)),
        "return_q75": float(np.quantile(returns, 0.75)),
        "return_min": float(np.min(returns)),
        "return_max": float(np.max(returns)),
        "mean_episode_length": float(np.mean(lengths)),
    }


def prepare_transition_store(
    environment: str,
    quality: str,
    transitions_root: Path,
    *,
    download: bool = True,
    force: bool = False,
) -> Path:
    dataset_id = DATASET_IDS[environment][quality]
    output = transitions_root / environment / quality
    if store_is_complete(output) and (not force):
        return output
    dataset = ensure_local_dataset(dataset_id, download=download)
    obs_shape = dataset.observation_space.shape
    action_shape = dataset.action_space.shape
    if obs_shape is None or len(obs_shape) != 1:
        raise ValueError(
            f"{dataset_id}: expected vector observations, got {obs_shape}."
        )
    if action_shape is None or len(action_shape) != 1:
        raise ValueError(f"{dataset_id}: expected vector actions, got {action_shape}.")
    if output.exists():
        if not force:
            raise FileExistsError(
                f"Incomplete transition store at {output}; pass --force to rebuild it."
            )
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=False)
    total_steps = int(dataset.total_steps)
    obs_dim = int(obs_shape[0])
    action_dim = int(action_shape[0])
    arrays = {
        "states": _create_memmap(
            output / "states.npy", np.float32, (total_steps, obs_dim)
        ),
        "actions": _create_memmap(
            output / "actions.npy", np.float32, (total_steps, action_dim)
        ),
        "rewards": _create_memmap(output / "rewards.npy", np.float32, (total_steps,)),
        "next_states": _create_memmap(
            output / "next_states.npy", np.float32, (total_steps, obs_dim)
        ),
        "terminated": _create_memmap(
            output / "terminated.npy", np.uint8, (total_steps,)
        ),
        "truncated": _create_memmap(output / "truncated.npy", np.uint8, (total_steps,)),
        "episode_id": _create_memmap(
            output / "episode_id.npy", np.int32, (total_steps,)
        ),
        "trajectory_return": _create_memmap(
            output / "trajectory_return.npy", np.float32, (total_steps,)
        ),
    }
    cursor = 0
    episode_returns: list[float] = []
    episode_lengths: list[int] = []
    try:
        for episode_index, episode in enumerate(dataset.iterate_episodes()):
            observations = np.asarray(episode.observations, dtype=np.float32)
            actions = np.asarray(episode.actions, dtype=np.float32)
            rewards = np.asarray(episode.rewards, dtype=np.float32).reshape(-1)
            terminated = np.asarray(episode.terminations, dtype=np.uint8).reshape(-1)
            truncated = np.asarray(episode.truncations, dtype=np.uint8).reshape(-1)
            n_steps = len(actions)
            if len(observations) != n_steps + 1:
                raise ValueError(
                    f"{dataset_id}, episode {episode_index}: expected {n_steps + 1} observations, got {len(observations)}."
                )
            if not len(rewards) == len(terminated) == len(truncated) == n_steps:
                raise ValueError(
                    f"{dataset_id}, episode {episode_index}: transition lengths differ."
                )
            end = cursor + n_steps
            if end > total_steps:
                raise ValueError(f"{dataset_id}: episode data exceed total_steps.")
            episode_return = float(rewards.sum(dtype=np.float64))
            arrays["states"][cursor:end] = observations[:-1]
            arrays["actions"][cursor:end] = actions
            arrays["rewards"][cursor:end] = rewards
            arrays["next_states"][cursor:end] = observations[1:]
            arrays["terminated"][cursor:end] = terminated
            arrays["truncated"][cursor:end] = truncated
            arrays["episode_id"][cursor:end] = episode_index
            arrays["trajectory_return"][cursor:end] = episode_return
            episode_returns.append(episode_return)
            episode_lengths.append(n_steps)
            cursor = end
    except Exception:
        for array in arrays.values():
            array.flush()
        raise
    if cursor != total_steps:
        raise ValueError(f"{dataset_id}: wrote {cursor} of {total_steps} transitions.")
    for array in arrays.values():
        array.flush()
    stats = _episode_statistics(
        np.asarray(episode_returns, dtype=np.float64),
        np.asarray(episode_lengths, dtype=np.int64),
    )
    metadata = {
        "environment": environment,
        "dataset": quality,
        "dataset_id": dataset_id,
        "observation_dim": obs_dim,
        "action_dim": action_dim,
        **stats,
    }
    with (output / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    return output


def prepare_environment_datasets(
    environment: str,
    transitions_root: Path,
    *,
    download: bool = True,
    force: bool = False,
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    dimensions: set[tuple[int, int]] = set()
    for quality in QUALITIES:
        resolved = transition_store_path(transitions_root, environment, quality)
        if not store_is_complete(resolved) or force:
            resolved = prepare_transition_store(
                environment, quality, transitions_root, download=download, force=force
            )
        store = TransitionStore(resolved, environment, quality)
        expected_id = DATASET_IDS[environment][quality]
        if store.dataset_id != expected_id:
            raise ValueError(
                f"{resolved} contains {store.dataset_id!r}, expected {expected_id!r}."
            )
        dimensions.add((store.obs_dim, store.action_dim))
        paths[quality] = resolved
    if len(dimensions) != 1:
        raise ValueError(
            f"Observation/action dimensions differ within {environment}: {dimensions}."
        )
    return paths


@dataclass(frozen=True)
class EpisodeInfo:
    episode_id: int
    start: int
    length: int
    episode_return: float


class TransitionStore:
    """Read transitions and episode metadata from a memory-mapped dataset."""

    def __init__(self, root: Path, environment: str, quality: str) -> None:
        if not store_is_complete(root):
            raise FileNotFoundError(f"Incomplete transition store: {root}")
        self.root = root
        self.environment = environment
        self.quality = quality
        with (root / "metadata.json").open(encoding="utf-8") as handle:
            self.metadata = json.load(handle)
        self.dataset_id = self.metadata.get(
            "dataset_id", DATASET_IDS[environment][quality]
        )
        if f"/{environment}/" not in self.dataset_id:
            raise ValueError(
                f"Dataset {self.dataset_id!r} does not belong to {environment!r}."
            )
        self.states = np.load(root / "states.npy", mmap_mode="r")
        self.actions = np.load(root / "actions.npy", mmap_mode="r")
        self.rewards = np.load(root / "rewards.npy", mmap_mode="r")
        self.next_states = np.load(root / "next_states.npy", mmap_mode="r")
        self.terminated = np.load(root / "terminated.npy", mmap_mode="r")
        self.truncated = np.load(root / "truncated.npy", mmap_mode="r")
        self.episode_ids = np.load(root / "episode_id.npy", mmap_mode="r")
        self.trajectory_returns = np.load(root / "trajectory_return.npy", mmap_mode="r")
        self.n = int(len(self.states))
        lengths = {
            len(self.actions),
            len(self.rewards),
            len(self.next_states),
            len(self.terminated),
            len(self.truncated),
            len(self.episode_ids),
            len(self.trajectory_returns),
            self.n,
        }
        if len(lengths) != 1:
            raise ValueError(f"Inconsistent array lengths in {root}.")
        self.obs_dim = int(self.states.shape[1])
        self.action_dim = int(self.actions.shape[1])
        self._episodes: tuple[EpisodeInfo, ...] | None = None

    def episodes(self) -> tuple[EpisodeInfo, ...]:
        if self._episodes is None:
            ids = np.asarray(self.episode_ids)
            if len(ids) == 0:
                raise ValueError(f"No transitions in {self.root}.")
            boundaries = np.flatnonzero(ids[1:] != ids[:-1]) + 1
            starts = np.concatenate(([0], boundaries))
            ends = np.concatenate((boundaries, [self.n]))
            self._episodes = tuple(
                EpisodeInfo(
                    episode_id=int(ids[start]),
                    start=int(start),
                    length=int(end - start),
                    episode_return=float(self.trajectory_returns[start]),
                )
                for (start, end) in zip(starts, ends)
            )
            if len({episode.episode_id for episode in self._episodes}) != len(
                self._episodes
            ):
                raise ValueError(f"Episodes are not contiguous in {self.root}.")
        return self._episodes

    def statistics(self) -> dict:
        episodes = self.episodes()
        returns = np.asarray([episode.episode_return for episode in episodes])
        lengths = np.asarray([episode.length for episode in episodes])
        return {
            "environment": self.environment,
            "quality": self.quality,
            "dataset_id": self.dataset_id,
            "observation_dim": self.obs_dim,
            "action_dim": self.action_dim,
            **_episode_statistics(returns, lengths),
        }

    def random_indices(self, batch_size: int, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, self.n, size=batch_size, dtype=np.int64)

    def batch_from_indices(
        self, indices: np.ndarray, device: torch.device, reward_scale: float
    ) -> dict[str, torch.Tensor]:

        def tensor(array: np.ndarray) -> torch.Tensor:
            values = np.asarray(array[indices], dtype=np.float32)
            return torch.from_numpy(values).to(device=device, non_blocking=True)

        return {
            "state": tensor(self.states),
            "action": tensor(self.actions),
            "reward": tensor(self.rewards).unsqueeze(-1) * reward_scale,
            "next_state": tensor(self.next_states),
            "terminated": tensor(self.terminated).unsqueeze(-1),
        }


def load_environment_stores(
    environment: str,
    transitions_root: Path,
    qualities: Iterable[str] = QUALITIES,
    *,
    prepare_missing: bool = True,
) -> dict[str, TransitionStore]:
    stores: dict[str, TransitionStore] = {}
    for quality in qualities:
        path = transition_store_path(transitions_root, environment, quality)
        if not store_is_complete(path):
            if not prepare_missing:
                raise FileNotFoundError(f"Missing transition store: {path}")
            path = prepare_transition_store(
                environment, quality, transitions_root, download=True
            )
        stores[quality] = TransitionStore(path, environment, quality)
    dimensions = {(store.obs_dim, store.action_dim) for store in stores.values()}
    if len(dimensions) != 1:
        raise ValueError(f"Incompatible stores for {environment}: {dimensions}.")
    return stores


@dataclass
class StateNormalizer:
    """Observation statistics computed once and reused across training stages."""

    mean: np.ndarray
    std: np.ndarray
    source: str

    @classmethod
    def from_stores(
        cls, stores: list[TransitionStore], source: str, chunk_size: int = 100000
    ) -> StateNormalizer:
        if not stores:
            raise ValueError("At least one store is required for normalization.")
        dim = stores[0].obs_dim
        count = 0
        sum_x = np.zeros(dim, dtype=np.float64)
        sum_x2 = np.zeros(dim, dtype=np.float64)
        for store in stores:
            if store.obs_dim != dim:
                raise ValueError("Cannot normalize stores with different dimensions.")
            for start in range(0, store.n, chunk_size):
                values = np.asarray(
                    store.states[start : start + chunk_size], dtype=np.float64
                )
                count += len(values)
                sum_x += values.sum(axis=0)
                sum_x2 += np.square(values).sum(axis=0)
        mean = sum_x / count
        variance = np.maximum(sum_x2 / count - np.square(mean), 0.0)
        std = np.maximum(np.sqrt(variance), 0.001)
        return cls(mean.astype(np.float32), std.astype(np.float32), source)

    def tensors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.as_tensor(self.mean, dtype=torch.float32, device=device),
            torch.as_tensor(self.std, dtype=torch.float32, device=device),
        )


def calculate_fixed_reward_scale(stores: list[TransitionStore]) -> tuple[float, dict]:
    returns = np.concatenate(
        [
            np.asarray([episode.episode_return for episode in store.episodes()])
            for store in stores
        ]
    )
    value_range = float(np.max(returns) - np.min(returns))
    if value_range <= 0:
        raise ValueError("Cannot scale rewards with a non-positive return range.")
    scale = 1000.0 / value_range
    return (
        scale,
        {
            "mode": "fixed_at_start",
            "source_datasets": [store.quality for store in stores],
            "min_episode_return": float(np.min(returns)),
            "max_episode_return": float(np.max(returns)),
            "scale": scale,
        },
    )


def _transition_fingerprint(stores: dict[str, TransitionStore]) -> str:
    digest = hashlib.sha256()
    for quality in QUALITIES:
        store = stores[quality]
        digest.update(quality.encode())
        for name in REQUIRED_ARRAYS:
            digest.update(name.encode())
            with (store.root / name).open("rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
    return digest.hexdigest()


def load_shared_reward_scale(
    environment: str,
    transitions_root: Path,
    calibration_root: Path,
    *,
    prepare_missing: bool = True,
) -> tuple[float, dict]:
    path = calibration_root / f"{environment}.json"
    sources = {quality: DATASET_IDS[environment][quality] for quality in QUALITIES}
    stores = load_environment_stores(
        environment, transitions_root, QUALITIES, prepare_missing=prepare_missing
    )
    fingerprint = _transition_fingerprint(stores)
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        if (
            metadata.get("mode") != "shared"
            or metadata.get("environment") != environment
            or metadata.get("dataset_ids") != sources
            or not np.isfinite(metadata["scale"])
            or metadata["scale"] <= 0
        ):
            raise ValueError(f"Incompatible reward calibration: {path}")
        saved_fingerprint = metadata.get("transition_fingerprint")
        if saved_fingerprint is not None:
            if saved_fingerprint != fingerprint:
                raise ValueError(
                    f"Transition data differs from reward calibration: {path}"
                )
            return float(metadata["scale"]), metadata
        scale, current = calculate_fixed_reward_scale([stores[q] for q in QUALITIES])
        if any(
            metadata.get(key) != current[key]
            for key in (
                "scale",
                "min_episode_return",
                "max_episode_return",
                "source_datasets",
            )
        ):
            raise ValueError(f"Incompatible reward calibration: {path}")
    else:
        scale, metadata = calculate_fixed_reward_scale([stores[q] for q in QUALITIES])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Reward scale must be finite and positive.")
    metadata.pop("transitions_root", None)
    metadata.update(
        mode="shared",
        environment=environment,
        dataset_ids=sources,
        transition_fingerprint=fingerprint,
    )
    calibration_root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=calibration_root, delete=False
    ) as handle:
        temporary_path = Path(handle.name)
        try:
            json.dump(metadata, handle, indent=2, allow_nan=False)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
    temporary_path.replace(path)
    return scale, metadata
