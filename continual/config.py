from __future__ import annotations

from pathlib import Path

ENVIRONMENTS = ("halfcheetah", "hopper", "walker2d")
QUALITIES = ("simple", "medium", "expert")
REPLAY_MODES = ("none", "uniform", "high_return", "low_return", "stratified")
MAIN_ORDERS = (("simple", "medium", "expert"), ("expert", "medium", "simple"))
ALL_ORDERS = (
    ("simple", "medium", "expert"),
    ("simple", "expert", "medium"),
    ("medium", "simple", "expert"),
    ("medium", "expert", "simple"),
    ("expert", "simple", "medium"),
    ("expert", "medium", "simple"),
)
DATASET_IDS = {
    env: {quality: f"mujoco/{env}/{quality}-v0" for quality in QUALITIES}
    for env in ENVIRONMENTS
}
DISPLAY_NAMES = {
    "halfcheetah": "HalfCheetah",
    "hopper": "Hopper",
    "walker2d": "Walker2d",
    "none": "No replay",
    "uniform": "Uniform replay",
    "high_return": "High-return replay",
    "low_return": "Low-return replay",
    "stratified": "Stratified replay",
}


def validate_environment(environment: str) -> str:
    environment = environment.lower()
    if environment not in ENVIRONMENTS:
        raise ValueError(
            f"Unknown environment {environment!r}; expected one of {ENVIRONMENTS}."
        )
    return environment


def validate_order(order: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    parsed = tuple(item.lower() for item in order)
    if not parsed:
        raise ValueError("Dataset order cannot be empty.")
    unknown = sorted(set(parsed) - set(QUALITIES))
    if unknown:
        raise ValueError(f"Unknown dataset qualities: {unknown}.")
    if len(parsed) > 1 and len(set(parsed)) != len(parsed):
        raise ValueError("A continual order cannot repeat a dataset quality.")
    return parsed


def order_name(order: tuple[str, ...] | list[str]) -> str:
    return "-".join(order)


def transition_store_path(
    transitions_root: Path, environment: str, quality: str
) -> Path:
    nested = transitions_root / environment / quality
    if nested.exists():
        return nested
    legacy = transitions_root / quality
    if environment == "halfcheetah" and legacy.exists():
        return legacy
    return nested
