from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from continual.config import DISPLAY_NAMES, ENVIRONMENTS

MODES = ("none", "uniform", "high_return", "low_return")
COLORS = {
    "none": "#222222",
    "uniform": "#4C78A8",
    "high_return": "#54A24B",
    "low_return": "#E45756",
}
MARKERS = {"none": "o", "uniform": "s", "high_return": "^", "low_return": "D"}
ORDERS = {
    "simple-medium-expert": (
        "figure1_improving",
        "figure_improving_quality",
        "Improving data quality",
    ),
    "expert-medium-simple": (
        "figure2_degrading",
        "figure_degrading_quality",
        "Degrading data quality",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create publication-ready figures.")
    parser.add_argument(
        "--aggregate-dir", type=Path, default=Path("results/aggregated")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    parser.add_argument(
        "--formats", nargs="+", choices=("png", "pdf"), default=("png", "pdf")
    )
    parser.add_argument("--stage-curves", action="store_true")
    return parser.parse_args()


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig: plt.Figure, base: Path, formats: list[str]) -> None:
    for extension in formats:
        fig.savefig(base.with_suffix(f".{extension}"), bbox_inches="tight")
    plt.close(fig)


def plot_stage_curves(
    aggregates: pd.DataFrame, output_dir: Path, formats: list[str]
) -> None:
    for order, (figure_name, combined_name, title) in ORDERS.items():
        order_data = aggregates.loc[aggregates["order"] == order]
        environments = [
            environment
            for environment in ENVIRONMENTS
            if not order_data.loc[order_data["environment"] == environment].empty
        ]
        for environment in ENVIRONMENTS:
            data = order_data.loc[order_data["environment"] == environment]
            if data.empty:
                continue
            (fig, axis) = plt.subplots(figsize=(4.2, 3.0))
            for mode in MODES:
                values = data.loc[data["replay"] == mode].sort_values("stage")
                if values.empty:
                    continue
                x = values["stage"].to_numpy(dtype=float)
                y = values["return_mean"].to_numpy(dtype=float)
                n = values["n_seeds"].to_numpy(dtype=float)
                std = values["return_std_across_seeds"].to_numpy(dtype=float)
                ci = np.where(n > 1, 1.96 * std / np.sqrt(n), 0.0)
                axis.plot(
                    x,
                    y,
                    color=COLORS[mode],
                    marker=MARKERS[mode],
                    linewidth=1.8,
                    markersize=4.5,
                    label=DISPLAY_NAMES[mode],
                )
                axis.fill_between(x, y - ci, y + ci, color=COLORS[mode], alpha=0.16)
            stages = sorted(data["stage"].unique())
            labels = [
                str(data.loc[data["stage"] == stage, "trained_on"].iloc[0]).capitalize()
                for stage in stages
            ]
            axis.set_xticks(stages, labels)
            axis.set_xlabel("Dataset received")
            axis.set_ylabel("Evaluation return")
            axis.set_title(f"{DISPLAY_NAMES[environment]} — {title}")
            axis.grid(axis="y", color="#dddddd", linewidth=0.6)
            axis.legend(frameon=False)
            fig.tight_layout()
            _save(fig, output_dir / f"{figure_name}_{environment}", formats)
        if not environments:
            continue
        (fig, axes) = plt.subplots(
            1, len(environments), figsize=(3.45 * len(environments), 2.9), squeeze=False
        )
        for axis, environment in zip(axes[0], environments):
            data = order_data.loc[order_data["environment"] == environment]
            for mode in MODES:
                values = data.loc[data["replay"] == mode].sort_values("stage")
                if values.empty:
                    continue
                x = values["stage"].to_numpy(dtype=float)
                y = values["return_mean"].to_numpy(dtype=float)
                n = values["n_seeds"].to_numpy(dtype=float)
                std = values["return_std_across_seeds"].to_numpy(dtype=float)
                ci = np.where(n > 1, 1.96 * std / np.sqrt(n), 0.0)
                axis.plot(
                    x,
                    y,
                    color=COLORS[mode],
                    marker=MARKERS[mode],
                    linewidth=1.6,
                    markersize=4,
                    label=DISPLAY_NAMES[mode],
                )
                axis.fill_between(x, y - ci, y + ci, color=COLORS[mode], alpha=0.14)
            stages = sorted(data["stage"].unique())
            labels = [
                str(data.loc[data["stage"] == stage, "trained_on"].iloc[0]).capitalize()
                for stage in stages
            ]
            axis.set_xticks(stages, labels)
            axis.set_xlabel("Dataset received")
            axis.set_title(DISPLAY_NAMES[environment])
            axis.grid(axis="y", color="#dddddd", linewidth=0.6)
        axes[0, 0].set_ylabel("Evaluation return")
        (handles, labels) = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=len(MODES),
            frameon=False,
            bbox_to_anchor=(0.5, 1.05),
        )
        fig.suptitle(title, y=1.13)
        fig.tight_layout()
        _save(fig, output_dir / combined_name, formats)


def plot_replay_effects(
    effects: pd.DataFrame, output_dir: Path, formats: list[str]
) -> None:
    if effects.empty:
        return
    orders = [order for order in ORDERS if order in set(effects["order"])]
    if not orders:
        return
    (fig, axes) = plt.subplots(
        1, len(orders), figsize=(4.2 * len(orders), 3.1), sharey=True, squeeze=False
    )
    width = 0.23
    replay_modes = ("uniform", "high_return", "low_return")
    for axis, order in zip(axes[0], orders):
        data = effects.loc[effects["order"] == order]
        environments = [env for env in ENVIRONMENTS if env in set(data["environment"])]
        x = np.arange(len(environments), dtype=float)
        for mode_index, mode in enumerate(replay_modes):
            means: list[float] = []
            errors: list[float] = []
            for environment in environments:
                row = data.loc[
                    (data["environment"] == environment) & (data["replay"] == mode)
                ]
                if row.empty:
                    means.append(np.nan)
                    errors.append(0.0)
                else:
                    record = row.iloc[0]
                    means.append(float(record["replay_effect_mean"]))
                    errors.append(
                        1.96
                        * float(record["replay_effect_std"])
                        / np.sqrt(float(record["n"]))
                        if float(record["n"]) > 1
                        else 0.0
                    )
            offset = (mode_index - 1) * width
            axis.bar(
                x + offset,
                means,
                width,
                yerr=errors,
                capsize=2,
                color=COLORS[mode],
                label=DISPLAY_NAMES[mode],
            )
        axis.axhline(0.0, color="#222222", linewidth=0.8)
        axis.set_xticks(x, [DISPLAY_NAMES[env] for env in environments], rotation=15)
        axis.set_title("→".join(part.capitalize() for part in order.split("-")))
        axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    axes[0, 0].set_ylabel("Replay effect on final return")
    axes[0, -1].legend(frameon=False, loc="best")
    fig.suptitle("When does remembering help? (paired replay − no replay)", y=1.02)
    fig.tight_layout()
    _save(fig, output_dir / "figure3_replay_effect", formats)


def plot_quality_gap_vs_replay_effect(
    conditions: pd.DataFrame, output_dir: Path, formats: list[str]
) -> None:
    if conditions.empty:
        return
    orders = [order for order in ORDERS if order in set(conditions["order"])]
    if not orders:
        return
    (fig, axes) = plt.subplots(
        1,
        len(orders),
        figsize=(4.1 * len(orders), 3.35),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    environment_markers = {"halfcheetah": "o", "hopper": "s", "walker2d": "^"}
    replay_modes = ("uniform", "high_return", "low_return")
    for axis, order in zip(axes[0], orders):
        data = conditions.loc[conditions["order"] == order]
        for _, row in data.iterrows():
            mode = row["replay_mode"]
            environment = row["environment"]
            x_error = (
                float(row["normalized_quality_gap_std"])
                if int(row["n_seeds"]) > 1
                else 0.0
            )
            y_error = (
                float(row["normalized_replay_effect_std"])
                if int(row["n_seeds"]) > 1
                else 0.0
            )
            axis.errorbar(
                float(row["normalized_quality_gap_mean"]),
                float(row["normalized_replay_effect_mean"]),
                xerr=x_error,
                yerr=y_error,
                color=COLORS[mode],
                marker=environment_markers[environment],
                markersize=5.5,
                markeredgecolor="white",
                markeredgewidth=0.5,
                capsize=1.5,
                linestyle="none",
                alpha=0.85,
            )
        axis.axhline(0.0, color="#333333", linewidth=0.8)
        axis.axvline(0.0, color="#333333", linewidth=0.8)
        axis.grid(color="#e1e1e1", linewidth=0.5)
        axis.set_title("→".join(part.capitalize() for part in order.split("-")))
        axis.set_xlabel("Normalized quality gap\n(replay − incoming data)")
    axes[0, 0].set_ylabel("Normalized replay effect\n(replay − no replay)")
    mode_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS[mode],
            markeredgecolor="white",
            label=DISPLAY_NAMES[mode],
            markersize=6,
        )
        for mode in replay_modes
    ]
    environment_handles = [
        Line2D(
            [0],
            [0],
            marker=environment_markers[environment],
            color="none",
            markerfacecolor="#777777",
            label=DISPLAY_NAMES[environment],
            markersize=6,
        )
        for environment in ENVIRONMENTS
        if environment in set(conditions["environment"])
    ]
    fig.legend(
        handles=mode_handles + environment_handles,
        loc="upper center",
        ncol=min(6, len(mode_handles) + len(environment_handles)),
        frameon=False,
        bbox_to_anchor=(0.5, 1.04),
    )
    fig.suptitle("Replay quality gap versus paired replay effect", y=1.13)
    fig.tight_layout()
    _save(fig, output_dir / "quality_gap_vs_replay_effect", formats)


def main() -> None:
    args = parse_args()
    aggregate_path = args.aggregate_dir / "aggregate_table.csv"
    effects_path = args.aggregate_dir / "replay_effects.csv"
    quality_path = args.aggregate_dir / "quality_gap_conditions.csv"
    if not all(path.is_file() for path in (aggregate_path, effects_path, quality_path)):
        raise FileNotFoundError("Run aggregate.py before creating figures.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _style()
    if args.stage_curves:
        plot_stage_curves(pd.read_csv(aggregate_path), args.output_dir, args.formats)
    plot_replay_effects(pd.read_csv(effects_path), args.output_dir, args.formats)
    plot_quality_gap_vs_replay_effect(
        pd.read_csv(quality_path), args.output_dir, args.formats
    )
    print(f"Saved: {args.output_dir}")


if __name__ == "__main__":
    main()
