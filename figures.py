from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from continual.config import ENVIRONMENTS

OUTPUT_DIR = Path("results/figures")
AGGREGATE_PATH = Path("results/aggregated/aggregate_table.csv")
METHODS = ("none", "uniform", "high_return", "low_return")
COLORS = {
    "none": "#222222",
    "uniform": "#4C78A8",
    "high_return": "#54A24B",
    "low_return": "#E45756",
}
MARKERS = {"none": "o", "uniform": "s", "high_return": "^", "low_return": "D"}
LINESTYLES = {"none": "-", "uniform": "--", "high_return": "-.", "low_return": ":"}
DISPLAY_NAMES = {
    "none": "No replay",
    "uniform": "Uniform replay",
    "high_return": "High-return replay",
    "low_return": "Low-return replay",
}
ROW_ORDER = ("simple-medium-expert", "expert-medium-simple")
ROW_LABELS = {
    "simple-medium-expert": "Improving\nS → M → E",
    "expert-medium-simple": "Degrading\nE → M → S",
}
ENV_TITLES = {"halfcheetah": "HalfCheetah", "hopper": "Hopper", "walker2d": "Walker2d"}
STAGE_LABELS = {
    "simple-medium-expert": ["S", "M", "E"],
    "expert-medium-simple": ["E", "M", "S"],
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9.5,
            "legend.fontsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
        }
    )


def _save_figure(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def _y_limits_for_environment(
    aggregate: pd.DataFrame, environment: str
) -> tuple[float, float]:
    env_rows = aggregate[aggregate["environment"] == environment].copy()
    lower = np.nanmin(env_rows["return_mean"] - env_rows["return_std_across_seeds"])
    upper = np.nanmax(env_rows["return_mean"] + env_rows["return_std_across_seeds"])
    pad = 0.08 * max(abs(lower), abs(upper), 1.0)
    return (float(lower - pad), float(upper + pad))


def _build_stagewise_figure(aggregate: pd.DataFrame) -> plt.Figure:
    (fig, axes) = plt.subplots(2, 3, figsize=(7.0, 4.1), squeeze=False)
    fig.subplots_adjust(
        left=0.18, right=0.98, bottom=0.17, top=0.88, wspace=0.22, hspace=0.26
    )
    for col_idx, env in enumerate(ENVIRONMENTS):
        if aggregate.loc[aggregate["environment"] == env].empty:
            for ax in axes[:, col_idx]:
                ax.set_visible(False)
            continue
        y_limits = _y_limits_for_environment(aggregate, env)
        for row_idx, order in enumerate(ROW_ORDER):
            ax = axes[row_idx, col_idx]
            order_data = aggregate[
                (aggregate["environment"] == env) & (aggregate["order"] == order)
            ].copy()
            if order_data.empty:
                ax.set_visible(False)
                continue
            order_data = order_data.sort_values("stage")
            for method in METHODS:
                values = order_data[order_data["replay"] == method]
                if values.empty:
                    continue
                x = values["stage"].to_numpy(dtype=float)
                y = values["return_mean"].to_numpy(dtype=float)
                std = values["return_std_across_seeds"].to_numpy(dtype=float)
                ax.errorbar(
                    x,
                    y,
                    yerr=std,
                    fmt=MARKERS[method],
                    linestyle=LINESTYLES[method],
                    color=COLORS[method],
                    ecolor=COLORS[method],
                    elinewidth=1.0,
                    capsize=2.5,
                    markersize=4.8,
                    linewidth=1.3,
                    markeredgecolor=COLORS[method],
                    markeredgewidth=0.5,
                    label=DISPLAY_NAMES[method],
                )
            ax.set_xlim(0.5, 3.5)
            ax.set_ylim(*y_limits)
            ax.set_xticks([1, 2, 3], STAGE_LABELS[order])
            ax.grid(axis="y", linestyle="-", linewidth=0.5, alpha=0.2)
            ax.grid(axis="x", visible=False)
            if row_idx == 0:
                ax.set_title(ENV_TITLES[env], pad=7, fontsize=10, fontweight="bold")
    fig.text(
        0.03,
        0.5,
        "Evaluation return",
        ha="center",
        va="center",
        rotation=90,
        fontsize=9,
    )
    fig.text(
        0.08,
        0.73,
        "Improving",
        ha="center",
        va="center",
        fontsize=9,
        rotation=90,
        fontweight="bold",
    )
    fig.text(
        0.1,
        0.73,
        "S → M → E",
        ha="center",
        va="center",
        fontsize=8.5,
        rotation=90,
        fontweight="bold",
    )
    fig.text(
        0.08,
        0.31,
        "Degrading",
        ha="center",
        va="center",
        fontsize=9,
        rotation=90,
        fontweight="bold",
    )
    fig.text(
        0.1,
        0.31,
        "E → M → S",
        ha="center",
        va="center",
        fontsize=8.5,
        rotation=90,
        fontweight="bold",
    )
    handles, labels = [], []
    for ax in axes.flat:
        current_handles, current_labels = ax.get_legend_handles_labels()
        for handle, label in zip(current_handles, current_labels):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    legend = fig.legend(
        handles,
        labels,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.04),
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.5,
    )
    for text in legend.get_texts():
        text.set_fontsize(8)
    return fig


def _build_value_csv(aggregate: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in aggregate.iterrows():
        rows.append(
            {
                "environment": row["environment"],
                "order": row["order"],
                "stage": int(row["stage"]),
                "method": row["replay"],
                "mean_return": float(row["return_mean"]),
                "std_return": float(row["return_std_across_seeds"]),
                "n_seeds": int(row["n_seeds"]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate-path", type=Path, default=AGGREGATE_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    output_dir = args.output_dir
    _style()
    aggregate = pd.read_csv(args.aggregate_path)
    fig = _build_stagewise_figure(aggregate)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_figure(fig, output_dir / "evaluation_return_2x3")
    value_csv = _build_value_csv(aggregate)
    value_csv.to_csv(output_dir / "evaluation_return_values.csv", index=False)
    print(f"Saved: {output_dir}")


if __name__ == "__main__":
    main()
