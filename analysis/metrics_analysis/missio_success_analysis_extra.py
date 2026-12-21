"""Generate a more readable, vertical mission-success method dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from ._common import PROJECT_ROOT, load_run_metrics
    from .mission_success_analysis import (
        RUN_COLUMNS,
        TIER_NAMES,
        _method_summary,
        rank_mission_runs,
    )
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(PROJECT_ROOT))
    from analysis.metrics_analysis._common import PROJECT_ROOT, load_run_metrics
    from analysis.metrics_analysis.mission_success_analysis import (
        RUN_COLUMNS,
        TIER_NAMES,
        _method_summary,
        rank_mission_runs,
    )


OUTPUT_DIRECTORY = PROJECT_ROOT / "results" / "analysis" / "mission_success"
OUTPUT_PATH = OUTPUT_DIRECTORY / "mission_success_method_dashboard_vertical.png"
SINGLE_OUTPUT_PATH = (
    OUTPUT_DIRECTORY / "mission_success_method_dashboard_single.png"
)
TIER_COLORS = ["#d62728", "#ff7f0e", "#bcbd22", "#2ca02c", "#1f77b4"]


def _save_single_tier_rate_dashboard(
    summary: pd.DataFrame,
) -> None:
    """Save only the tier rate by election method graph."""
    if summary.empty:
        return

    methods = summary["election_type"].tolist()
    x = np.arange(len(methods))
    figure, axis = plt.subplots(figsize=(14, 8))

    tier_width = 0.15
    for tier_index, tier in enumerate(range(5)):
        offset = (tier_index - 2) * tier_width
        values = summary[f"tier_{tier}_rate"].to_numpy()
        bars = axis.bar(
            x + offset,
            values,
            width=tier_width,
            label=f"Tier {tier}: {TIER_NAMES[tier]}",
            color=TIER_COLORS[tier],
        )
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=12,
                rotation=90,
            )

    axis.set_title("Tier rate by election method", fontsize=23, pad=14)
    axis.set_ylabel("Failed runs (%)", fontsize=16)
    axis.set_xticks(x, methods, rotation=30, ha="right")
    axis.set_ylim(0, 108)
    axis.tick_params(axis="both", labelsize=13)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    axis.legend(
        loc="upper right",
        fontsize=11,
        frameon=True,
    )
    figure.suptitle(
        "Mission success by election method",
        fontsize=26,
        fontweight="bold",
        y=0.98,
    )
    figure.tight_layout(rect=(0.03, 0.03, 0.98, 0.93))
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    figure.savefig(SINGLE_OUTPUT_PATH, dpi=180)
    plt.close(figure)


def _save_method_dashboard(
    metrics: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    """Save tier distributions and rates by method in a vertical layout."""
    if summary.empty:
        return

    methods = summary["election_type"].tolist()
    x = np.arange(len(methods))
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(14, 20),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1.2]},
    )

    grouped = (
        metrics.groupby("election_type", sort=True)["mission_tier"]
        .value_counts(normalize=True)
        .mul(100.0)
        .rename("percentage")
        .reset_index()
    )
    bottom = np.zeros(len(methods))
    for tier in range(5):
        values = (
            grouped[grouped["mission_tier"] == tier]
            .set_index("election_type")
            .reindex(methods)["percentage"]
            .fillna(0.0)
            .to_numpy()
        )
        axes[0].bar(
            x,
            values,
            bottom=bottom,
            label=f"Tier {tier}: {TIER_NAMES[tier]}",
            color=TIER_COLORS[tier],
        )
        bottom += values

    axes[0].set_title("Tier distribution", fontsize=31, pad=16)
    axes[0].set_ylabel("Failed runs (%)", fontsize=25)
    axes[0].set_ylim(0, 100)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].set_axisbelow(True)
    axes[0].tick_params(axis="both", labelsize=22)
    axes[0].tick_params(axis="x", labelbottom=False)

    tier_width = 0.15
    for tier_index, tier in enumerate(range(5)):
        offset = (tier_index - 2) * tier_width
        values = summary[f"tier_{tier}_rate"].to_numpy()
        bars = axes[1].bar(
            x + offset,
            values,
            width=tier_width,
            label=f"Tier {tier}: {TIER_NAMES[tier]}",
            color=TIER_COLORS[tier],
        )
        for bar, value in zip(bars, values):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=19,
                rotation=90,
            )

    axes[1].set_title("Tier rate by election method", fontsize=31, pad=16)
    axes[1].set_ylabel("Failed runs (%)", fontsize=25)
    axes[1].set_ylim(0, 108)
    axes[1].set_xticks(x, methods, rotation=30, ha="right")
    axes[1].tick_params(axis="both", labelsize=22)
    axes[1].tick_params(axis="x", labelsize=28)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.suptitle(
        "Mission success by election method",
        fontsize=39,
        fontweight="bold",
        y=0.985,
    )
    figure.text(
        0.5,
        0.94,
        "Tier 4 is the strongest outcome and Tier 0 is the weakest.",
        ha="center",
        va="top",
        fontsize=28,
    )
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=3,
        fontsize=23,
        frameon=False,
    )
    figure.tight_layout(rect=(0.04, 0.04, 0.98, 0.8), h_pad=4)
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=180)
    plt.close(figure)


def main() -> None:
    """Load mission metrics and save only the vertical method dashboard."""
    metrics = rank_mission_runs(load_run_metrics(RUN_COLUMNS))
    summary = _method_summary(metrics)
    _save_method_dashboard(metrics, summary)
    _save_single_tier_rate_dashboard(summary)
    print(
        f"Wrote vertical mission-success dashboard to {OUTPUT_PATH}\n"
        f"Wrote single tier-rate dashboard to {SINGLE_OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()
