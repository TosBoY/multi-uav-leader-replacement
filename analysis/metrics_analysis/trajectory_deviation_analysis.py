"""Summarize failure-induced trajectory deviation and create comparison plots."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from ._common import (
        PROJECT_ROOT,
        load_drone_metrics,
        load_run_metrics_by_difficulty_window,
    )
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(PROJECT_ROOT))
    from analysis.metrics_analysis._common import (
        PROJECT_ROOT,
        load_drone_metrics,
        load_run_metrics_by_difficulty_window,
    )


OUTPUT_DIRECTORY = PROJECT_ROOT / "results" / "analysis" / "trajectory_deviation"
DIFFICULTY_BAND_COUNT = 12
DIFFICULTY_WINDOWS = (
    (
        "difficulty_score_pre_fail_1s",
        "Pre-failure (1 s)",
    ),
    (
        "difficulty_score_post_fail_1s",
        "Post-failure (1 s)",
    ),
    (
        "difficulty_score_post_fail_3s",
        "Post-failure (3 s)",
    ),
)

RUN_COLUMNS = [
    "run_id",
    "baseline_nonfail_run_id",
    "path_id",
    "number_of_drone",
    "shape",
    "spread",
    "plane",
    "election_type",
    "fail_time",
    "mean_error",
    "peak_error",
    "peak_error_time",
    "error_integral_sum",
    "final_error_max",
]

DRONE_COLUMNS = [
    "run_id",
    "drone",
    "role",
    "mean_error",
    "rms_error",
    "peak_error",
    "peak_error_time",
    "error_integral",
    "final_error",
]


def _load_metrics() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load run-level and per-drone deviation metrics."""
    run_metrics = load_run_metrics_by_difficulty_window(RUN_COLUMNS)
    drone_metrics = load_drone_metrics(DRONE_COLUMNS)
    return run_metrics, drone_metrics


def _difficulty_bands(values: pd.Series) -> pd.Series:
    """Assign fixed-width trajectory-difficulty bands."""
    bands = pd.Series(pd.NA, index=values.index, dtype="object")
    valid = values.dropna()
    if valid.empty:
        return bands
    if valid.nunique() == 1:
        bands.loc[valid.index] = f"all ({valid.iloc[0]:.3f})"
        return bands
    edges = np.linspace(
        float(valid.min()),
        float(valid.max()),
        DIFFICULTY_BAND_COUNT + 1,
    )
    categorized = pd.cut(
        valid,
        bins=edges,
        include_lowest=True,
        duplicates="drop",
    )
    bands.loc[valid.index] = categorized.map(str)
    return bands


def _prepare_run_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Add equal-width trajectory-difficulty bands for each time window."""
    result = metrics.copy()
    if not any(
        score_column in result
        for score_column, _ in DIFFICULTY_WINDOWS
    ) and "difficulty_score" in result:
        for score_column, _ in DIFFICULTY_WINDOWS:
            result[score_column] = result["difficulty_score"].copy()
    for score_column, _ in DIFFICULTY_WINDOWS:
        if score_column in result:
            band_column = score_column.replace(
                "difficulty_score",
                "difficulty_band",
            )
            result[band_column] = _difficulty_bands(result[score_column])
    result["difficulty_band"] = result[
        "difficulty_band_post_fail_3s"
    ].copy()
    return result


def _method_summary(
    run_metrics: pd.DataFrame,
    drone_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Create one deviation summary row for each election method."""
    run_summary = (
        run_metrics.groupby("election_type", as_index=False)
        .agg(
            run_count=("run_id", "count"),
            mean_error=("mean_error", "mean"),
            peak_error=("peak_error", "mean"),
            p95_peak_error=("peak_error", lambda values: values.quantile(0.95)),
            mean_peak_error_time=("peak_error_time", "mean"),
            mean_error_integral=("error_integral_sum", "mean"),
            mean_final_error=("final_error_max", "mean"),
        )
    )
    drone_summary = (
        drone_metrics.merge(
            run_metrics[["run_id", "election_type"]],
            on="run_id",
            how="left",
        )
        .groupby("election_type", as_index=False)
        .agg(
            mean_drone_error=("mean_error", "mean"),
            mean_drone_rms_error=("rms_error", "mean"),
            mean_drone_peak_error=("peak_error", "mean"),
            mean_drone_error_integral=("error_integral", "mean"),
            mean_drone_final_error=("final_error", "mean"),
        )
    )
    return (
        run_summary.merge(drone_summary, on="election_type", how="left")
        .sort_values("election_type")
        .reset_index(drop=True)
    )


def _condition_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize deviation for every method and scenario factor."""
    conditions = [
        "shape",
        "spread",
        "plane",
        "number_of_drone",
    ]
    conditions.extend(
        score_column.replace("difficulty_score", "difficulty_band")
        for score_column, _ in DIFFICULTY_WINDOWS
        if score_column.replace("difficulty_score", "difficulty_band")
        in metrics
    )
    summaries = []
    for condition in conditions:
        grouped = (
            metrics.dropna(subset=[condition])
            .groupby(["election_type", condition], as_index=False)
            .agg(
                run_count=("run_id", "count"),
                mean_error=("mean_error", "mean"),
                median_error=("mean_error", "median"),
                p95_error=("mean_error", lambda values: values.quantile(0.95)),
                mean_peak_error=("peak_error", "mean"),
                p95_peak_error=(
                    "peak_error",
                    lambda values: values.quantile(0.95),
                ),
                mean_error_integral=("error_integral_sum", "mean"),
                mean_final_error=("final_error_max", "mean"),
                mean_drone_rms_error=("mean_drone_rms_error", "mean"),
            )
            .rename(columns={condition: "condition_value"})
        )
        grouped.insert(0, "condition", condition)
        summaries.append(grouped)
    return pd.concat(summaries, ignore_index=True)


def _write_conclusion(
    summary: pd.DataFrame,
    condition_summary: pd.DataFrame | None = None,
) -> None:
    """Write a detailed, data-driven trajectory-deviation conclusion."""
    if summary.empty:
        conclusion = "No trajectory-deviation data was available.\n"
    else:
        lowest_mean = summary.loc[summary["mean_error"].idxmin()]
        lowest_peak = summary.loc[summary["p95_peak_error"].idxmin()]
        lowest_drone_rms = summary.loc[
            summary["mean_drone_rms_error"].idxmin()
        ]
        lines = [
            "TRAJECTORY-DEVIATION ANALYSIS CONCLUSION",
            "=========================================",
            "",
            "Overall scope",
            f"- Failed runs analysed: {int(summary['run_count'].sum())}",
            f"- Election methods compared: {len(summary)}",
            "",
            "Method comparison",
            (
                f"- Lowest mean trajectory deviation: "
                f"{lowest_mean['election_type']} "
                f"({lowest_mean['mean_error']:.3f} m)"
            ),
            (
                f"- Lowest 95th-percentile peak deviation: "
                f"{lowest_peak['election_type']} "
                f"({lowest_peak['p95_peak_error']:.3f} m)"
            ),
            (
                f"- Lowest mean per-drone RMS error: "
                f"{lowest_drone_rms['election_type']} "
                f"({lowest_drone_rms['mean_drone_rms_error']:.3f} m)"
            ),
        ]
        for _, row in summary.iterrows():
            lines.append(
                f"- {row['election_type']}: runs={int(row['run_count'])}, "
                f"mean error={row['mean_error']:.3f} m, "
                f"mean peak error={row['peak_error']:.3f} m, "
                f"p95 peak error={row['p95_peak_error']:.3f} m, "
                f"mean peak-error time={row['mean_peak_error_time']:.3f} s, "
                f"error integral={row['mean_error_integral']:.3f}, "
                f"final error={row['mean_final_error']:.3f} m, "
                f"per-drone RMS={row['mean_drone_rms_error']:.3f} m, "
                f"per-drone peak={row['mean_drone_peak_error']:.3f} m, "
                f"per-drone final={row['mean_drone_final_error']:.3f} m"
            )
        if condition_summary is not None:
            lines.extend(["", "Deviation by scenario factor"])
            for condition, grouped in condition_summary.groupby(
                "condition",
                sort=False,
            ):
                valid = grouped.dropna(subset=["mean_error"])
                if valid.empty:
                    continue
                lowest = valid.loc[valid["mean_error"].idxmin()]
                highest = valid.loc[valid["mean_error"].idxmax()]
                lines.append(
                    f"- {condition}: lowest={lowest['election_type']} at "
                    f"{lowest['condition_value']} "
                    f"({lowest['mean_error']:.3f} m, "
                    f"n={int(lowest['run_count'])}); "
                    f"highest={highest['election_type']} at "
                    f"{highest['condition_value']} "
                    f"({highest['mean_error']:.3f} m)"
                )
        lines.extend(
            [
                "",
                "Interpretation",
                (
                    "Lower mean and peak errors indicate closer tracking of "
                    "the non-failure baseline. The 95th-percentile peak error "
                    "describes a high-deviation case while limiting the "
                    "influence of the single most extreme run."
                ),
            ]
        )
        conclusion = "\n".join(lines) + "\n"
    (OUTPUT_DIRECTORY / "trajectory_deviation_conclusion.txt").write_text(
        conclusion,
        encoding="utf-8",
    )


def _save_bar_chart(
    summary: pd.DataFrame,
    columns: list[tuple[str, str]],
    title: str,
    description: str,
    ylabel: str,
    filename: str,
) -> None:
    """Save a grouped bar chart from the method summary."""
    figure, axis = plt.subplots(figsize=(10, 6))
    x = np.arange(len(summary))
    width = 0.8 / len(columns)
    for index, (column, label) in enumerate(columns):
        axis.bar(
            x + (index - (len(columns) - 1) / 2) * width,
            summary[column],
            width,
            label=label,
        )
    figure.suptitle(title, fontsize=14, fontweight="bold")
    figure.text(0.5, 0.925, description, ha="center", wrap=True)
    axis.set_xlabel("Election method")
    axis.set_ylabel(ylabel)
    axis.set_xticks(x, summary["election_type"], rotation=30)
    axis.legend()
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(OUTPUT_DIRECTORY / filename, dpi=180)
    plt.close(figure)


def _save_boxplot(
    metrics: pd.DataFrame,
    column: str,
    title: str,
    description: str,
    ylabel: str,
    filename: str,
) -> None:
    """Save a dense-data-friendly deviation distribution plot by method."""
    groups = []
    labels = []
    for method, group in metrics.groupby("election_type", sort=True):
        values = group[column].dropna().to_numpy()
        if len(values):
            labels.append(method)
            groups.append(values)
    if not groups:
        return
    figure, axis = plt.subplots(figsize=(9, 6))
    positions = np.arange(1, len(groups) + 1)
    violin = axis.violinplot(
        groups,
        positions=positions,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body in violin["bodies"]:
        body.set_facecolor("#8ecae6")
        body.set_edgecolor("#277da1")
        body.set_alpha(0.65)
    axis.boxplot(
        groups,
        positions=positions,
        widths=0.18,
        tick_labels=labels,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#f8f9fa", "edgecolor": "#222222"},
        medianprops={"color": "#d00000", "linewidth": 2},
        whiskerprops={"color": "#222222"},
        capprops={"color": "#222222"},
    )
    figure.suptitle(title, fontsize=14, fontweight="bold")
    figure.text(0.5, 0.925, description, ha="center", wrap=True)
    axis.set_xlabel("Election method")
    axis.set_ylabel(ylabel)
    axis.tick_params(axis="x", rotation=30)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(OUTPUT_DIRECTORY / filename, dpi=180)
    plt.close(figure)


def _save_condition_plot(
    metrics: pd.DataFrame,
    condition: str,
    title: str,
    description: str,
    xlabel: str,
    filename: str,
) -> None:
    """Save mean trajectory deviation by method and scenario condition."""
    if condition == "difficulty_score":
        save_faceted_difficulty_scatter(
            metrics,
            "mean_error",
            OUTPUT_DIRECTORY,
            filename,
            title,
            "Each point is one failed run; the line summarizes the continuous score relationship.",
            "Mean deviation (m)",
        )
        return

    grouped = (
        metrics.groupby(["election_type", condition], as_index=False)
        .agg(deviation=("mean_error", "mean"))
    )
    categories = sorted(grouped[condition].dropna().unique())
    methods = sorted(grouped["election_type"].dropna().unique())
    if not categories or not methods:
        return

    x = np.arange(len(categories))
    width = 0.8 / len(methods)
    figure, axis = plt.subplots(figsize=(10, 6))
    for index, method in enumerate(methods):
        values = (
            grouped[grouped["election_type"] == method]
            .set_index(condition)
            .reindex(categories)["deviation"]
        )
        axis.bar(
            x + (index - (len(methods) - 1) / 2) * width,
            values,
            width,
            label=method,
        )
    figure.suptitle(title, fontsize=14, fontweight="bold")
    figure.text(0.5, 0.925, description, ha="center", wrap=True)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Mean deviation (m)")
    axis.set_xticks(x, categories, rotation=30)
    axis.legend()
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(OUTPUT_DIRECTORY / filename, dpi=180)
    plt.close(figure)


def _save_method_dashboard(
    run_metrics: pd.DataFrame,
    drone_metrics: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    """Save the main deviation comparison as one four-panel figure."""
    if summary.empty:
        return

    methods = summary["election_type"].tolist()
    x = np.arange(len(methods))
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].bar(
        x - 0.18,
        summary["mean_error"],
        0.36,
        label="Run mean error",
    )
    axes[0, 0].bar(
        x + 0.18,
        summary["mean_drone_rms_error"],
        0.36,
        label="Per-drone RMS error",
    )
    axes[0, 0].set_title("Average trajectory deviation")
    axes[0, 0].set_ylabel("Deviation (m)")
    axes[0, 0].legend()

    axes[0, 1].bar(
        x - 0.18,
        summary["peak_error"],
        0.36,
        label="Mean peak error",
    )
    axes[0, 1].bar(
        x + 0.18,
        summary["p95_peak_error"],
        0.36,
        label="95th-percentile peak",
    )
    axes[0, 1].set_title("Peak deviation")
    axes[0, 1].set_ylabel("Peak deviation (m)")
    axes[0, 1].legend()

    drone_values = drone_metrics.merge(
        run_metrics[["run_id", "election_type"]],
        on="run_id",
        how="left",
    )
    integral_groups = [
        drone_values.loc[
            drone_values["election_type"] == method, "error_integral"
        ].dropna().to_numpy()
        for method in methods
    ]
    axes[1, 0].boxplot(
        integral_groups,
        tick_labels=methods,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": "#d9edf7"},
        medianprops={"color": "#d00000", "linewidth": 2},
    )
    axes[1, 0].set_title("Per-drone accumulated deviation")
    axes[1, 0].set_ylabel("Error integral")

    final_groups = [
        run_metrics.loc[
            run_metrics["election_type"] == method, "final_error_max"
        ].dropna().to_numpy()
        for method in methods
    ]
    axes[1, 1].boxplot(
        final_groups,
        tick_labels=methods,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": "#fcecc9"},
        medianprops={"color": "#d00000", "linewidth": 2},
    )
    axes[1, 1].set_title("Final deviation distribution")
    axes[1, 1].set_ylabel("Final maximum error (m)")

    for axis in axes.flat:
        axis.set_xticks(x, methods, rotation=25)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    figure.suptitle(
        "Trajectory deviation by election method",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.925,
        "Lower values indicate closer tracking of the non-failure baseline. "
        "The peak panel highlights both typical and high-deviation cases.",
        ha="center",
        wrap=True,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(
        OUTPUT_DIRECTORY / "trajectory_deviation_method_dashboard.png",
        dpi=180,
    )
    plt.close(figure)


def _save_factor_dashboard(metrics: pd.DataFrame) -> None:
    """Save mean and peak deviation across scenario factors."""
    factors = [
        ("shape", "Formation shape"),
        ("spread", "Formation spread (m)"),
        ("plane", "Formation plane"),
        ("number_of_drone", "Swarm size"),
    ]
    methods = sorted(metrics["election_type"].dropna().unique())
    figure, axes = plt.subplots(
        2,
        len(factors),
        figsize=(18, 8),
        squeeze=False,
    )
    for column_index, (factor, label) in enumerate(factors):
        grouped = (
            metrics.groupby(["election_type", factor], dropna=False)
            .agg(
                mean_error=("mean_error", "mean"),
                peak_error=("peak_error", "mean"),
            )
            .reset_index()
        )
        raw_categories = grouped[factor].dropna().unique()
        if factor in ("spread", "number_of_drone"):
            categories = sorted(raw_categories, key=float)
        else:
            categories = sorted(raw_categories, key=str)
        x = np.arange(len(categories))
        for method in methods:
            values = (
                grouped[grouped["election_type"] == method]
                .set_index(factor)
                .reindex(categories)
            )
            axes[0, column_index].plot(
                x,
                values["mean_error"],
                marker="o",
                label=method,
            )
            axes[1, column_index].plot(
                x,
                values["peak_error"],
                marker="o",
                label=method,
            )
        axes[0, column_index].set_title(label)
        axes[0, column_index].set_ylabel("Mean error (m)")
        axes[1, column_index].set_ylabel("Mean peak error (m)")
        axes[1, column_index].set_xticks(
            x,
            [str(category) for category in categories],
            rotation=30,
            ha="right",
        )
        for axis in axes[:, column_index]:
            axis.grid(alpha=0.25)
            axis.set_axisbelow(True)
    axes[0, 0].legend(loc="best")
    figure.suptitle(
        "Trajectory deviation response to scenario factors",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.925,
        "Each line is an election method. Compare lines within a column "
        "to isolate how each factor changes typical and peak deviation.",
        ha="center",
        wrap=True,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.89))
    figure.savefig(
        OUTPUT_DIRECTORY / "trajectory_deviation_factor_dashboard.png",
        dpi=180,
    )
    plt.close(figure)


def _save_difficulty_plot(metrics: pd.DataFrame) -> None:
    """Plot deviation by method and difficulty in each of the three windows."""
    available_windows = [
        (column, label)
        for column, label in DIFFICULTY_WINDOWS
        if column in metrics
    ]
    if not available_windows:
        return
    figure, axes = plt.subplots(
        len(available_windows),
        1,
        figsize=(13, 5 * len(available_windows)),
        sharex=True,
    )
    if len(available_windows) == 1:
        axes = np.asarray([axes])
    for axis, (score_column, label) in zip(axes, available_windows):
        window_metrics = metrics.dropna(
            subset=[score_column, "election_type"]
        ).copy()
        window_metrics["difficulty_band"] = _difficulty_bands(
            window_metrics[score_column]
        )
        grouped = (
            window_metrics.groupby(
                ["election_type", "difficulty_band"],
                as_index=False,
            )
            .agg(
                mean_error=("mean_error", "mean"),
                p95_peak_error=("peak_error", lambda values: values.quantile(0.95)),
                difficulty_value=(score_column, "mean"),
            )
        )
        if grouped.empty:
            axis.set_visible(False)
            continue
        bands = (
            grouped[["difficulty_band", "difficulty_value"]]
            .drop_duplicates()
            .sort_values("difficulty_value")["difficulty_band"]
            .tolist()
        )
        methods = sorted(grouped["election_type"].unique())
        x = np.arange(len(bands))
        for method in methods:
            values = (
                grouped[grouped["election_type"] == method]
                .set_index("difficulty_band")
                .reindex(bands)
            )
            axis.plot(
                x,
                values["mean_error"],
                marker="o",
                linewidth=2,
                label=method,
            )
        axis.set_title(label)
        axis.set_ylabel("Mean deviation (m)")
        axis.set_xticks(
            x,
            [str(band) for band in bands],
            rotation=25,
            ha="right",
        )
        axis.grid(alpha=0.25)
        axis.set_axisbelow(True)
    axes[0].legend(title="Election method", ncol=2)
    axes[-1].set_xlabel("Trajectory difficulty band (easy to hard)")
    figure.suptitle(
        "Trajectory deviation as difficulty changes across time windows",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.925,
        "Each panel uses an independent difficulty scale for its time window; "
        "lower values indicate closer tracking.",
        ha="center",
        wrap=True,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(
        OUTPUT_DIRECTORY / "deviation_by_method_and_difficulty.png",
        dpi=180,
    )
    plt.close(figure)


def _save_factor_heatmap(metrics: pd.DataFrame) -> None:
    """Save method-by-category mean-deviation heatmaps."""
    factors = [
        ("shape", "Formation shape"),
        ("spread", "Formation spread"),
        ("plane", "Formation plane"),
        ("number_of_drone", "Swarm size"),
    ]
    methods = sorted(metrics["election_type"].dropna().unique())
    prepared = []
    all_values = []
    for factor, label in factors:
        grouped = (
            metrics.dropna(subset=[factor])
            .groupby(["election_type", factor], as_index=False)
            .agg(mean_error=("mean_error", "mean"))
        )
        raw_categories = grouped[factor].dropna().unique()
        if factor in ("spread", "number_of_drone"):
            categories = sorted(raw_categories, key=float)
        else:
            categories = sorted(raw_categories, key=str)
        matrix = np.full((len(methods), len(categories)), np.nan)
        for method_index, method in enumerate(methods):
            for category_index, category in enumerate(categories):
                match = grouped[
                    (grouped["election_type"] == method)
                    & (grouped[factor].astype(str) == str(category))
                ]
                if not match.empty:
                    matrix[method_index, category_index] = float(
                        match["mean_error"].iloc[0]
                    )
        all_values.extend(matrix[np.isfinite(matrix)].tolist())
        prepared.append((label, matrix, categories))

    vmax = (
        float(np.percentile(np.asarray(all_values), 95))
        if all_values
        else 1.0
    )
    vmax = max(vmax, np.finfo(float).eps)

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(16, 10),
        squeeze=False,
    )
    figure.suptitle(
        "Election-method trajectory deviation by scenario factor",
        fontsize=17,
        fontweight="bold",
        y=0.98,
    )
    figure.text(
        0.5,
        0.925,
        "Shared color scale: larger values indicate greater tracking deviation.",
        ha="center",
        va="top",
        fontsize=10,
    )

    image = None
    for panel_index, (label, matrix, categories) in enumerate(prepared):
        axis = axes.flat[panel_index]
        image = axis.imshow(
            matrix,
            aspect="auto",
            cmap="YlOrRd",
            vmin=0,
            vmax=vmax,
        )
        axis.set_title(label, fontsize=12, pad=8)
        axis.set_xticks(
            np.arange(len(categories)),
            [str(category) for category in categories],
            rotation=30,
            ha="right",
            fontsize=9,
        )
        axis.set_yticks(
            np.arange(len(methods)),
            methods,
            fontsize=9,
        )
        axis.tick_params(axis="x", pad=3)
        axis.tick_params(axis="y", pad=3)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                if np.isfinite(value):
                    axis.text(
                        column,
                        row,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if value > vmax * 0.65 else "black",
                    )

    figure.subplots_adjust(
        left=0.12,
        right=0.86,
        bottom=0.13,
        top=0.86,
        wspace=0.32,
        hspace=0.55,
    )
    if image is not None:
        colorbar_axis = figure.add_axes((0.89, 0.18, 0.018, 0.62))
        colorbar = figure.colorbar(
            image,
            cax=colorbar_axis,
        )
        colorbar.set_label("Mean deviation (m)", fontsize=10)
    figure.savefig(
        OUTPUT_DIRECTORY / "trajectory_deviation_factor_heatmap.png",
        dpi=180,
    )
    plt.close(figure)


def main() -> None:
    """Create trajectory-deviation CSV summaries and graphs."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for legacy_name in (
        "overall_deviation_by_method.png",
        "peak_deviation_by_method.png",
        "accumulated_final_deviation_by_method.png",
        "per_drone_error_integral_by_method.png",
        "deviation_by_shape.png",
        "deviation_by_spread.png",
        "deviation_by_swarm_size.png",
        "deviation_by_difficulty.png",
        "trajectory_deviation_vs_difficulty.png",
        "deviation_by_method_and_difficulty_pre_fail_1s.csv",
        "deviation_by_method_and_difficulty_post_fail_1s.csv",
        "deviation_by_method_and_difficulty_post_fail_3s.csv",
    ):
        legacy_plot = OUTPUT_DIRECTORY / legacy_name
        if legacy_plot.exists():
            legacy_plot.unlink()

    run_metrics, drone_metrics = _load_metrics()
    run_metrics = _prepare_run_metrics(run_metrics)
    method_summary = _method_summary(run_metrics, drone_metrics)
    drone_summary = drone_metrics.groupby("run_id", as_index=False).agg(
        mean_drone_rms_error=("rms_error", "mean"),
        mean_drone_peak_error=("peak_error", "mean"),
        mean_drone_error_integral=("error_integral", "mean"),
        mean_drone_final_error=("final_error", "mean"),
    )
    run_metrics = run_metrics.merge(
        drone_summary,
        on="run_id",
        how="left",
    )
    condition_summary = _condition_summary(run_metrics)

    run_metrics.to_csv(
        OUTPUT_DIRECTORY / "trajectory_deviation_run_results.csv",
        index=False,
    )
    method_summary.to_csv(
        OUTPUT_DIRECTORY / "trajectory_deviation_method_summary.csv",
        index=False,
    )
    condition_summary.to_csv(
        OUTPUT_DIRECTORY / "trajectory_deviation_by_condition.csv",
        index=False,
    )
    difficulty_summaries = []
    for score_column, label in DIFFICULTY_WINDOWS:
        band_column = score_column.replace(
            "difficulty_score",
            "difficulty_band",
        )
        if band_column not in run_metrics:
            continue
        window_summary = condition_summary.loc[
            condition_summary["condition"] == band_column
        ].copy()
        window_summary.insert(
            1,
            "time_window",
            label,
        )
        difficulty_summaries.append(window_summary)
    if difficulty_summaries:
        pd.concat(difficulty_summaries, ignore_index=True).to_csv(
            OUTPUT_DIRECTORY
            / "deviation_by_method_and_difficulty.csv",
            index=False,
        )
    _write_conclusion(method_summary, condition_summary)
    _save_method_dashboard(run_metrics, drone_metrics, method_summary)
    _save_factor_dashboard(run_metrics)
    _save_factor_heatmap(run_metrics)
    _save_difficulty_plot(run_metrics)
    print(f"Wrote deviation CSV files and graphs to {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()
