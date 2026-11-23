"""Summarize safety metrics and create leader-replacement comparisons."""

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
        load_run_metrics_by_difficulty_window,
    )
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(PROJECT_ROOT))
    from analysis.metrics_analysis._common import (
        PROJECT_ROOT,
        load_run_metrics_by_difficulty_window,
    )


OUTPUT_DIRECTORY = PROJECT_ROOT / "results" / "analysis" / "safety_performance"
DIFFICULTY_BAND_COUNT = 12
SAFETY_DISTANCE_M = 0.5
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

METRIC_COLUMNS = [
    "run_id",
    "baseline_nonfail_run_id",
    "path_id",
    "number_of_drone",
    "shape",
    "spread",
    "plane",
    "election_type",
    "fail_time",
    "min_separation",
    "min_separation_time",
    "baseline_min_separation",
    "n_close_steps",
]


def _load_metrics() -> pd.DataFrame:
    """Load run-level safety metrics from DuckDB."""
    return load_run_metrics_by_difficulty_window(METRIC_COLUMNS)


def _prepare_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Add baseline safety comparisons and success flags."""
    result = metrics.copy()
    if not any(
        score_column in result
        for score_column, _ in DIFFICULTY_WINDOWS
    ) and "difficulty_score" in result:
        for score_column, _ in DIFFICULTY_WINDOWS:
            result[score_column] = result["difficulty_score"].copy()
    result["separation_change_from_baseline"] = (
        result["min_separation"] - result["baseline_min_separation"]
    )
    result["separation_ratio_to_baseline"] = (
        result["min_separation"] / result["baseline_min_separation"]
    )
    result["safety_success"] = result["n_close_steps"].fillna(0).eq(0)
    result["safety_threshold_success"] = (
        result["min_separation"] >= SAFETY_DISTANCE_M
    )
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


def _method_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Create one safety summary row for each election method."""
    summary = (
        metrics.groupby("election_type", as_index=False)
        .agg(
            run_count=("run_id", "count"),
            safety_success_rate=("safety_success", "mean"),
            threshold_success_rate=("safety_threshold_success", "mean"),
            mean_min_separation=("min_separation", "mean"),
            median_min_separation=("min_separation", "median"),
            p05_min_separation=(
                "min_separation",
                lambda values: values.quantile(0.05),
            ),
            mean_min_separation_time=("min_separation_time", "mean"),
            mean_close_steps=("n_close_steps", "mean"),
            total_close_steps=("n_close_steps", "sum"),
            mean_baseline_min_separation=("baseline_min_separation", "mean"),
            mean_separation_change_from_baseline=(
                "separation_change_from_baseline",
                "mean",
            ),
            mean_separation_ratio_to_baseline=(
                "separation_ratio_to_baseline",
                "mean",
            ),
        )
        .sort_values("election_type")
        .reset_index(drop=True)
    )
    summary["safety_success_rate"] *= 100.0
    summary["threshold_success_rate"] *= 100.0
    return summary


def _condition_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize safety for every method and scenario factor."""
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
                safety_success_rate=("safety_success", "mean"),
                threshold_success_rate=("safety_threshold_success", "mean"),
                mean_min_separation=("min_separation", "mean"),
                median_min_separation=("min_separation", "median"),
                p05_min_separation=(
                    "min_separation",
                    lambda values: values.quantile(0.05),
                ),
                mean_close_steps=("n_close_steps", "mean"),
                mean_separation_change=(
                    "separation_change_from_baseline",
                    "mean",
                ),
            )
            .rename(columns={condition: "condition_value"})
        )
        grouped.insert(0, "condition", condition)
        grouped["safety_success_rate"] *= 100.0
        grouped["threshold_success_rate"] *= 100.0
        summaries.append(grouped)
    return pd.concat(summaries, ignore_index=True)


def _write_conclusion(
    summary: pd.DataFrame,
    condition_summary: pd.DataFrame | None = None,
) -> None:
    """Write a detailed, data-driven safety conclusion."""
    if summary.empty:
        conclusion = "No safety-performance data was available.\n"
    else:
        def percent(value: object) -> str:
            return "N/A" if pd.isna(value) else f"{float(value):.1f}%"

        safest = summary.loc[summary["safety_success_rate"].idxmax()]
        strongest_margin = summary.loc[
            summary["median_min_separation"].idxmax()
        ]
        fewest_violations = summary.loc[
            summary["mean_close_steps"].idxmin()
        ]
        lines = [
            "SAFETY-PERFORMANCE ANALYSIS CONCLUSION",
            "=======================================",
            "",
            "Overall scope",
            f"- Failed runs analysed: {int(summary['run_count'].sum())}",
            f"- Election methods compared: {len(summary)}",
            "",
            "Method comparison",
            (
                f"- Best safety success: {safest['election_type']} "
                f"({percent(safest['safety_success_rate'])})"
            ),
            (
                f"- Largest median minimum-separation margin: "
                f"{strongest_margin['election_type']} "
                f"({strongest_margin['median_min_separation']:.3f} m)"
            ),
            (
                f"- Fewest mean close-threshold steps: "
                f"{fewest_violations['election_type']} "
                f"({fewest_violations['mean_close_steps']:.3f} steps)"
            ),
        ]
        for _, row in summary.iterrows():
            lines.append(
                f"- {row['election_type']}: runs={int(row['run_count'])}, "
                f"safety success={percent(row['safety_success_rate'])}, "
                f"0.5 m threshold success="
                f"{percent(row['threshold_success_rate'])}, "
                f"mean separation={row['mean_min_separation']:.3f} m, "
                f"median separation={row['median_min_separation']:.3f} m, "
                f"5th-percentile separation="
                f"{row['p05_min_separation']:.3f} m, "
                f"mean close steps={row['mean_close_steps']:.3f}, "
                f"total close steps={row['total_close_steps']:.0f}, "
                f"change from baseline="
                f"{row['mean_separation_change_from_baseline']:.3f} m, "
                f"ratio to baseline="
                f"{row['mean_separation_ratio_to_baseline']:.3f}"
            )
        if condition_summary is not None:
            lines.extend(["", "Safety by scenario factor"])
            for condition, grouped in condition_summary.groupby(
                "condition",
                sort=False,
            ):
                valid = grouped.dropna(subset=["safety_success_rate"])
                if valid.empty:
                    continue
                safest = valid.loc[
                    valid["safety_success_rate"].idxmax()
                ]
                lowest_margin = valid.loc[
                    valid["p05_min_separation"].idxmin()
                ]
                lines.append(
                    f"- {condition}: safest={safest['election_type']} at "
                    f"{safest['condition_value']} "
                    f"({percent(safest['safety_success_rate'])}, "
                    f"n={int(safest['run_count'])}); "
                    f"lowest 5th-percentile margin="
                    f"{lowest_margin['election_type']} at "
                    f"{lowest_margin['condition_value']} "
                    f"({lowest_margin['p05_min_separation']:.3f} m)"
                )
        lines.extend(
            [
                "",
                "Interpretation",
                (
                    "Higher separation and safety-success values indicate "
                    "greater safety margin. Lower close-step counts indicate "
                    "fewer threshold violations. A negative change from "
                    "baseline means the failure reduced separation."
                ),
            ]
        )
        conclusion = "\n".join(lines) + "\n"
    (OUTPUT_DIRECTORY / "safety_performance_conclusion.txt").write_text(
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
    """Save a grouped safety bar chart."""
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
    """Save a dense-data-friendly safety distribution plot by method."""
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
    """Save minimum separation by method and scenario condition."""
    if condition == "difficulty_score":
        save_faceted_difficulty_scatter(
            metrics,
            "min_separation",
            OUTPUT_DIRECTORY,
            filename,
            title,
            "Each point is one failed run; the line summarizes the continuous score relationship.",
            "Minimum separation (m)",
        )
        return

    grouped = (
        metrics.groupby(["election_type", condition], as_index=False)
        .agg(minimum_separation=("min_separation", "mean"))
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
            .reindex(categories)["minimum_separation"]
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
    axis.set_ylabel("Mean minimum separation (m)")
    axis.set_xticks(x, categories, rotation=30)
    axis.legend()
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(OUTPUT_DIRECTORY / filename, dpi=180)
    plt.close(figure)


def _save_method_dashboard(
    metrics: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    """Save the main safety comparison as one four-panel figure."""
    if summary.empty:
        return

    methods = summary["election_type"].tolist()
    x = np.arange(len(methods))
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].bar(
        x,
        summary["safety_success_rate"],
        color="#2a9d8f",
    )
    axes[0, 0].set_title("Safety success")
    axes[0, 0].set_ylabel("Runs with no close timesteps (%)")
    axes[0, 0].set_ylim(0, 100)

    separation_groups = [
        metrics.loc[
            metrics["election_type"] == method, "min_separation"
        ].dropna().to_numpy()
        for method in methods
    ]
    axes[0, 1].boxplot(
        separation_groups,
        tick_labels=methods,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": "#d8f3dc"},
        medianprops={"color": "#d00000", "linewidth": 2},
    )
    axes[0, 1].set_title("Minimum-separation distribution")
    axes[0, 1].set_ylabel("Minimum separation (m)")

    degradation_groups = [
        metrics.loc[
            metrics["election_type"] == method,
            "separation_change_from_baseline",
        ].dropna().to_numpy()
        for method in methods
    ]
    axes[1, 0].boxplot(
        degradation_groups,
        tick_labels=methods,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": "#fcecc9"},
        medianprops={"color": "#d00000", "linewidth": 2},
    )
    axes[1, 0].axhline(0.0, color="#222222", linestyle="--", linewidth=1.2)
    axes[1, 0].set_title("Safety change relative to baseline")
    axes[1, 0].set_ylabel("Failed - baseline separation (m)")

    close_step_groups = [
        metrics.loc[
            metrics["election_type"] == method, "n_close_steps"
        ].dropna().to_numpy()
        for method in methods
    ]
    axes[1, 1].boxplot(
        close_step_groups,
        tick_labels=methods,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": "#f4cccc"},
        medianprops={"color": "#d00000", "linewidth": 2},
    )
    axes[1, 1].set_title("Safety-violation distribution")
    axes[1, 1].set_ylabel("Close timesteps")

    for axis in axes.flat:
        axis.set_xticks(x, methods, rotation=25)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    figure.suptitle(
        "Safety performance by election method",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.925,
        "Higher safety success and separation are better. Values below zero "
        "in the baseline panel indicate safety degradation after failure.",
        ha="center",
        wrap=True,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(
        OUTPUT_DIRECTORY / "safety_method_dashboard.png",
        dpi=180,
    )
    plt.close(figure)


def _save_factor_dashboard(metrics: pd.DataFrame) -> None:
    """Save safety success and separation across scenario factors."""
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
                safety_success=("safety_success", "mean"),
                separation=("min_separation", "mean"),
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
                values["safety_success"] * 100.0,
                marker="o",
                label=method,
            )
            axes[1, column_index].plot(
                x,
                values["separation"],
                marker="o",
                label=method,
            )
        axes[0, column_index].set_title(label)
        axes[0, column_index].set_ylim(0, 100)
        axes[0, column_index].set_ylabel("Safety success (%)")
        axes[1, column_index].set_ylabel("Mean separation (m)")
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
        "Safety response to scenario factors",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.925,
        "Each line is an election method. Compare lines within a column "
        "to isolate how each factor changes safety success and separation.",
        ha="center",
        wrap=True,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.89))
    figure.savefig(
        OUTPUT_DIRECTORY / "safety_factor_dashboard.png",
        dpi=180,
    )
    plt.close(figure)


def _save_factor_heatmap(metrics: pd.DataFrame) -> None:
    """Save method-by-category safety heatmaps for all scenario factors."""
    factors = [
        ("shape", "Formation shape"),
        ("spread", "Formation spread"),
        ("plane", "Formation plane"),
        ("number_of_drone", "Swarm size"),
    ]
    methods = sorted(metrics["election_type"].dropna().unique())
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(14, 9),
        squeeze=False,
    )
    for panel_index, (factor, label) in enumerate(factors):
        axis = axes.flat[panel_index]
        grouped = (
            metrics.dropna(subset=[factor])
            .groupby(["election_type", factor], as_index=False)
            .agg(safety_success=("safety_success", "mean"))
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
                    matrix[method_index, category_index] = (
                        float(match["safety_success"].iloc[0]) * 100.0
                    )
        image = axis.imshow(
            matrix,
            aspect="auto",
            cmap="RdYlGn",
            vmin=0,
            vmax=100,
        )
        axis.set_title(label)
        axis.set_xticks(
            np.arange(len(categories)),
            [str(category) for category in categories],
            rotation=35,
            ha="right",
        )
        axis.set_yticks(np.arange(len(methods)), methods)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                if np.isfinite(value):
                    axis.text(
                        column,
                        row,
                        f"{value:.0f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if value < 25 or value >= 85 else "black",
                    )
    colorbar = figure.colorbar(
        image,
        ax=axes.ravel().tolist(),
        fraction=0.025,
        pad=0.06,
    )
    colorbar.set_label("Safety success (%)")
    figure.subplots_adjust(
        left=0.14,
        right=0.84,
        bottom=0.10,
        top=0.80,
        wspace=0.32,
        hspace=0.42,
    )
    figure.suptitle(
        "Election-method safety by scenario factor",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    figure.text(
        0.5,
        0.935,
        "Each cell shows the percentage of failed runs with no close-timestep "
        "violation; greener cells indicate stronger safety.",
        ha="center",
        wrap=True,
    )
    figure.savefig(
        OUTPUT_DIRECTORY / "safety_factor_heatmap.png",
        dpi=180,
    )
    plt.close(figure)


def _save_difficulty_plot(metrics: pd.DataFrame) -> None:
    """Plot safety profiles for each of the three difficulty time windows."""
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
                safety_success=("safety_success", "mean"),
                p05_separation=(
                    "min_separation",
                    lambda values: values.quantile(0.05),
                ),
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
                values["p05_separation"],
                marker="o",
                linewidth=2,
                label=method,
            )
        axis.set_title(label)
        axis.set_ylabel("5th-percentile minimum separation (m)")
        axis.axhline(
            SAFETY_DISTANCE_M,
            color="#222222",
            linestyle="--",
            linewidth=1.2,
            label="0.5 m threshold",
        )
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
        "Safety performance as difficulty changes across time windows",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.925,
        "Each panel uses an independent difficulty scale for its time window; "
        "the dashed line marks the 0.5 m safety threshold.",
        ha="center",
        wrap=True,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(
        OUTPUT_DIRECTORY / "safety_by_method_and_difficulty.png",
        dpi=180,
    )
    plt.close(figure)


def main() -> None:
    """Create safety CSV summaries and graphs."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for legacy_name in (
        "minimum_separation_by_method.png",
        "safety_violations_by_method.png",
        "safety_success_rate_by_method.png",
        "safety_degradation_by_method.png",
        "safety_by_shape.png",
        "safety_by_spread.png",
        "safety_by_swarm_size.png",
        "safety_by_difficulty.png",
        "safety_separation_vs_difficulty.png",
    ):
        legacy_plot = OUTPUT_DIRECTORY / legacy_name
        if legacy_plot.exists():
            legacy_plot.unlink()
    metrics = _prepare_metrics(_load_metrics())
    summary = _method_summary(metrics)
    condition_summary = _condition_summary(metrics)
    metrics.to_csv(
        OUTPUT_DIRECTORY / "safety_run_results.csv",
        index=False,
    )
    summary.to_csv(
        OUTPUT_DIRECTORY / "safety_method_summary.csv",
        index=False,
    )
    condition_summary.to_csv(
        OUTPUT_DIRECTORY / "safety_by_condition.csv",
        index=False,
    )
    difficulty_summaries = []
    for score_column, label in DIFFICULTY_WINDOWS:
        band_column = score_column.replace(
            "difficulty_score",
            "difficulty_band",
        )
        if band_column not in metrics:
            continue
        window_summary = condition_summary.loc[
            condition_summary["condition"] == band_column
        ].copy()
        window_summary.insert(1, "time_window", label)
        difficulty_summaries.append(window_summary)
    if difficulty_summaries:
        pd.concat(difficulty_summaries, ignore_index=True).to_csv(
            OUTPUT_DIRECTORY / "safety_by_method_and_difficulty.csv",
            index=False,
        )
    _write_conclusion(summary, condition_summary)
    _save_method_dashboard(metrics, summary)
    _save_factor_dashboard(metrics)
    _save_factor_heatmap(metrics)
    _save_difficulty_plot(metrics)
    print(f"Wrote safety CSV files and graphs to {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()
