"""Analyze leader-replacement robustness across experimental conditions."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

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


OUTPUT_DIRECTORY = PROJECT_ROOT / "results" / "analysis" / "robustness"
DIFFICULTY_BAND_COUNT = 12
DIFFICULTY_WINDOWS = (
    ("difficulty_score_pre_fail_1s", "Pre-failure (1 s)"),
    ("difficulty_score_post_fail_1s", "Post-failure (1 s)"),
    ("difficulty_score_post_fail_3s", "Post-failure (3 s)"),
)

RUN_COLUMNS = [
    "run_id",
    "path_id",
    "number_of_drone",
    "shape",
    "spread",
    "plane",
    "election_type",
    "fail_time",
    "mean_error",
    "peak_error",
    "settle_time_01",
    "n_matched_01",
    "n_never_matched_01",
    "n_unstable_01",
    "min_separation",
    "n_close_steps",
]

def _load_metrics() -> pd.DataFrame:
    """Load run metrics and post-failure trajectory difficulty."""
    return load_run_metrics_by_difficulty_window(RUN_COLUMNS)


def _prepare_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Add normalized recovery and safety values."""
    result = metrics.copy()
    if not any(
        score_column in result
        for score_column, _ in DIFFICULTY_WINDOWS
    ) and "difficulty_score" in result:
        for score_column, _ in DIFFICULTY_WINDOWS:
            result[score_column] = result["difficulty_score"].copy()
    survivor_count = result["number_of_drone"] - 1
    result["recovery_success_01"] = result["settle_time_01"].notna()
    result["matched_percentage_01"] = (
        100.0 * result["n_matched_01"] / survivor_count
    )
    result["safety_success"] = result["n_close_steps"].fillna(0).eq(0)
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


def _group_summary(
    metrics: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    """Summarize recovery, deviation, and safety by condition."""
    return (
        metrics.groupby(group_columns, as_index=False, dropna=False)
        .agg(
            run_count=("run_id", "count"),
            recovery_success_rate=("recovery_success_01", "mean"),
            mean_settle_time=("settle_time_01", "mean"),
            median_settle_time=("settle_time_01", "median"),
            mean_matched_percentage=("matched_percentage_01", "mean"),
            mean_error=("mean_error", "mean"),
            mean_peak_error=("peak_error", "mean"),
            mean_min_separation=("min_separation", "mean"),
            mean_close_steps=("n_close_steps", "mean"),
            safety_success_rate=("safety_success", "mean"),
        )
        .assign(
            recovery_success_rate=lambda frame: (
                frame["recovery_success_rate"] * 100.0
            ),
            safety_success_rate=lambda frame: (
                frame["safety_success_rate"] * 100.0
            ),
        )
        .sort_values(group_columns)
        .reset_index(drop=True)
    )


def _condition_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize robustness for each method and scenario factor."""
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
                recovery_success_rate=("recovery_success_01", "mean"),
                median_settle_time=("settle_time_01", "median"),
                mean_matched_percentage=("matched_percentage_01", "mean"),
                mean_error=("mean_error", "mean"),
                mean_peak_error=("peak_error", "mean"),
                mean_min_separation=("min_separation", "mean"),
                mean_close_steps=("n_close_steps", "mean"),
                safety_success_rate=("safety_success", "mean"),
            )
            .rename(columns={condition: "condition_value"})
        )
        grouped.insert(0, "condition", condition)
        grouped["recovery_success_rate"] *= 100.0
        grouped["safety_success_rate"] *= 100.0
        summaries.append(grouped)
    return pd.concat(summaries, ignore_index=True)


def _write_conclusion(
    summary: pd.DataFrame,
    condition_summary: pd.DataFrame | None = None,
) -> None:
    """Write a detailed, data-driven robustness conclusion."""
    if summary.empty:
        conclusion = "No robustness data was available.\n"
    else:
        def percent(value: object) -> str:
            return "N/A" if pd.isna(value) else f"{float(value):.1f}%"

        best_recovery = summary.loc[
            summary["recovery_success_rate"].idxmax()
        ]
        valid_median = summary.dropna(subset=["median_settle_time"])
        lines = [
            "ROBUSTNESS ANALYSIS CONCLUSION",
            "==============================",
            "",
            "Overall scope",
            f"- Failed runs analysed: {int(summary['run_count'].sum())}",
            f"- Election methods compared: {len(summary)}",
            "",
            "Method comparison",
            (
                f"- Best recovery success: "
                f"{best_recovery['election_type']} "
                f"({percent(best_recovery['recovery_success_rate'])})"
            ),
        ]
        for _, row in summary.iterrows():
            lines.append(
                f"- {row['election_type']}: runs={int(row['run_count'])}, "
                f"recovery success={percent(row['recovery_success_rate'])}, "
                f"safety success={percent(row['safety_success_rate'])}, "
                f"median settle={row['median_settle_time']:.3f} s, "
                f"mean settle={row['mean_settle_time']:.3f} s, "
                f"matched={row['mean_matched_percentage']:.1f}%, "
                f"mean error={row['mean_error']:.3f} m, "
                f"mean peak error={row['mean_peak_error']:.3f} m, "
                f"minimum separation={row['mean_min_separation']:.3f} m, "
                f"close steps={row['mean_close_steps']:.3f}"
            )
        if not valid_median.empty:
            fastest = valid_median.loc[
                valid_median["median_settle_time"].idxmin()
            ]
            lines.append(
                f"- Fastest median recovery: "
                f"{fastest['election_type']} "
                f"({fastest['median_settle_time']:.3f} s)."
            )
        safest = summary.loc[summary["safety_success_rate"].idxmax()]
        lines.append(
            f"- Best safety success: "
            f"{safest['election_type']} "
            f"({percent(safest['safety_success_rate'])})"
        )
        if condition_summary is not None:
            lines.extend(["", "Robustness by scenario factor"])
            for condition, grouped in condition_summary.groupby(
                "condition",
                sort=False,
            ):
                valid = grouped.dropna(subset=["safety_success_rate"])
                if valid.empty:
                    continue
                safest_condition = valid.loc[
                    valid["safety_success_rate"].idxmax()
                ]
                weakest = valid.loc[
                    valid["mean_error"].idxmax()
                ]
                lines.append(
                    f"- {condition}: safest={safest_condition['election_type']} "
                    f"at {safest_condition['condition_value']} "
                    f"({percent(safest_condition['safety_success_rate'])}, "
                    f"n={int(safest_condition['run_count'])}); "
                    f"highest mean error={weakest['election_type']} at "
                    f"{weakest['condition_value']} "
                    f"({weakest['mean_error']:.3f} m)"
                )
        lines.extend(
            [
                "",
                "Interpretation",
                (
                    "A robust election method should combine high recovery "
                    "and safety success with low recovery time, trajectory "
                    "error, close-step count, and stable minimum separation."
                ),
            ]
        )
        conclusion = "\n".join(lines) + "\n"
    (OUTPUT_DIRECTORY / "robustness_conclusion.txt").write_text(
        conclusion,
        encoding="utf-8",
    )


def _save_line_plot(
    metrics: pd.DataFrame,
    x_column: str,
    title: str,
    description: str,
    xlabel: str,
    ylabel: str,
    filename: str,
) -> None:
    """Save a method comparison line plot for one numeric condition."""
    grouped = (
        metrics.groupby(["election_type", x_column], as_index=False)
        .agg(
            recovery_time=("settle_time_01", "median"),
            recovery_success_rate=("recovery_success_01", "mean"),
        )
        .sort_values(x_column)
    )
    figure, axis = plt.subplots(figsize=(10, 6))
    for method, group in grouped.groupby("election_type", sort=True):
        axis.plot(
            group[x_column],
            group["recovery_time"],
            marker="o",
            label=method,
        )
    figure.suptitle(title, fontsize=14, fontweight="bold")
    figure.text(0.5, 0.925, description, ha="center", wrap=True)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    if x_column == "number_of_drone":
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.legend()
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(OUTPUT_DIRECTORY / filename, dpi=180)
    plt.close(figure)


def _save_category_plot(
    metrics: pd.DataFrame,
    category: str,
    title: str,
    description: str,
    xlabel: str,
    filename: str,
) -> None:
    """Save a grouped recovery-time plot for a categorical condition."""
    grouped = (
        metrics.groupby(["election_type", category], as_index=False)
        .agg(recovery_time=("settle_time_01", "median"))
    )
    categories = sorted(grouped[category].dropna().unique())
    methods = sorted(grouped["election_type"].dropna().unique())
    x = np.arange(len(categories))
    width = 0.8 / max(1, len(methods))
    figure, axis = plt.subplots(figsize=(10, 6))
    for index, method in enumerate(methods):
        values = (
            grouped[grouped["election_type"] == method]
            .set_index(category)
            .reindex(categories)["recovery_time"]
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
    axis.set_ylabel("Median settle time (s)")
    axis.set_xticks(x, categories, rotation=30)
    axis.legend()
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(OUTPUT_DIRECTORY / filename, dpi=180)
    plt.close(figure)


def _save_difficulty_scatter(metrics: pd.DataFrame) -> None:
    """Compatibility alias; use the method-and-difficulty profile instead."""
    _save_method_difficulty_plot(metrics)


def _save_method_difficulty_plot(metrics: pd.DataFrame) -> None:
    """Plot robustness profiles for each of the three difficulty time windows."""
    available_windows = [
        (score_column, label)
        for score_column, label in DIFFICULTY_WINDOWS
        if score_column in metrics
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
                mean_error=("mean_error", "mean"),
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
                values["safety_success"] * 100.0,
                marker="o",
                linewidth=2,
                label=method,
            )
        axis.set_title(label)
        axis.set_ylabel("Safety success (%)")
        axis.set_ylim(0, 100)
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
        "Robustness performance as difficulty changes across time windows",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.925,
        "Each panel uses an independent difficulty scale for its time window.",
        ha="center",
        wrap=True,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(
        OUTPUT_DIRECTORY / "robustness_by_method_and_difficulty.png",
        dpi=180,
    )
    plt.close(figure)


def _save_method_dashboard(
    metrics: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    """Save the main robustness comparison as one four-panel figure."""
    if summary.empty:
        return

    methods = summary["election_type"].tolist()
    x = np.arange(len(methods))
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].bar(
        x - 0.18,
        summary["recovery_success_rate"],
        0.36,
        label="Recovery success",
    )
    axes[0, 0].bar(
        x + 0.18,
        summary["safety_success_rate"],
        0.36,
        label="Safety success",
    )
    axes[0, 0].set_title("Recovery and safety success")
    axes[0, 0].set_ylabel("Successful runs (%)")
    axes[0, 0].set_ylim(0, 100)
    axes[0, 0].legend()

    error_groups = [
        metrics.loc[
            metrics["election_type"] == method, "mean_error"
        ].dropna().to_numpy()
        for method in methods
    ]
    axes[0, 1].boxplot(
        error_groups,
        tick_labels=methods,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": "#fcecc9"},
        medianprops={"color": "#d00000", "linewidth": 2},
    )
    axes[0, 1].set_title("Tracking-error distribution")
    axes[0, 1].set_ylabel("Mean position error (m)")

    separation_groups = [
        metrics.loc[
            metrics["election_type"] == method, "min_separation"
        ].dropna().to_numpy()
        for method in methods
    ]
    axes[1, 0].boxplot(
        separation_groups,
        tick_labels=methods,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": "#d8f3dc"},
        medianprops={"color": "#d00000", "linewidth": 2},
    )
    axes[1, 0].axhline(
        0.5,
        color="#222222",
        linestyle="--",
        linewidth=1.2,
        label="Safety threshold",
    )
    axes[1, 0].set_title("Safety-margin distribution")
    axes[1, 0].set_ylabel("Minimum separation (m)")
    axes[1, 0].legend()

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
        "Robustness performance by election method",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.925,
        "Higher safety success and separation margins are better; lower "
        "tracking error and close-timestep counts indicate stronger robustness.",
        ha="center",
        wrap=True,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(
        OUTPUT_DIRECTORY / "robustness_method_dashboard.png",
        dpi=180,
    )
    plt.close(figure)


def _save_factor_dashboard(metrics: pd.DataFrame) -> None:
    """Save safety and tracking-error responses across experimental factors."""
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
                safety=("safety_success", "mean"),
                mean_error=("mean_error", "mean"),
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
                values["safety"] * 100.0,
                marker="o",
                label=method,
            )
            axes[1, column_index].plot(
                x,
                values["mean_error"],
                marker="o",
                label=method,
            )
        axes[0, column_index].set_title(label)
        axes[0, column_index].set_ylim(0, 100)
        axes[0, column_index].set_ylabel("Safety success (%)")
        axes[1, column_index].set_ylabel("Mean error (m)")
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
        "Robustness response to scenario factors",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.925,
        "Each line is an election method. Compare lines within a column "
        "to isolate how each factor changes safety and tracking error.",
        ha="center",
        wrap=True,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.89))
    figure.savefig(
        OUTPUT_DIRECTORY / "robustness_factor_dashboard.png",
        dpi=180,
    )
    plt.close(figure)


def main() -> None:
    """Create robustness CSV summaries and graphs."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for legacy_name in (
        "recovery_time_by_swarm_size.png",
        "recovery_time_by_formation_shape.png",
        "recovery_time_by_formation_spread.png",
        "recovery_time_vs_difficulty.png",
        "robustness_error_vs_difficulty.png",
    ):
        legacy_plot = OUTPUT_DIRECTORY / legacy_name
        if legacy_plot.exists():
            legacy_plot.unlink()
    metrics = _prepare_metrics(_load_metrics())

    condition_summary = _condition_summary(metrics)
    method_summary = _group_summary(metrics, ["election_type"])

    metrics.to_csv(
        OUTPUT_DIRECTORY / "robustness_run_results.csv",
        index=False,
    )
    condition_summary.to_csv(
        OUTPUT_DIRECTORY / "robustness_by_condition.csv",
        index=False,
    )
    method_summary.to_csv(
        OUTPUT_DIRECTORY / "robustness_method_summary.csv",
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
        combined_difficulty_summary = pd.concat(
            difficulty_summaries,
            ignore_index=True,
        )
        combined_difficulty_summary.to_csv(
            OUTPUT_DIRECTORY / "robustness_by_difficulty.csv",
            index=False,
        )
        combined_difficulty_summary.to_csv(
            OUTPUT_DIRECTORY
            / "robustness_by_method_and_difficulty.csv",
            index=False,
        )
    _write_conclusion(method_summary, condition_summary)
    _save_method_dashboard(metrics, method_summary)
    _save_factor_dashboard(metrics)
    _save_method_difficulty_plot(metrics)

    print(f"Wrote robustness CSV files and graphs to {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()
