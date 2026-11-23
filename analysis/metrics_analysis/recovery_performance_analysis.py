"""Summarize leader-replacement recovery metrics and create comparison plots."""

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


OUTPUT_DIRECTORY = PROJECT_ROOT / "results" / "analysis" / "recovery_performance"
DIFFICULTY_BAND_COUNT = 12
DIFFICULTY_WINDOWS = (
    ("difficulty_score_pre_fail_1s", "Pre-failure (1 s)"),
    ("difficulty_score_post_fail_1s", "Post-failure (1 s)"),
    ("difficulty_score_post_fail_3s", "Post-failure (3 s)"),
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
    "settle_time_01",
    "settle_time_002",
    "n_matched_01",
    "n_never_matched_01",
    "n_unstable_01",
    "n_matched_002",
    "n_never_matched_002",
    "n_unstable_002",
    "n_close_steps",
]

DRONE_COLUMNS = [
    "run_id",
    "excursions_01",
    "excursions_002",
]


def _load_metrics() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the run-level and drone-level recovery metrics."""
    run_metrics = load_run_metrics_by_difficulty_window(RUN_COLUMNS)
    drone_metrics = load_drone_metrics(DRONE_COLUMNS)
    return run_metrics, drone_metrics


def _prepare_run_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Add success flags and normalized percentages to each run."""
    result = metrics.copy()
    survivor_count = result["number_of_drone"] - 1
    result["recovery_success_01"] = result["settle_time_01"].notna()
    result["recovery_success_002"] = result["settle_time_002"].notna()
    result["matched_percentage_01"] = (
        100.0 * result["n_matched_01"] / survivor_count
    )
    result["matched_percentage_002"] = (
        100.0 * result["n_matched_002"] / survivor_count
    )
    result["unstable_percentage_01"] = (
        100.0 * result["n_unstable_01"] / survivor_count
    )
    result["unstable_percentage_002"] = (
        100.0 * result["n_unstable_002"] / survivor_count
    )
    result["never_matched_percentage_01"] = (
        100.0 * result["n_never_matched_01"] / survivor_count
    )
    result["never_matched_percentage_002"] = (
        100.0 * result["n_never_matched_002"] / survivor_count
    )
    result["safety_success"] = result["n_close_steps"].fillna(0).eq(0)
    for score_column, _ in DIFFICULTY_WINDOWS:
        if score_column in result:
            band_column = score_column.replace(
                "difficulty_score",
                "difficulty_band",
            )
            result[band_column] = _difficulty_bands(result[score_column])
    if "difficulty_band_post_fail_3s" in result:
        result["difficulty_band"] = result[
            "difficulty_band_post_fail_3s"
        ].copy()
    return result


def _difficulty_bands(values: pd.Series) -> pd.Series:
    """Assign readable, equally spaced trajectory-difficulty bands."""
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


def _prepare_drone_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-drone excursions to one row per failed run."""
    if metrics.empty:
        return pd.DataFrame(
            columns=[
                "run_id",
                "mean_excursions_01",
                "mean_excursions_002",
            ]
        )
    return (
        metrics.groupby("run_id", as_index=False)
        .agg(
            mean_excursions_01=("excursions_01", "mean"),
            mean_excursions_002=("excursions_002", "mean"),
        )
    )


def _method_summary(
    run_metrics: pd.DataFrame,
    drone_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Create one summary row for each election method."""
    run_metrics = run_metrics.merge(drone_metrics, on="run_id", how="left")
    summary = (
        run_metrics.groupby("election_type", as_index=False)
        .agg(
            run_count=("run_id", "count"),
            recovery_success_rate_01=("recovery_success_01", "mean"),
            recovery_success_rate_002=("recovery_success_002", "mean"),
            mean_settle_time_01=("settle_time_01", "mean"),
            median_settle_time_01=("settle_time_01", "median"),
            p95_settle_time_01=(
                "settle_time_01",
                lambda values: values.quantile(0.95),
            ),
            mean_settle_time_002=("settle_time_002", "mean"),
            median_settle_time_002=("settle_time_002", "median"),
            p95_settle_time_002=(
                "settle_time_002",
                lambda values: values.quantile(0.95),
            ),
            mean_matched_percentage_01=("matched_percentage_01", "mean"),
            mean_matched_percentage_002=("matched_percentage_002", "mean"),
            mean_unstable_percentage_01=("unstable_percentage_01", "mean"),
            mean_unstable_percentage_002=("unstable_percentage_002", "mean"),
            mean_never_matched_percentage_01=(
                "never_matched_percentage_01",
                "mean",
            ),
            mean_never_matched_percentage_002=(
                "never_matched_percentage_002",
                "mean",
            ),
            mean_excursions_01=("mean_excursions_01", "mean"),
            mean_excursions_002=("mean_excursions_002", "mean"),
        )
    )
    summary["recovery_success_rate_01"] *= 100.0
    summary["recovery_success_rate_002"] *= 100.0
    return summary.sort_values("election_type").reset_index(drop=True)


def _condition_summary(
    metrics: pd.DataFrame,
    drone_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize recovery quality for every method and scenario factor."""
    metrics = metrics.merge(drone_metrics, on="run_id", how="left")
    aggregations = {
        "run_count": ("run_id", "count"),
        "recovery_success_rate_01": ("recovery_success_01", "mean"),
        "recovery_success_rate_002": ("recovery_success_002", "mean"),
        "median_settle_time_01": ("settle_time_01", "median"),
        "median_settle_time_002": ("settle_time_002", "median"),
        "mean_matched_percentage_01": ("matched_percentage_01", "mean"),
        "mean_unstable_percentage_01": ("unstable_percentage_01", "mean"),
        "mean_never_matched_percentage_01": (
            "never_matched_percentage_01",
            "mean",
        ),
        "mean_excursions_01": ("mean_excursions_01", "mean"),
        "safety_success_rate": ("safety_success", "mean"),
    }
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
            metrics.dropna(subset=[condition]).groupby(
                ["election_type", condition],
                as_index=False,
            )
            .agg(**aggregations)
            .rename(columns={condition: "condition_value"})
        )
        grouped.insert(0, "condition", condition)
        summaries.append(grouped)
    result = pd.concat(summaries, ignore_index=True)
    for column in (
        "recovery_success_rate_01",
        "recovery_success_rate_002",
        "safety_success_rate",
    ):
        result[column] *= 100.0
    return result


def _write_conclusion(
    summary: pd.DataFrame,
    condition_summary: pd.DataFrame,
) -> None:
    """Write a detailed, data-driven recovery-performance conclusion."""
    if summary.empty:
        conclusion = "No recovery-performance data was available.\n"
    else:
        def percent(value: object) -> str:
            return "N/A" if pd.isna(value) else f"{float(value):.1f}%"

        best_success = summary.loc[
            summary["recovery_success_rate_01"].idxmax()
        ]
        best_fine_success = summary.loc[
            summary["recovery_success_rate_002"].idxmax()
        ]
        valid_median = summary.dropna(subset=["median_settle_time_01"])
        lines = [
            "RECOVERY-PERFORMANCE ANALYSIS CONCLUSION",
            "=========================================",
            "",
            "Overall scope",
            f"- Failed runs analysed: {int(summary['run_count'].sum())}",
            f"- Election methods compared: {len(summary)}",
            "",
            "Method comparison",
            (
                f"- Best loose-tolerance recovery: "
                f"{best_success['election_type']} "
                f"({percent(best_success['recovery_success_rate_01'])})"
            ),
            (
                f"- Best tight-tolerance recovery: "
                f"{best_fine_success['election_type']} "
                f"({percent(best_fine_success['recovery_success_rate_002'])})"
            ),
        ]
        for _, row in summary.iterrows():
            lines.append(
                f"- {row['election_type']}: runs={int(row['run_count'])}, "
                f"loose success={percent(row['recovery_success_rate_01'])}, "
                f"tight success={percent(row['recovery_success_rate_002'])}, "
                f"median settle={row['median_settle_time_01']:.3f} s, "
                f"p95 settle={row['p95_settle_time_01']:.3f} s, "
                f"matched={row['mean_matched_percentage_01']:.1f}%, "
                f"unstable={row['mean_unstable_percentage_01']:.1f}%, "
                f"never matched="
                f"{row['mean_never_matched_percentage_01']:.1f}%, "
                f"excursions={row['mean_excursions_01']:.3f}"
            )
        if not valid_median.empty:
            fastest = valid_median.loc[
                valid_median["median_settle_time_01"].idxmin()
            ]
            lines.append(
                f"- Fastest median loose-tolerance recovery: "
                f"{fastest['election_type']} "
                f"({fastest['median_settle_time_01']:.3f} s)."
            )
        lines.extend(["", "Condition comparison"])
        for condition, group in condition_summary.groupby("condition", sort=False):
            valid = group.dropna(subset=["recovery_success_rate_01"])
            if valid.empty:
                continue
            best = valid.loc[valid["recovery_success_rate_01"].idxmax()]
            worst = valid.loc[valid["recovery_success_rate_01"].idxmin()]
            lines.append(
                f"- {condition}: best={best['election_type']} at "
                f"{best['condition_value']} "
                f"({percent(best['recovery_success_rate_01'])}, "
                f"n={int(best['run_count'])}); "
                f"weakest={worst['election_type']} at "
                f"{worst['condition_value']} "
                f"({percent(worst['recovery_success_rate_01'])}, "
                f"n={int(worst['run_count'])})"
            )
        lines.extend(
            [
                "",
                "Interpretation",
                (
                    "Higher success and matched percentages indicate more "
                    "complete recovery. Lower settle time, instability, "
                    "never-matched percentage, and excursion counts indicate "
                    "more reliable recovery."
                ),
            ]
        )
        conclusion = "\n".join(lines) + "\n"
    (OUTPUT_DIRECTORY / "recovery_performance_conclusion.txt").write_text(
        conclusion,
        encoding="utf-8",
    )


def _save_method_dashboard(
    metrics: pd.DataFrame,
    summary: pd.DataFrame,
    drone_metrics: pd.DataFrame,
) -> None:
    """Save the main method comparison as one compact four-panel figure."""
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    methods = summary["election_type"].tolist()
    x = np.arange(len(methods))
    colors = [f"C{index}" for index in range(len(methods))]

    axes[0, 0].bar(
        x - 0.18,
        summary["recovery_success_rate_01"],
        0.36,
        label="Loose (0.1)",
    )
    axes[0, 0].bar(
        x + 0.18,
        summary["recovery_success_rate_002"],
        0.36,
        label="Tight (0.02)",
    )
    axes[0, 0].set_title("Recovery success")
    axes[0, 0].set_ylabel("Successful runs (%)")
    axes[0, 0].set_ylim(0, 100)
    axes[0, 0].legend()

    for index, method in enumerate(methods):
        values = metrics.loc[
            metrics["election_type"] == method, "settle_time_01"
        ].dropna()
        if len(values):
            violin = axes[0, 1].violinplot(
                values.to_numpy(),
                positions=[index],
                widths=0.8,
                showmeans=False,
                showmedians=True,
                showextrema=True,
            )
            violin["bodies"][0].set_facecolor(colors[index])
            violin["bodies"][0].set_alpha(0.65)
    axes[0, 1].set_title("Successful-run recovery-time distribution")
    axes[0, 1].set_ylabel("Settle time (s)")

    status_columns = [
        ("mean_matched_percentage_01", "Matched"),
        ("mean_unstable_percentage_01", "Unstable"),
        ("mean_never_matched_percentage_01", "Never matched"),
    ]
    bottom = np.zeros(len(summary))
    for column, label in status_columns:
        axes[1, 0].bar(x, summary[column], bottom=bottom, label=label)
        bottom += summary[column].to_numpy()
    axes[1, 0].set_title("Survivor outcome composition")
    axes[1, 0].set_ylabel("Surviving drones (%)")
    axes[1, 0].set_ylim(0, 100)
    axes[1, 0].legend()

    excursions = metrics.merge(drone_metrics, on="run_id", how="left")
    groups = [
        excursions.loc[
            excursions["election_type"] == method, "mean_excursions_01"
        ].dropna().to_numpy()
        for method in methods
    ]
    axes[1, 1].boxplot(
        groups,
        tick_labels=methods,
        patch_artist=True,
        showfliers=False,
        boxprops={"facecolor": "#d9edf7"},
        medianprops={"color": "#d00000", "linewidth": 2},
    )
    axes[1, 1].set_title("Recovery stability")
    axes[1, 1].set_ylabel("Mean excursions per drone")

    for axis in axes.flat:
        axis.set_xticks(x, methods, rotation=25)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    figure.suptitle(
        "Recovery performance by election method",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.925,
        "Higher success and matched percentages are better; lower settle time "
        "and excursions indicate faster, more stable recovery.",
        ha="center",
        wrap=True,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(
        OUTPUT_DIRECTORY / "recovery_method_dashboard.png",
        dpi=180,
    )
    plt.close(figure)


def _save_factor_dashboard(metrics: pd.DataFrame) -> None:
    """Save success and settle-time comparisons across scenario factors."""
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
                success=("recovery_success_01", "mean"),
                settle_time=("settle_time_01", "median"),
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
            method_values = grouped[grouped["election_type"] == method]
            values = method_values.set_index(factor).reindex(categories)
            axes[0, column_index].plot(
                x,
                values["success"] * 100.0,
                marker="o",
                label=method,
            )
            axes[1, column_index].plot(
                x,
                values["settle_time"],
                marker="o",
                label=method,
            )
        axes[0, column_index].set_title(label)
        axes[0, column_index].set_ylim(0, 100)
        axes[0, column_index].set_ylabel("Success (%)")
        axes[1, column_index].set_ylabel("Median settle (s)")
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
        "Recovery response to scenario factors",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.925,
        "Each line is an election method. Compare methods within a column "
        "to isolate factor effects; empty points indicate no successful runs.",
        ha="center",
        wrap=True,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.89))
    figure.savefig(
        OUTPUT_DIRECTORY / "recovery_factor_dashboard.png",
        dpi=180,
    )
    plt.close(figure)


def _save_difficulty_plot(metrics: pd.DataFrame) -> None:
    """Save recovery profiles for each of the three difficulty time windows."""
    available_windows = [
        (score_column, label)
        for score_column, label in DIFFICULTY_WINDOWS
        if score_column in metrics
    ]
    if not available_windows:
        return
    figure, axes = plt.subplots(
        len(available_windows),
        2,
        figsize=(13, 5 * len(available_windows)),
        sharex="col",
    )
    if len(available_windows) == 1:
        axes = np.asarray([axes])

    for row, (score_column, label) in enumerate(available_windows):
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
                recovery_success=("recovery_success_01", "mean"),
                settle_time=("settle_time_01", "median"),
                difficulty_value=(score_column, "mean"),
            )
        )
        if grouped.empty:
            axes[row, 0].set_visible(False)
            axes[row, 1].set_visible(False)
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
            axes[row, 0].plot(
                x,
                values["recovery_success"] * 100.0,
                marker="o",
                linewidth=2,
                label=method,
            )
            axes[row, 1].plot(
                x,
                values["settle_time"],
                marker="o",
                linewidth=2,
                label=method,
            )
        axes[row, 0].set_title(f"{label} - Recovery success")
        axes[row, 0].set_ylabel("Loose success (%)")
        axes[row, 0].set_ylim(0, 100)
        axes[row, 1].set_title(f"{label} - Recovery time")
        axes[row, 1].set_ylabel("Median settle (s)")
        axes[row, 0].set_xticks(
            x,
            [str(band) for band in bands],
            rotation=25,
            ha="right",
        )
        axes[row, 1].set_xticks(
            x,
            [str(band) for band in bands],
            rotation=25,
            ha="right",
        )

    axes[0, 0].legend(title="Election method", ncol=2)
    for axis in axes:
        if isinstance(axis, np.ndarray):
            continue
        axis.grid(alpha=0.25)
        axis.set_axisbelow(True)
    for axis in axes.flat:
        axis.grid(alpha=0.25)
        axis.set_axisbelow(True)
    axes[-1, 0].set_xlabel("Trajectory difficulty band (easy to hard)")
    axes[-1, 1].set_xlabel("Trajectory difficulty band (easy to hard)")
    figure.suptitle(
        "Recovery performance as difficulty changes across time windows",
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
        OUTPUT_DIRECTORY / "recovery_by_method_and_difficulty.png",
        dpi=180,
    )
    plt.close(figure)

def main() -> None:
    """Create recovery CSV summaries and graphs."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    run_metrics, raw_drone_metrics = _load_metrics()
    run_metrics = _prepare_run_metrics(run_metrics)
    drone_metrics = _prepare_drone_metrics(raw_drone_metrics)
    summary = _method_summary(run_metrics, drone_metrics)
    condition_summary = _condition_summary(run_metrics, drone_metrics)

    run_metrics.to_csv(
        OUTPUT_DIRECTORY / "recovery_run_results.csv",
        index=False,
    )
    summary.to_csv(
        OUTPUT_DIRECTORY / "recovery_method_summary.csv",
        index=False,
    )
    condition_summary.to_csv(
        OUTPUT_DIRECTORY / "recovery_by_condition.csv",
        index=False,
    )
    difficulty_summaries = []
    for score_column, label in DIFFICULTY_WINDOWS:
        band_column = score_column.replace(
            "difficulty_score",
            "difficulty_band",
        )
        window_summary = condition_summary.loc[
            condition_summary["condition"] == band_column
        ].copy()
        if not window_summary.empty:
            window_summary.insert(1, "time_window", label)
            difficulty_summaries.append(window_summary)
    if difficulty_summaries:
        pd.concat(difficulty_summaries, ignore_index=True).to_csv(
            OUTPUT_DIRECTORY / "recovery_by_method_and_difficulty.csv",
            index=False,
        )
    _write_conclusion(summary, condition_summary)

    _save_method_dashboard(run_metrics, summary, drone_metrics)
    _save_factor_dashboard(run_metrics)
    _save_difficulty_plot(run_metrics)

    print(f"Wrote CSV files and graphs to {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()
