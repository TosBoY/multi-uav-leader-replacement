"""Shared data loading helpers for metrics-based analysis scripts."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

try:
    from experiments.setup.common import PROJECT_ROOT, connect_database
except ModuleNotFoundError:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(PROJECT_ROOT))
    from experiments.setup.common import PROJECT_ROOT, connect_database


DIFFICULTY_COLUMNS = [
    "path_length_m",
    "mean_speed_m_s",
    "p95_turn_rate_rad_s",
    "p95_acceleration_m_s2",
    "p95_jerk_m_s3",
    "vertical_range_m",
    "difficulty_score",
]


def load_run_metrics(columns: list[str]) -> pd.DataFrame:
    """Load selected run metrics with post-failure difficulty values."""
    run_columns = ", ".join(f"m.{column}" for column in columns)
    difficulty_columns = ", ".join(
        f"d.{column}" for column in DIFFICULTY_COLUMNS
    )
    with connect_database() as connection:
        metrics = connection.execute(
            f"""
            WITH difficulty AS (
                SELECT
                    path_id,
                    fail_time,
                    {", ".join(DIFFICULTY_COLUMNS)}
                FROM analysis.trajectory_difficulty
                WHERE window_name = 'post_fail_3s'
            )
            SELECT
                {run_columns},
                {difficulty_columns}
            FROM analysis.failed_runs_metrics AS m
            LEFT JOIN difficulty AS d
                ON d.path_id = m.path_id
                AND d.fail_time = m.fail_time
            ORDER BY m.run_id
            """
        ).df()
    if metrics.empty:
        raise ValueError(
            "analysis.failed_runs_metrics contains no rows. "
            "Run metrics_calculate.py first."
        )
    return metrics


def load_run_metrics_by_difficulty_window(columns: list[str]) -> pd.DataFrame:
    """Load run metrics with separate difficulty scores for all three windows."""
    run_columns = ", ".join(f"m.{column}" for column in columns)
    with connect_database() as connection:
        metrics = connection.execute(
            f"""
            WITH difficulty AS (
                SELECT
                    path_id,
                    fail_time,
                    window_name,
                    difficulty_score
                FROM analysis.trajectory_difficulty
            )
            SELECT
                {run_columns},
                pre.difficulty_score AS difficulty_score_pre_fail_1s,
                post1.difficulty_score AS difficulty_score_post_fail_1s,
                post3.difficulty_score AS difficulty_score_post_fail_3s
            FROM analysis.failed_runs_metrics AS m
            LEFT JOIN difficulty AS pre
                ON pre.path_id = m.path_id
                AND pre.fail_time = m.fail_time
                AND pre.window_name = 'pre_fail_1s'
            LEFT JOIN difficulty AS post1
                ON post1.path_id = m.path_id
                AND post1.fail_time = m.fail_time
                AND post1.window_name = 'post_fail_1s'
            LEFT JOIN difficulty AS post3
                ON post3.path_id = m.path_id
                AND post3.fail_time = m.fail_time
                AND post3.window_name = 'post_fail_3s'
            ORDER BY m.run_id
            """
        ).df()
    if metrics.empty:
        raise ValueError(
            "analysis.failed_runs_metrics contains no rows. "
            "Run metrics_calculate.py first."
        )
    if "difficulty_score_post_fail_3s" in metrics:
        metrics["difficulty_score"] = metrics[
            "difficulty_score_post_fail_3s"
        ]
    return metrics


def load_drone_metrics(columns: list[str]) -> pd.DataFrame:
    """Load selected per-drone metrics from the analysis schema."""
    with connect_database() as connection:
        return connection.execute(
            f"""
            SELECT {", ".join(columns)}
            FROM analysis.fail_runs_drone_metrics
            ORDER BY run_id
            """
        ).df()


def summarize_by_conditions(
    metrics: pd.DataFrame,
    aggregations: dict[str, tuple[str, Any]],
) -> pd.DataFrame:
    """Summarize metrics by method and each supported scenario condition."""
    conditions = [
        "shape",
        "plane",
        "spread",
        "number_of_drone",
        "difficulty_score",
    ]
    summaries = []
    for condition in conditions:
        summary = (
            metrics.groupby(
                ["election_type", condition],
                as_index=False,
                dropna=False,
            )
            .agg(**aggregations)
            .rename(columns={condition: "condition_value"})
        )
        summary.insert(0, "condition", condition)
        summaries.append(summary)
    return pd.concat(summaries, ignore_index=True)


def save_faceted_difficulty_scatter(
    metrics: pd.DataFrame,
    y_column: str,
    output_directory: Path,
    filename: str,
    title: str,
    description: str,
    ylabel: str,
    *,
    y_jitter: float = 0.0,
    y_limits: tuple[float, float] | None = None,
) -> None:
    """Plot raw run-level observations in one panel per election method."""
    valid = metrics.dropna(
        subset=["difficulty_score", y_column, "election_type"],
    ).copy()
    if valid.empty:
        return

    methods = sorted(valid["election_type"].unique())
    column_count = min(2, len(methods))
    row_count = (len(methods) + column_count - 1) // column_count
    figure, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(12, 5 * row_count),
        squeeze=False,
        sharex=True,
        sharey=True,
    )

    for index, method in enumerate(methods):
        axis = axes.flat[index]
        group = valid[valid["election_type"] == method]
        x = group["difficulty_score"].to_numpy(dtype=float)
        y = group[y_column].to_numpy(dtype=float)

        if y_jitter:
            y_plot = y + np.linspace(
                -y_jitter,
                y_jitter,
                num=len(y),
            )
        else:
            y_plot = y

        axis.scatter(
            x,
            y_plot,
            s=38,
            alpha=0.72,
            edgecolors="white",
            linewidths=0.35,
            color=f"C{index}",
        )

        if len(np.unique(x)) > 1:
            coefficients = np.polyfit(x, y, 1)
            trend_x = np.linspace(x.min(), x.max(), 150)
            trend_y = np.polyval(coefficients, trend_x)
            axis.plot(
                trend_x,
                trend_y,
                color="#222222",
                linewidth=2,
                alpha=0.9,
            )
        if len(np.unique(x)) > 1:
            residual = y - np.polyval(coefficients, x)
            residual_sum = float(np.sum((y - y.mean()) ** 2))
            r_squared = (
                1.0 - float(np.sum(residual ** 2)) / residual_sum
                if residual_sum > 0
                else 1.0
            )
            axis.text(
                0.03,
                0.97,
                f"n={len(group)}  R²={r_squared:.3f}",
                transform=axis.transAxes,
                va="top",
                fontsize=9,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.8},
            )
        else:
            axis.text(
                0.03,
                0.97,
                f"n={len(group)}",
                transform=axis.transAxes,
                va="top",
                fontsize=9,
            )

        axis.set_title(method)
        axis.set_xlabel("Trajectory difficulty score")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.set_axisbelow(True)
        if y_limits is not None:
            axis.set_ylim(*y_limits)

    for index in range(len(methods), row_count * column_count):
        axes.flat[index].axis("off")

    figure.suptitle(title, fontsize=14, fontweight="bold")
    figure.text(0.5, 0.925, description, ha="center", wrap=True)
    output_directory.mkdir(parents=True, exist_ok=True)
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(output_directory / filename, dpi=180)
    plt.close(figure)
