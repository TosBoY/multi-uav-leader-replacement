"""Plot loose recovery and safe-run rates against formation spread."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RECOVERY_CSV_PATH = (
    PROJECT_ROOT
    / "results"
    / "analysis"
    / "recovery_performance"
    / "recovery_by_condition.csv"
)
SAFETY_CSV_PATH = (
    PROJECT_ROOT
    / "results"
    / "analysis"
    / "safety_performance"
    / "safety_by_condition.csv"
)
OUTPUT_DIRECTORY = PROJECT_ROOT / "results" / "analysis" / "spread"
OUTPUT_PATH = OUTPUT_DIRECTORY / "effects_of_spread.png"
SPREAD_VALUES = (1.0, 2.0, 3.0)


def _load_spread_rates(csv_path: Path, rate_column: str) -> pd.DataFrame:
    """Return one rate column per strategy at spreads 1, 2, and 3 m."""
    data = pd.read_csv(csv_path)
    required_columns = {
        "condition",
        "condition_value",
        "election_type",
        rate_column,
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            f"{csv_path} is missing required columns: "
            f"{', '.join(sorted(missing_columns))}"
        )

    spread_data = data.loc[
        data["condition"].eq("spread"),
        ["condition_value", "election_type", rate_column],
    ].copy()
    if spread_data.empty:
        raise ValueError(f"{csv_path} contains no spread condition rows.")

    spread_data["condition_value"] = pd.to_numeric(
        spread_data["condition_value"],
        errors="raise",
    )
    spread_data[rate_column] = pd.to_numeric(
        spread_data[rate_column],
        errors="raise",
    )
    spread_data = spread_data.loc[
        spread_data["condition_value"].isin(SPREAD_VALUES)
    ]
    if spread_data.duplicated(["condition_value", "election_type"]).any():
        raise ValueError(
            f"{csv_path} contains duplicate strategy and spread rows."
        )

    rates = spread_data.pivot(
        index="condition_value",
        columns="election_type",
        values=rate_column,
    )
    missing_spreads = set(SPREAD_VALUES).difference(rates.index)
    if missing_spreads or rates.isna().any().any():
        raise ValueError(
            f"{csv_path} must contain a rate for every strategy at spreads "
            "1, 2, and 3 m."
        )
    return rates.reindex(SPREAD_VALUES)


def main() -> None:
    """Load condition summaries and save the two-panel spread comparison."""
    recovery_rates = _load_spread_rates(
        RECOVERY_CSV_PATH,
        "recovery_success_rate_01",
    )
    safety_rates = _load_spread_rates(
        SAFETY_CSV_PATH,
        "safety_success_rate",
    )
    if set(recovery_rates.columns) != set(safety_rates.columns):
        raise ValueError(
            "Recovery and safety summaries contain different strategies."
        )

    strategies = sorted(recovery_rates.columns)
    figure, axes = plt.subplots(2, 1, figsize=(5.83, 8.27), sharex=True)
    for strategy in strategies:
        axes[0].plot(
            SPREAD_VALUES,
            recovery_rates[strategy],
            marker="o",
            linewidth=2.2,
            markersize=5.5,
            label=strategy,
        )
        axes[1].plot(
            SPREAD_VALUES,
            safety_rates[strategy],
            marker="o",
            linewidth=2.2,
            markersize=5.5,
            label=strategy,
        )

    axes[0].set_title("Loose recovery rate", fontsize=16, pad=8)
    axes[1].set_title("Safe-run rate", fontsize=16, pad=8)
    for axis in axes:
        axis.set_ylabel("Runs (%)", fontsize=13)
        axis.set_ylim(0, 100)
        axis.set_xticks(SPREAD_VALUES)
        axis.tick_params(axis="both", labelsize=12)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    axes[1].set_xlabel("Spread (m)", fontsize=13)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.suptitle(
        "Effects of formation spread",
        fontsize=21,
        fontweight="bold",
        y=0.99,
    )
    figure.legend(
        handles,
        labels,
        title="Strategy",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=2,
        fontsize=12,
        title_fontsize=13,
        frameon=False,
    )
    figure.subplots_adjust(
        left=0.18,
        right=0.82,
        bottom=0.09,
        top=0.76,
        hspace=0.36,
    )
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=300)
    plt.close(figure)
    print(f"Wrote spread comparison to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
