"""Plot safety success rates by formation shape."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "analysis"
    / "safety_performance"
    / "safety_by_condition.csv"
)
OUTPUT_DIRECTORY = PROJECT_ROOT / "results" / "analysis" / "safety_performance"
OUTPUT_PATH = OUTPUT_DIRECTORY / "safety_by_shape.png"


def _load_shape_rates(csv_path: Path) -> pd.DataFrame:
    """Return safety percentages with strategies as rows and shapes as columns."""
    data = pd.read_csv(csv_path)
    required_columns = {
        "condition",
        "condition_value",
        "election_type",
        "safety_success_rate",
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            f"{csv_path} is missing required columns: "
            f"{', '.join(sorted(missing_columns))}"
        )

    shape_data = data.loc[
        data["condition"].eq("shape"),
        ["election_type", "condition_value", "safety_success_rate"],
    ].copy()
    if shape_data.empty:
        raise ValueError(f"{csv_path} contains no shape condition rows.")
    shape_data["safety_success_rate"] = pd.to_numeric(
        shape_data["safety_success_rate"],
        errors="raise",
    )
    if shape_data.duplicated(["election_type", "condition_value"]).any():
        raise ValueError(
            f"{csv_path} contains duplicate strategy and shape rows."
        )

    rates = shape_data.pivot(
        index="election_type",
        columns="condition_value",
        values="safety_success_rate",
    )
    if len(rates.index) != 4 or len(rates.columns) != 7:
        raise ValueError(
            f"{csv_path} must contain four strategies and seven shapes."
        )
    if rates.isna().any().any():
        raise ValueError(
            f"{csv_path} must contain a safety percentage for every "
            "strategy and shape."
        )
    if ((rates < 0) | (rates > 100)).any().any():
        raise ValueError(f"{csv_path} contains percentages outside 0-100.")
    return rates.sort_index().reindex(sorted(rates.columns, key=str), axis=1)


def main() -> None:
    """Load shape-condition safety rates and save an annotated heatmap."""
    rates = _load_shape_rates(INPUT_PATH)
    strategies = rates.index.tolist()
    shapes = rates.columns.tolist()
    values = rates.to_numpy(dtype=float).T

    figure, axis = plt.subplots(figsize=(8, 10))
    image = axis.imshow(
        values,
        aspect="auto",
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
    )
    axis.set_xticks(
        np.arange(len(strategies)),
        strategies,
        rotation=25,
        ha="right",
        fontsize=15,
    )
    axis.set_yticks(
        np.arange(len(shapes)),
        [str(shape) for shape in shapes],
        fontsize=15,
    )
    axis.set_ylabel("Formation shape", fontsize=16)
    axis.set_title("Safety by formation shape", fontsize=22, fontweight="bold")

    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            axis.text(
                column,
                row,
                f"{value:.1f}%",
                ha="center",
                va="center",
                fontsize=14,
                color="white" if value < 25 or value >= 85 else "black",
            )

    colorbar = figure.colorbar(image, ax=axis, fraction=0.035, pad=0.04)
    colorbar.set_label("Safe runs (%)", fontsize=15)
    colorbar.ax.tick_params(labelsize=14)
    figure.tight_layout()
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=220)
    plt.close(figure)
    print(f"Wrote safety-by-shape heatmap to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
