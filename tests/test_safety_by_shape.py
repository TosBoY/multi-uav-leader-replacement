import pandas as pd
from matplotlib import image as mpl_image

from analysis.metrics_analysis import safety_by_shape


def test_shape_safety_rates_are_loaded_and_plotted(tmp_path, monkeypatch):
    shapes = (
        "arrow",
        "circle",
        "grid",
        "line_x",
        "line_y",
        "line_z",
        "sphere",
    )
    strategies = ("central", "closest", "minimum_travel", "smallest_id")
    rows = [
        {
            "condition": "shape",
            "election_type": strategy,
            "condition_value": shape,
            "safety_success_rate": row_index * 10 + column_index,
        }
        for row_index, strategy in enumerate(strategies)
        for column_index, shape in enumerate(shapes)
    ]
    input_path = tmp_path / "safety_by_condition.csv"
    output_path = tmp_path / "safety_by_shape.png"
    pd.DataFrame(rows).to_csv(input_path, index=False)
    monkeypatch.setattr(safety_by_shape, "INPUT_PATH", input_path)
    monkeypatch.setattr(safety_by_shape, "OUTPUT_DIRECTORY", tmp_path)
    monkeypatch.setattr(safety_by_shape, "OUTPUT_PATH", output_path)

    rates = safety_by_shape._load_shape_rates(input_path)
    assert rates.loc["central", "arrow"] == 0
    assert rates.loc["smallest_id", "sphere"] == 36

    safety_by_shape.main()
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    image = mpl_image.imread(output_path)
    assert image.shape[0] > image.shape[1]
