import pandas as pd
from matplotlib import image as mpl_image

from analysis.metrics_analysis import effects_of_spread


def test_spread_rates_are_loaded_and_plotted(tmp_path, monkeypatch):
    recovery_rows = []
    safety_rows = []
    for strategy, recovery_values, safety_values in (
        ("central", [90, 70, 50], [40, 80, 90]),
        ("closest", [95, 85, 60], [60, 90, 85]),
    ):
        for spread, recovery_rate, safety_rate in zip(
            (1, 2, 3),
            recovery_values,
            safety_values,
        ):
            recovery_rows.append({
                "condition": "spread",
                "condition_value": spread,
                "election_type": strategy,
                "recovery_success_rate_01": recovery_rate,
            })
            safety_rows.append({
                "condition": "spread",
                "condition_value": spread,
                "election_type": strategy,
                "safety_success_rate": safety_rate,
            })

    recovery_path = tmp_path / "recovery_by_condition.csv"
    safety_path = tmp_path / "safety_by_condition.csv"
    pd.DataFrame(recovery_rows).to_csv(recovery_path, index=False)
    pd.DataFrame(safety_rows).to_csv(safety_path, index=False)
    output_path = tmp_path / "spread" / "effects_of_spread.png"
    monkeypatch.setattr(effects_of_spread, "RECOVERY_CSV_PATH", recovery_path)
    monkeypatch.setattr(effects_of_spread, "SAFETY_CSV_PATH", safety_path)
    monkeypatch.setattr(
        effects_of_spread,
        "OUTPUT_DIRECTORY",
        output_path.parent,
    )
    monkeypatch.setattr(effects_of_spread, "OUTPUT_PATH", output_path)

    recovery_rates = effects_of_spread._load_spread_rates(
        recovery_path,
        "recovery_success_rate_01",
    )
    assert recovery_rates.loc[1.0, "central"] == 90
    assert recovery_rates.loc[3.0, "closest"] == 60

    effects_of_spread.main()
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    image = mpl_image.imread(output_path)
    aspect_ratio = image.shape[0] / image.shape[1]
    assert 1.4 < aspect_ratio < 1.43
