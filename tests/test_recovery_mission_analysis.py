import pandas as pd

from analysis.metrics_analysis.robustness_analysis import (
    DIFFICULTY_BAND_COUNT,
    _condition_summary as _robustness_condition_summary,
    _difficulty_bands,
    _prepare_metrics,
)

from analysis.metrics_analysis.safety_performance_analysis import (
    DIFFICULTY_BAND_COUNT,
    _condition_summary as _safety_condition_summary,
    _difficulty_bands as _safety_difficulty_bands,
    _prepare_metrics as _prepare_safety_metrics,
)

from analysis.metrics_analysis.trajectory_deviation_analysis import (
    DIFFICULTY_BAND_COUNT,
    _condition_summary as _deviation_condition_summary,
    _difficulty_bands as _deviation_difficulty_bands,
    _prepare_run_metrics as _prepare_deviation_metrics,
)

from analysis.metrics_analysis.mission_success_analysis import (
    SAFETY_DISTANCE_M,
    T_MAX_S,
    add_mission_success_columns,
    classify_mission_tier,
    rank_mission_runs,
    _condition_summary as _mission_condition_summary,
    _method_summary,
    _save_tier_distribution_by_tier,
)


def base_row(**overrides):
    row = {
        "run_id": 1,
        "number_of_drone": 5,
        "min_separation": SAFETY_DISTANCE_M,
        "n_matched_01": 4,
        "n_never_matched_01": 0,
        "n_unstable_01": 0,
        "time_to_match_max_01": 3.0,
        "settle_time_01": 3.0,
        "n_matched_002": 4,
        "n_never_matched_002": 0,
        "n_unstable_002": 0,
        "time_to_match_max_002": 3.5,
        "settle_time_002": 3.5,
        "error_integral_sum": 10.0,
    }
    row.update(overrides)
    return row


def test_unsafe_takes_priority_over_full_recovery():
    assert classify_mission_tier(
        base_row(min_separation=SAFETY_DISTANCE_M - 0.01)
    ) == 0


def test_missing_separation_is_unsafe():
    assert classify_mission_tier(base_row(min_separation=None)) == 0


def test_no_recovery_when_no_drone_matches_by_deadline():
    assert classify_mission_tier(
        base_row(
            n_matched_01=0,
            n_never_matched_01=4,
            time_to_match_max_01=None,
        )
    ) == 1


def test_partial_recovery_for_mixed_drone_statuses():
    assert classify_mission_tier(
        base_row(n_matched_01=3, n_never_matched_01=1)
    ) == 2


def test_late_recovery_is_not_full():
    assert classify_mission_tier(
        base_row(time_to_match_max_01=T_MAX_S + 0.1)
    ) == 1


def test_full_coarse_and_full_fine_tiers():
    assert classify_mission_tier(base_row()) == 4
    assert classify_mission_tier(
        base_row(n_matched_002=3, n_never_matched_002=1)
    ) == 3


def test_ranking_is_tier_first_then_settle_then_integral():
    frame = pd.DataFrame([
        base_row(run_id=1, mission_tier=None, settle_time_01=3.0,
                  settle_time_002=3.5, error_integral_sum=20.0),
        base_row(run_id=2, settle_time_01=2.0,
                  settle_time_002=2.5, error_integral_sum=30.0),
        base_row(run_id=3, n_matched_01=3, n_never_matched_01=1,
                  settle_time_01=1.0, settle_time_002=None,
                  error_integral_sum=5.0),
        base_row(run_id=4, min_separation=0.1,
                  settle_time_01=0.5, settle_time_002=0.5,
                  error_integral_sum=1.0),
    ])
    ranked = rank_mission_runs(frame)
    assert ranked["mission_tier"].tolist() == [4, 4, 2, 0]
    assert ranked["run_id"].tolist() == [2, 1, 3, 4]

    classified = add_mission_success_columns(frame)
    assert classified["mission_tier_name"].tolist() == [
        "Full, fine",
        "Full, fine",
        "Partial recovery",
        "Unsafe",
    ]


def test_condition_summary_includes_supported_scenario_dimensions():
    frame = pd.DataFrame([
        base_row(
            run_id=1,
            shape="arrow",
            spread=1.0,
            number_of_drone=5,
            election_type="closest",
            difficulty_score=0.2,
        ),
        base_row(
            run_id=2,
            shape="line",
            spread=2.0,
            number_of_drone=8,
            election_type="random",
            difficulty_score=0.8,
            n_matched_01=3,
            n_never_matched_01=1,
        ),
    ])
    frame = add_mission_success_columns(frame)
    summary = _mission_condition_summary(frame)

    conditions = set(summary["condition"])
    assert conditions == {
        "shape",
        "plane",
        "spread",
        "number_of_drone",
        "difficulty_score",
    }


def test_method_summary_contains_only_tier_rates():
    frame = pd.DataFrame([
        base_row(run_id=1, election_type="closest", mission_tier=4),
        base_row(run_id=2, election_type="closest", mission_tier=3),
        base_row(run_id=3, election_type="closest", mission_tier=1),
        base_row(run_id=4, election_type="random", mission_tier=2),
    ])
    summary = _method_summary(frame)
    closest = summary.set_index("election_type").loc["closest"]
    random = summary.set_index("election_type").loc["random"]
    assert abs(float(closest["tier_4_rate"] + closest["tier_3_rate"] + closest["tier_2_rate"] + closest["tier_1_rate"] + closest["tier_0_rate"]) - 100.0) < 1e-9
    assert abs(float(closest["tier_4_rate"]) - 100.0 / 3.0) < 1e-9
    assert random["tier_2_rate"] == 100.0
    assert not any(
        "settle" in column or "error_integral" in column
        for column in summary.columns
    )


def test_per_tier_method_plots_are_created(tmp_path, monkeypatch):
    import analysis.metrics_analysis.mission_success_analysis as mission_module

    frame = pd.DataFrame([
        base_row(run_id=1, election_type="closest", mission_tier=tier)
        for tier in range(5)
    ])
    monkeypatch.setattr(mission_module, "OUTPUT_DIRECTORY", tmp_path)
    mission_module._save_tier_distribution_by_tier(frame)

    for tier in range(5):
        plot_path = tmp_path / f"mission_tier_{tier}_by_method.png"
        assert plot_path.exists()
        assert plot_path.stat().st_size > 0


def test_method_dashboard_is_created_without_tight_heatmap(tmp_path, monkeypatch):
    import analysis.metrics_analysis.mission_success_analysis as mission_module

    frame = pd.DataFrame([
        base_row(run_id=run_id, election_type=method, mission_tier=tier)
        for run_id, (method, tier) in enumerate([
            ("central", 0),
            ("closest", 2),
            ("smallest_id", 4),
        ], start=1)
    ])
    summary = mission_module._method_summary(frame)
    monkeypatch.setattr(mission_module, "OUTPUT_DIRECTORY", tmp_path)
    mission_module._save_method_dashboard(frame, summary)

    plot_path = tmp_path / "mission_success_method_dashboard.png"
    assert plot_path.exists()
    assert plot_path.stat().st_size > 0


def test_vertical_method_dashboard_is_tall_and_created(tmp_path, monkeypatch):
    from matplotlib import image as mpl_image

    import analysis.metrics_analysis.missio_success_analysis_extra as extra_module

    frame = pd.DataFrame([
        base_row(run_id=run_id, election_type=method, mission_tier=tier)
        for run_id, (method, tier) in enumerate([
            ("central", 0),
            ("closest", 2),
            ("smallest_id", 4),
        ], start=1)
    ])
    summary = _method_summary(frame)
    monkeypatch.setattr(extra_module, "OUTPUT_DIRECTORY", tmp_path)
    monkeypatch.setattr(
        extra_module,
        "OUTPUT_PATH",
        tmp_path / "mission_success_method_dashboard_vertical.png",
    )
    extra_module._save_method_dashboard(frame, summary)

    image = mpl_image.imread(extra_module.OUTPUT_PATH)
    assert extra_module.OUTPUT_PATH.exists()
    assert image.shape[0] > image.shape[1]


def test_factor_profiles_are_created(tmp_path, monkeypatch):
    import analysis.metrics_analysis.mission_success_analysis as mission_module

    frame = pd.DataFrame([
        base_row(
            run_id=run_id,
            election_type=method,
            shape=shape,
            spread=spread,
            number_of_drone=swarm,
            plane=plane,
            difficulty_score=difficulty,
            mission_tier=tier,
        )
        for run_id, (method, shape, spread, swarm, plane, difficulty, tier) in enumerate([
            ("closest", "arrow", 1.0, 5, "xy", 0.2, 4),
            ("smallest_id", "circle", 2.0, 8, "yz", 0.8, 0),
        ], start=1)
    ])
    monkeypatch.setattr(mission_module, "OUTPUT_DIRECTORY", tmp_path)
    mission_module._save_all_tier_factor_profiles(frame)

    for suffix in (
        "formation_shape",
        "formation_spread",
        "swarm_size",
        "trajectory_plane",
        "trajectory_difficulty",
    ):
        plot_path = tmp_path / f"mission_success_by_{suffix}.png"
        assert plot_path.exists()
        assert plot_path.stat().st_size > 0


def test_compact_condition_overview_is_created(tmp_path, monkeypatch):
    import analysis.metrics_analysis.mission_success_analysis as mission_module

    frame = pd.DataFrame([
        base_row(
            run_id=run_id,
            election_type=method,
            shape=shape,
            spread=spread,
            number_of_drone=swarm,
            plane=plane,
            difficulty_score=difficulty,
        )
        for run_id, (method, shape, spread, swarm, plane, difficulty) in enumerate([
            ("closest", "arrow", 1.0, 5, "xy", 0.2),
            ("smallest_id", "circle", 2.0, 8, "yz", 0.8),
        ], start=1)
    ])
    frame = add_mission_success_columns(frame)
    monkeypatch.setattr(mission_module, "OUTPUT_DIRECTORY", tmp_path)
    mission_module._save_compact_condition_overview(frame)

    plot_path = tmp_path / "mission_success_condition_overview.png"
    assert plot_path.exists()
    assert plot_path.stat().st_size > 0


def test_robustness_difficulty_bands_are_fixed_width_and_limited():
    values = pd.Series([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    bands = _difficulty_bands(values)

    assert bands.notna().all()
    assert bands.nunique() <= DIFFICULTY_BAND_COUNT
    assert bands.nunique() > 4


def test_robustness_condition_summary_covers_requested_factors():
    frame = pd.DataFrame([
        {
            "run_id": run_id,
            "number_of_drone": swarm,
            "shape": shape,
            "spread": spread,
            "plane": plane,
            "election_type": method,
            "difficulty_score": difficulty,
            "settle_time_01": 1.5,
            "n_matched_01": swarm - 1,
            "n_never_matched_01": 0,
            "n_unstable_01": 0,
            "mean_error": 0.2,
            "peak_error": 0.5,
            "min_separation": 1.0,
            "n_close_steps": 0,
        }
        for run_id, (method, shape, spread, swarm, plane, difficulty) in enumerate([
            ("closest", "arrow", 1.0, 5, "xy", 0.2),
            ("smallest_id", "circle", 2.0, 8, "yz", 0.8),
        ], start=1)
    ])
    frame = _prepare_metrics(frame)
    summary = _robustness_condition_summary(frame)

    assert set(summary["condition"]) == {
        "shape",
        "spread",
        "plane",
        "number_of_drone",
        "difficulty_band_pre_fail_1s",
        "difficulty_band_post_fail_1s",
        "difficulty_band_post_fail_3s",
    }
    assert not summary.empty
    assert {
        "recovery_success_rate",
        "mean_error",
        "mean_min_separation",
        "mean_close_steps",
        "safety_success_rate",
    }.issubset(summary.columns)


def test_robustness_method_difficulty_plot_is_created(tmp_path, monkeypatch):
    import analysis.metrics_analysis.robustness_analysis as robustness_module

    frame = pd.DataFrame([
        {
            "run_id": run_id,
            "number_of_drone": 5,
            "election_type": method,
            "difficulty_score": difficulty,
            "shape": "circle",
            "spread": 1.0,
            "plane": "xy",
            "settle_time_01": 1.5,
            "n_matched_01": 4,
            "n_never_matched_01": 0,
            "n_unstable_01": 0,
            "mean_error": 0.2,
            "peak_error": 0.5,
            "min_separation": 1.0,
            "n_close_steps": close_steps,
        }
        for run_id, (method, difficulty, close_steps) in enumerate([
            ("closest", 0.2, 0),
            ("smallest_id", 0.8, 2),
        ], start=1)
    ])
    frame = _prepare_metrics(frame)
    monkeypatch.setattr(robustness_module, "OUTPUT_DIRECTORY", tmp_path)
    robustness_module._save_method_difficulty_plot(frame)

    plot_path = tmp_path / "robustness_by_method_and_difficulty.png"
    assert plot_path.exists()
    assert plot_path.stat().st_size > 0


def test_safety_difficulty_bands_are_fixed_width():
    values = pd.Series([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    bands = _safety_difficulty_bands(values)

    assert bands.notna().all()
    assert bands.nunique() <= DIFFICULTY_BAND_COUNT
    assert bands.nunique() > 4


def test_safety_condition_summary_covers_requested_factors():
    frame = pd.DataFrame([
        {
            "run_id": run_id,
            "number_of_drone": swarm,
            "shape": shape,
            "spread": spread,
            "plane": plane,
            "election_type": method,
            "difficulty_score": difficulty,
            "min_separation": 0.7,
            "baseline_min_separation": 1.0,
            "min_separation_time": 2.0,
            "n_close_steps": close_steps,
        }
        for run_id, (method, shape, spread, swarm, plane, difficulty, close_steps) in enumerate([
            ("closest", "arrow", 1.0, 5, "xy", 0.2, 0),
            ("smallest_id", "circle", 2.0, 8, "yz", 0.8, 2),
        ], start=1)
    ])
    frame = _prepare_safety_metrics(frame)
    summary = _safety_condition_summary(frame)

    assert set(summary["condition"]) == {
        "shape",
        "spread",
        "plane",
        "number_of_drone",
        "difficulty_band_pre_fail_1s",
        "difficulty_band_post_fail_1s",
        "difficulty_band_post_fail_3s",
    }
    assert {
        "safety_success_rate",
        "threshold_success_rate",
        "mean_min_separation",
        "p05_min_separation",
        "mean_close_steps",
    }.issubset(summary.columns)


def test_safety_complex_difficulty_and_factor_plots_are_created(
    tmp_path,
    monkeypatch,
):
    import analysis.metrics_analysis.safety_performance_analysis as safety_module

    frame = pd.DataFrame([
        {
            "run_id": run_id,
            "number_of_drone": swarm,
            "shape": shape,
            "spread": spread,
            "plane": plane,
            "election_type": method,
            "difficulty_score": difficulty,
            "min_separation": separation,
            "baseline_min_separation": 1.0,
            "min_separation_time": 2.0,
            "n_close_steps": close_steps,
        }
        for run_id, (
            method,
            shape,
            spread,
            swarm,
            plane,
            difficulty,
            separation,
            close_steps,
        ) in enumerate([
            ("closest", "arrow", 1.0, 5, "xy", 0.2, 0.7, 0),
            ("smallest_id", "circle", 2.0, 8, "yz", 0.8, 0.9, 2),
        ], start=1)
    ])
    frame = _prepare_safety_metrics(frame)
    monkeypatch.setattr(safety_module, "OUTPUT_DIRECTORY", tmp_path)
    safety_module._save_difficulty_plot(frame)
    safety_module._save_factor_heatmap(frame)

    for filename in (
        "safety_by_method_and_difficulty.png",
        "safety_factor_heatmap.png",
    ):
        plot_path = tmp_path / filename
        assert plot_path.exists()
        assert plot_path.stat().st_size > 0


def test_deviation_difficulty_bands_are_fixed_width():
    values = pd.Series([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    bands = _deviation_difficulty_bands(values)

    assert bands.notna().all()
    assert bands.nunique() <= DIFFICULTY_BAND_COUNT
    assert bands.nunique() > 4


def test_deviation_condition_summary_covers_requested_factors():
    frame = pd.DataFrame([
        {
            "run_id": run_id,
            "number_of_drone": swarm,
            "shape": shape,
            "spread": spread,
            "plane": plane,
            "election_type": method,
            "difficulty_score": difficulty,
            "mean_error": mean_error,
            "peak_error": peak_error,
            "error_integral_sum": 10.0,
            "final_error_max": 2.0,
            "mean_drone_rms_error": 0.5,
        }
        for run_id, (
            method,
            shape,
            spread,
            swarm,
            plane,
            difficulty,
            mean_error,
            peak_error,
        ) in enumerate([
            ("closest", "arrow", 1.0, 5, "xy", 0.2, 0.3, 1.0),
            ("smallest_id", "circle", 2.0, 8, "yz", 0.8, 0.2, 0.8),
        ], start=1)
    ])
    frame = _prepare_deviation_metrics(frame)
    summary = _deviation_condition_summary(frame)

    assert set(summary["condition"]) == {
        "shape",
        "spread",
        "plane",
        "number_of_drone",
        "difficulty_band_pre_fail_1s",
        "difficulty_band_post_fail_1s",
        "difficulty_band_post_fail_3s",
    }
    assert {
        "mean_error",
        "median_error",
        "p95_error",
        "mean_peak_error",
        "p95_peak_error",
    }.issubset(summary.columns)


def test_deviation_complex_plots_are_created(tmp_path, monkeypatch):
    import analysis.metrics_analysis.trajectory_deviation_analysis as deviation_module

    frame = pd.DataFrame([
        {
            "run_id": run_id,
            "number_of_drone": swarm,
            "shape": shape,
            "spread": spread,
            "plane": plane,
            "election_type": method,
            "difficulty_score": difficulty,
            "mean_error": mean_error,
            "peak_error": peak_error,
        }
        for run_id, (
            method,
            shape,
            spread,
            swarm,
            plane,
            difficulty,
            mean_error,
            peak_error,
        ) in enumerate([
            ("closest", "arrow", 1.0, 5, "xy", 0.2, 0.3, 1.0),
            ("smallest_id", "circle", 2.0, 8, "yz", 0.8, 0.2, 0.8),
        ], start=1)
    ])
    frame = _prepare_deviation_metrics(frame)
    monkeypatch.setattr(deviation_module, "OUTPUT_DIRECTORY", tmp_path)
    deviation_module._save_difficulty_plot(frame)
    deviation_module._save_factor_heatmap(frame)

    for filename in (
        "deviation_by_method_and_difficulty.png",
        "trajectory_deviation_factor_heatmap.png",
    ):
        plot_path = tmp_path / filename
        assert plot_path.exists()
        assert plot_path.stat().st_size > 0
