"""Deterministic unit tests for the worker concurrency forecast model."""

from __future__ import annotations

import pytest

from repo_ready.ops_tools_capacity_forecast_model import (
    DEFAULT_MAX_WORKERS,
    DEFAULT_WINDOW,
    LANES,
    CapacityForecast,
    forecast_capacity,
    forecast_lanes,
    median,
    render_forecast,
    rolling_peak,
)


class TestRollingPeak:
    def test_window_of_one_is_the_maximum_sample(self) -> None:
        assert rolling_peak([1.0, 4.0, 2.0], 1) == 4.0

    def test_window_average_over_consecutive_samples(self) -> None:
        assert rolling_peak([1.0, 2.0, 3.0, 0.0], 2) == 2.5

    def test_peak_can_be_the_first_window(self) -> None:
        assert rolling_peak([9.0, 9.0, 0.0, 0.0], 2) == 9.0

    def test_peak_can_be_the_last_window(self) -> None:
        assert rolling_peak([0.0, 0.0, 3.0, 5.0], 2) == 4.0

    def test_window_equal_to_length_is_the_overall_mean(self) -> None:
        assert rolling_peak([1.0, 2.0, 3.0], 3) == 2.0

    def test_single_sample(self) -> None:
        assert rolling_peak([2.5], 1) == 2.5

    def test_all_zero_samples(self) -> None:
        assert rolling_peak([0.0, 0.0, 0.0], 2) == 0.0

    def test_accepts_integers(self) -> None:
        assert rolling_peak([1, 3, 2], 2) == 2.5

    def test_is_deterministic(self) -> None:
        samples = [0.5, 1.5, 2.5, 1.0, 4.0]
        assert rolling_peak(samples, 3) == rolling_peak(list(samples), 3)

    def test_empty_samples_rejected(self) -> None:
        with pytest.raises(ValueError):
            rolling_peak([], 1)

    def test_window_larger_than_samples_rejected(self) -> None:
        with pytest.raises(ValueError):
            rolling_peak([1.0, 2.0], 3)

    def test_zero_window_rejected(self) -> None:
        with pytest.raises(ValueError):
            rolling_peak([1.0], 0)

    def test_non_integer_window_rejected(self) -> None:
        with pytest.raises(TypeError):
            rolling_peak([1.0], 1.5)  # type: ignore[arg-type]

    def test_boolean_window_rejected(self) -> None:
        with pytest.raises(TypeError):
            rolling_peak([1.0], True)  # type: ignore[arg-type]

    def test_negative_sample_rejected(self) -> None:
        with pytest.raises(ValueError):
            rolling_peak([1.0, -1.0], 1)

    def test_non_finite_sample_rejected(self) -> None:
        with pytest.raises(ValueError):
            rolling_peak([1.0, float("nan")], 1)

    def test_non_numeric_sample_rejected(self) -> None:
        with pytest.raises(TypeError):
            rolling_peak([1.0, "2"], 1)  # type: ignore[list-item]

    def test_string_input_rejected(self) -> None:
        with pytest.raises(TypeError):
            rolling_peak("123", 1)  # type: ignore[arg-type]


class TestMedian:
    def test_odd_count(self) -> None:
        assert median([3.0, 1.0, 2.0]) == 2.0

    def test_even_count_averages_middle_pair(self) -> None:
        assert median([4.0, 1.0, 3.0, 2.0]) == 2.5

    def test_single_value(self) -> None:
        assert median([7.0]) == 7.0

    def test_duplicates(self) -> None:
        assert median([2.0, 2.0, 2.0, 9.0]) == 2.0

    def test_robust_against_one_slow_job(self) -> None:
        assert median([1.0, 1.0, 1.0, 1.0, 100.0]) == 1.0

    def test_empty_rejected(self) -> None:
        with pytest.raises(ValueError):
            median([])

    def test_negative_rejected(self) -> None:
        with pytest.raises(ValueError):
            median([1.0, -2.0])

    def test_non_numeric_rejected(self) -> None:
        with pytest.raises(TypeError):
            median([1.0, None])  # type: ignore[list-item]


class TestForecastCapacity:
    def test_rounds_offered_load_up_to_whole_workers(self) -> None:
        # peak 2.0 jobs/min * median 3.0 min = 6.0 -> 6 workers
        forecast = forecast_capacity([2.0, 2.0, 2.0], [3.0, 3.0, 3.0])
        assert forecast.required_workers == 6
        assert forecast.offered_load == 6.0
        assert forecast.utilisation == 1.0
        assert forecast.capped is False

    def test_fractional_load_rounds_up(self) -> None:
        # peak 1.0 * median 2.5 = 2.5 -> 3 workers
        forecast = forecast_capacity([1.0, 1.0, 1.0], [2.0, 3.0])
        assert forecast.median_duration == 2.5
        assert forecast.required_workers == 3
        assert forecast.utilisation == pytest.approx(2.5 / 3.0)

    def test_uses_rolling_peak_not_overall_mean(self) -> None:
        # samples 0, 0, 4, 4, 0, 0 with window 2 -> peak 4.0
        forecast = forecast_capacity([0.0, 0.0, 4.0, 4.0, 0.0, 0.0], [1.0], window=2)
        assert forecast.peak_arrival_rate == 4.0
        assert forecast.required_workers == 4

    def test_uses_median_duration_not_mean(self) -> None:
        forecast = forecast_capacity([1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 60.0])
        assert forecast.median_duration == 1.0
        assert forecast.required_workers == 1

    def test_zero_arrivals_keep_one_worker(self) -> None:
        forecast = forecast_capacity([0.0, 0.0, 0.0], [5.0])
        assert forecast.required_workers == 1
        assert forecast.offered_load == 0.0
        assert forecast.utilisation == 0.0

    def test_zero_durations_keep_one_worker(self) -> None:
        forecast = forecast_capacity([3.0, 3.0, 3.0], [0.0, 0.0])
        assert forecast.required_workers == 1
        assert forecast.offered_load == 0.0

    def test_cap_marks_forecast_capped(self) -> None:
        forecast = forecast_capacity([10.0, 10.0, 10.0], [10.0], max_workers=8)
        assert forecast.required_workers == 8
        assert forecast.capped is True
        assert forecast.utilisation == pytest.approx(100.0 / 8.0)

    def test_exact_cap_is_not_capped(self) -> None:
        forecast = forecast_capacity([2.0, 2.0, 2.0], [4.0], max_workers=8)
        assert forecast.required_workers == 8
        assert forecast.capped is False

    def test_defaults_are_reported(self) -> None:
        forecast = forecast_capacity([1.0, 1.0, 1.0], [1.0])
        assert forecast.window == DEFAULT_WINDOW
        assert forecast.samples == 3
        assert forecast.lane == "public repo"
        assert DEFAULT_MAX_WORKERS >= 1

    def test_lane_terminology(self) -> None:
        for lane in LANES:
            assert forecast_capacity([1.0, 1.0, 1.0], [1.0], lane=lane).lane == lane
        assert LANES == ("public repo", "private repo", "Graded")

    def test_unknown_lane_rejected(self) -> None:
        with pytest.raises(ValueError):
            forecast_capacity([1.0], [1.0], lane="staging")

    def test_empty_arrivals_rejected(self) -> None:
        with pytest.raises(ValueError):
            forecast_capacity([], [1.0])

    def test_empty_durations_rejected(self) -> None:
        with pytest.raises(ValueError):
            forecast_capacity([1.0], [])

    def test_negative_arrival_rejected(self) -> None:
        with pytest.raises(ValueError):
            forecast_capacity([-1.0], [1.0])

    def test_negative_duration_rejected(self) -> None:
        with pytest.raises(ValueError):
            forecast_capacity([1.0], [-1.0])

    def test_non_integer_max_workers_rejected(self) -> None:
        with pytest.raises(TypeError):
            forecast_capacity([1.0], [1.0], max_workers=2.5)  # type: ignore[arg-type]

    def test_zero_max_workers_rejected(self) -> None:
        with pytest.raises(ValueError):
            forecast_capacity([1.0], [1.0], max_workers=0)

    def test_window_beyond_samples_rejected(self) -> None:
        with pytest.raises(ValueError):
            forecast_capacity([1.0, 1.0], [1.0], window=3)

    def test_is_deterministic(self) -> None:
        first = forecast_capacity([1.0, 2.0, 3.0], [2.0, 4.0], lane="Graded")
        second = forecast_capacity([1.0, 2.0, 3.0], [2.0, 4.0], lane="Graded")
        assert first == second
        assert first.to_dict() == second.to_dict()

    def test_to_dict_round_trip(self) -> None:
        forecast = forecast_capacity([1.0, 2.0, 3.0], [2.0, 4.0], lane="private repo")
        payload = forecast.to_dict()
        assert payload["lane"] == "private repo"
        assert payload["required_workers"] == forecast.required_workers
        assert payload["capped"] is False
        assert set(payload) == {
            "lane",
            "samples",
            "window",
            "peak_arrival_rate",
            "median_duration",
            "offered_load",
            "required_workers",
            "utilisation",
            "capped",
        }


class TestForecastLanes:
    def test_orders_by_lane_constant(self) -> None:
        rates = {
            "Graded": [1.0, 1.0, 1.0],
            "public repo": [2.0, 2.0, 2.0],
            "private repo": [3.0, 3.0, 3.0],
        }
        durations = {"Graded": [1.0], "public repo": [1.0], "private repo": [1.0]}
        forecasts = forecast_lanes(rates, durations)
        assert [f.lane for f in forecasts] == list(LANES)
        assert [f.required_workers for f in forecasts] == [2, 3, 1]

    def test_subset_of_lanes(self) -> None:
        forecasts = forecast_lanes({"Graded": [1.0]}, {"Graded": [2.0]}, window=1)
        assert len(forecasts) == 1
        assert forecasts[0].lane == "Graded"
        assert forecasts[0].required_workers == 2

    def test_mismatched_lanes_rejected(self) -> None:
        with pytest.raises(ValueError):
            forecast_lanes({"Graded": [1.0]}, {"public repo": [1.0]})

    def test_unknown_lane_rejected(self) -> None:
        with pytest.raises(ValueError):
            forecast_lanes({"staging": [1.0]}, {"staging": [1.0]})

    def test_non_mapping_rejected(self) -> None:
        with pytest.raises(TypeError):
            forecast_lanes([1.0], [1.0])  # type: ignore[arg-type]


class TestRenderForecast:
    def test_report_lists_each_lane_and_signs_team(self) -> None:
        forecasts = forecast_lanes(
            {"public repo": [1.0, 1.0, 1.0], "Graded": [2.0, 2.0, 2.0]},
            {"public repo": [1.0], "Graded": [1.0]},
        )
        text = render_forecast(forecasts)
        assert "public repo: peak 1.00 jobs/min" in text
        assert "Graded: peak 2.00 jobs/min" in text
        assert text.rstrip().endswith("-- The Ormas team")

    def test_capped_forecast_is_annotated(self) -> None:
        forecast = forecast_capacity([10.0, 10.0, 10.0], [10.0], max_workers=2)
        assert "(capped)" in render_forecast([forecast])

    def test_empty_report_still_signed(self) -> None:
        assert render_forecast([]).rstrip().endswith("-- The Ormas team")

    def test_non_forecast_rejected(self) -> None:
        with pytest.raises(TypeError):
            render_forecast([{"lane": "Graded"}])  # type: ignore[list-item]

    def test_forecast_is_frozen(self) -> None:
        forecast = forecast_capacity([1.0, 1.0, 1.0], [1.0])
        assert isinstance(forecast, CapacityForecast)
        with pytest.raises(Exception):
            forecast.required_workers = 5  # type: ignore[misc]
