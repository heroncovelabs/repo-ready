import dataclasses
import json
import math
import unittest

from repo_ready.ops_tools_rate_anomaly_detector import (
    DROP,
    SPIKE,
    RateAnomalyReport,
    detect_rate_anomalies,
)

# Median 100, MAD 2.
NOISY = [98, 102, 100, 96, 104, 100, 98, 102]


def flagged(report: RateAnomalyReport) -> list[tuple[int, str]]:
    return [(a.index, a.direction) for a in report.anomalies]


class TestDetection(unittest.TestCase):
    def test_spike_is_flagged_with_baseline_and_score(self) -> None:
        report = detect_rate_anomalies(NOISY + [200])
        self.assertEqual(flagged(report), [(8, SPIKE)])
        anomaly = report.anomalies[0]
        self.assertEqual((anomaly.value, anomaly.median, anomaly.mad), (200.0, 100.0, 2.0))
        self.assertAlmostEqual(anomaly.score, 100 / (1.4826 * 2))

    def test_drop_is_flagged_with_negative_score(self) -> None:
        report = detect_rate_anomalies(NOISY + [0])
        self.assertEqual(flagged(report), [(8, DROP)])
        self.assertAlmostEqual(report.anomalies[0].score, -100 / (1.4826 * 2))

    def test_normal_noise_is_not_flagged(self) -> None:
        report = detect_rate_anomalies(NOISY * 4)
        self.assertEqual(report.anomalies, ())
        self.assertEqual((report.point_count, report.evaluated_count), (32, 27))

    def test_score_equal_to_threshold_is_not_flagged(self) -> None:
        series = NOISY + [110]
        score = 10 / (1.4826 * 2)
        self.assertEqual(detect_rate_anomalies(series, threshold=score).anomalies, ())
        lower = math.nextafter(score, 0)
        self.assertEqual(flagged(detect_rate_anomalies(series, threshold=lower)), [(8, SPIKE)])

    def test_earlier_spike_does_not_mask_a_later_one(self) -> None:
        report = detect_rate_anomalies(NOISY + [500, 100, 98, 500])
        self.assertEqual(flagged(report), [(8, SPIKE), (11, SPIKE)])

    def test_level_shift_becomes_the_new_baseline(self) -> None:
        series = [10] * 6 + [50] * 8
        report = detect_rate_anomalies(series, window=6)
        # Only the onset is reported; later points match the adapted baseline.
        self.assertEqual(flagged(report), [(6, SPIKE), (7, SPIKE)])

    def test_only_the_window_forms_the_baseline(self) -> None:
        series = [1000] * 10 + [9, 11, 10, 9, 11] + [100]
        report = detect_rate_anomalies(series, window=5)
        self.assertEqual(report.anomalies[-1].index, 15)
        self.assertEqual(report.anomalies[-1].median, 10.0)

    def test_later_points_do_not_change_earlier_results(self) -> None:
        short = detect_rate_anomalies(NOISY + [200])
        longer = detect_rate_anomalies(NOISY + [200, 0, 900, 3])
        self.assertEqual(longer.anomalies[0], short.anomalies[0])


class TestFlatBaselines(unittest.TestCase):
    def test_flat_series_has_no_anomalies(self) -> None:
        self.assertEqual(detect_rate_anomalies([7] * 30).anomalies, ())
        self.assertEqual(detect_rate_anomalies([0] * 30).anomalies, ())

    def test_any_change_from_flat_scores_infinite(self) -> None:
        up = detect_rate_anomalies([5] * 5 + [6]).anomalies[0]
        down = detect_rate_anomalies([5] * 5 + [4]).anomalies[0]
        self.assertEqual((up.direction, up.score), (SPIKE, math.inf))
        self.assertEqual((down.direction, down.score), (DROP, -math.inf))

    def test_min_scale_suppresses_small_wobbles(self) -> None:
        self.assertEqual(detect_rate_anomalies([5] * 5 + [6], min_scale=1).anomalies, ())
        report = detect_rate_anomalies([5] * 5 + [50], min_scale=1)
        self.assertEqual(report.anomalies[0].score, 45.0)

    def test_zero_mad_falls_back_to_mean_absolute_deviation(self) -> None:
        series = [10, 10, 10, 10, 15]  # MAD 0, mean absolute deviation 1
        self.assertEqual(detect_rate_anomalies(series + [14]).anomalies, ())
        anomaly = detect_rate_anomalies(series + [20]).anomalies[0]
        self.assertEqual(anomaly.mad, 0.0)
        self.assertAlmostEqual(anomaly.score, 10 / 1.253314)


class TestShortAndUnusualInput(unittest.TestCase):
    def test_empty_series(self) -> None:
        self.assertEqual(detect_rate_anomalies([]), RateAnomalyReport(0, 0, ()))

    def test_warm_up_points_are_never_flagged(self) -> None:
        report = detect_rate_anomalies([1, 900, 1, 1, 1])
        self.assertEqual(report, RateAnomalyReport(5, 0, ()))

    def test_min_history_controls_warm_up(self) -> None:
        report = detect_rate_anomalies([3, 3, 30], window=2, min_history=2)
        self.assertEqual(flagged(report), [(2, SPIKE)])

    def test_generator_input_matches_list_input(self) -> None:
        series = NOISY + [200]
        self.assertEqual(
            detect_rate_anomalies(x for x in series), detect_rate_anomalies(series)
        )

    def test_huge_values_do_not_overflow(self) -> None:
        report = detect_rate_anomalies([1e308] * 6 + [0])
        self.assertEqual(flagged(report), [(6, DROP)])
        self.assertEqual(report.anomalies[0].median, 1e308)


class TestOutput(unittest.TestCase):
    def test_to_dict_is_strict_json(self) -> None:
        payload = detect_rate_anomalies([5] * 5 + [6]).to_dict()
        self.assertEqual(json.loads(json.dumps(payload, allow_nan=False)), payload)
        self.assertEqual(
            payload,
            {
                "point_count": 6,
                "evaluated_count": 1,
                "anomalies": [
                    {
                        "index": 5,
                        "value": 6.0,
                        "direction": "spike",
                        "median": 5.0,
                        "mad": 0.0,
                        "score": None,
                    }
                ],
            },
        )

    def test_report_is_frozen(self) -> None:
        report = detect_rate_anomalies(NOISY)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.point_count = 0  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def test_rates_must_be_an_iterable_of_numbers(self) -> None:
        for bad in (None, 5, "123", b"123", [1, "2"], [1, None], [True]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                detect_rate_anomalies(bad)  # type: ignore[arg-type]

    def test_rates_must_be_finite_and_non_negative(self) -> None:
        for bad in (-1, math.nan, math.inf, -math.inf, 10**400):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                detect_rate_anomalies([1, bad])

    def test_error_names_position_without_echoing_value(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            detect_rate_anomalies([1, "SECRET"])  # type: ignore[list-item]
        self.assertIn("rates[1]", str(ctx.exception))
        self.assertNotIn("SECRET", str(ctx.exception))

    def test_invalid_option_values(self) -> None:
        cases = (
            {"min_history": 1},
            {"window": 4},
            {"threshold": 0},
            {"threshold": -1},
            {"threshold": math.nan},
            {"min_scale": -0.5},
            {"min_scale": math.inf},
        )
        for options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                detect_rate_anomalies([1, 2], **options)

    def test_invalid_option_types(self) -> None:
        cases = (
            {"window": 20.0},
            {"window": True},
            {"min_history": "5"},
            {"threshold": "3"},
            {"min_scale": None},
        )
        for options in cases:
            with self.subTest(options=options), self.assertRaises(TypeError):
                detect_rate_anomalies([1, 2], **options)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
