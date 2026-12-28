import math
import unittest

from repo_ready.d28a_route_latency_098 import (
    LatencyReport,
    LatencySample,
    WindowBreach,
    analyze_route_latency,
    nearest_rank_percentile,
)


def sample(t: float, latency: float, timed_out: bool = False) -> dict:
    return {"timestamp_s": t, "latency_ms": latency, "timed_out": timed_out}


class NearestRankTests(unittest.TestCase):
    def test_p50_p95_p99_of_1_to_100(self) -> None:
        values = [float(v) for v in range(1, 101)]
        self.assertEqual(nearest_rank_percentile(values, 50), 50.0)
        self.assertEqual(nearest_rank_percentile(values, 95), 95.0)
        self.assertEqual(nearest_rank_percentile(values, 99), 99.0)

    def test_100th_percentile_is_maximum(self) -> None:
        self.assertEqual(nearest_rank_percentile([1.0, 4.0, 9.0], 100), 9.0)

    def test_small_percentile_selects_first_value(self) -> None:
        self.assertEqual(nearest_rank_percentile([1.0, 4.0, 9.0], 0.5), 1.0)

    def test_fractional_percentile_rank(self) -> None:
        # ceil(99.5 * 4 / 100) = ceil(3.98) = 4
        self.assertEqual(nearest_rank_percentile([1.0, 2.0, 3.0, 4.0], 99.5), 4.0)

    def test_even_count_median_uses_lower_middle(self) -> None:
        # ceil(50 * 4 / 100) = 2 -> second value
        self.assertEqual(nearest_rank_percentile([1.0, 2.0, 3.0, 4.0], 50), 2.0)

    def test_single_value(self) -> None:
        self.assertEqual(nearest_rank_percentile([7.0], 99), 7.0)

    def test_empty_sequence_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            nearest_rank_percentile([], 50)

    def test_zero_percentile_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "range"):
            nearest_rank_percentile([1.0], 0)

    def test_percentile_above_100_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "range"):
            nearest_rank_percentile([1.0], 100.5)

    def test_nan_percentile_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "range"):
            nearest_rank_percentile([1.0], float("nan"))

    def test_bool_percentile_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "real number"):
            nearest_rank_percentile([1.0], True)  # type: ignore[arg-type]


class PercentileReportTests(unittest.TestCase):
    def test_happy_path_percentiles(self) -> None:
        samples = [sample(float(i), float(i)) for i in range(1, 101)]
        report = analyze_route_latency(samples)
        self.assertIsInstance(report, LatencyReport)
        self.assertEqual(report.sample_count, 100)
        self.assertEqual(report.p50_ms, 50.0)
        self.assertEqual(report.p95_ms, 95.0)
        self.assertEqual(report.p99_ms, 99.0)

    def test_percentiles_independent_of_input_order(self) -> None:
        forward = [sample(float(i), float((i * 37) % 101)) for i in range(50)]
        backward = list(reversed(forward))
        self.assertEqual(analyze_route_latency(forward), analyze_route_latency(backward))

    def test_single_sample_all_percentiles_equal(self) -> None:
        report = analyze_route_latency([sample(0.0, 12.5)])
        self.assertEqual((report.p50_ms, report.p95_ms, report.p99_ms), (12.5, 12.5, 12.5))

    def test_accepts_latency_sample_instances(self) -> None:
        report = analyze_route_latency([LatencySample(1.0, 10.0), LatencySample(2.0, 20.0, True)])
        self.assertEqual(report.sample_count, 2)
        self.assertEqual(report.timeout_count, 1)

    def test_accepts_tuple_input(self) -> None:
        report = analyze_route_latency((sample(0.0, 1.0),))
        self.assertEqual(report.sample_count, 1)

    def test_integer_inputs_are_accepted(self) -> None:
        report = analyze_route_latency([{"timestamp_s": 0, "latency_ms": 5}])
        self.assertEqual(report.p50_ms, 5.0)

    def test_zero_latency_and_zero_timestamp_are_valid(self) -> None:
        report = analyze_route_latency([{"timestamp_s": 0.0, "latency_ms": 0.0}])
        self.assertEqual(report.p99_ms, 0.0)


class TimeoutRateTests(unittest.TestCase):
    def test_timeout_rate_fraction(self) -> None:
        samples = [sample(0.0, 1.0, True), sample(1.0, 1.0), sample(2.0, 1.0), sample(3.0, 1.0, True)]
        report = analyze_route_latency(samples)
        self.assertEqual(report.timeout_count, 2)
        self.assertEqual(report.timeout_rate, 0.5)

    def test_no_timeouts_rate_zero(self) -> None:
        report = analyze_route_latency([sample(0.0, 1.0)])
        self.assertEqual(report.timeout_count, 0)
        self.assertEqual(report.timeout_rate, 0.0)

    def test_all_timeouts_rate_one(self) -> None:
        report = analyze_route_latency([sample(0.0, 1.0, True), sample(1.0, 2.0, True)])
        self.assertEqual(report.timeout_rate, 1.0)

    def test_timed_out_defaults_to_false(self) -> None:
        report = analyze_route_latency([{"timestamp_s": 0.0, "latency_ms": 1.0}])
        self.assertEqual(report.timeout_count, 0)

    def test_timed_out_must_be_bool(self) -> None:
        with self.assertRaisesRegex(TypeError, "timed_out must be a bool"):
            analyze_route_latency([{"timestamp_s": 0.0, "latency_ms": 1.0, "timed_out": 1}])

    def test_latency_sample_timed_out_must_be_bool(self) -> None:
        with self.assertRaisesRegex(TypeError, "timed_out must be a bool"):
            analyze_route_latency([LatencySample(0.0, 1.0, "yes")])  # type: ignore[arg-type]


class EmptyInputTests(unittest.TestCase):
    def test_empty_list_yields_empty_report(self) -> None:
        report = analyze_route_latency([])
        self.assertEqual(report, LatencyReport(0, 0, 0.0, None, None, None, ()))

    def test_empty_with_window_yields_no_breaches(self) -> None:
        report = analyze_route_latency([], window_s=10.0, threshold_ms=1.0)
        self.assertEqual(report.breaches, ())
        self.assertIsNone(report.p95_ms)

    def test_empty_string_rejected_as_samples(self) -> None:
        with self.assertRaisesRegex(TypeError, "sequence"):
            analyze_route_latency("abc")  # type: ignore[arg-type]

    def test_non_sequence_samples_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "sequence"):
            analyze_route_latency(sample(0.0, 1.0))  # type: ignore[arg-type]


class MalformedRecordTests(unittest.TestCase):
    def test_non_mapping_record_rejected_with_index(self) -> None:
        with self.assertRaisesRegex(TypeError, "sample 1 must be"):
            analyze_route_latency([sample(0.0, 1.0), 42])  # type: ignore[list-item]

    def test_missing_timestamp_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing required field timestamp_s"):
            analyze_route_latency([{"latency_ms": 1.0}])

    def test_missing_latency_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing required field latency_ms"):
            analyze_route_latency([{"timestamp_s": 1.0}])

    def test_unknown_field_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown field"):
            analyze_route_latency([{"timestamp_s": 1.0, "latency_ms": 1.0, "route": "x"}])

    def test_string_latency_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "latency_ms must be a real number"):
            analyze_route_latency([{"timestamp_s": 1.0, "latency_ms": "12"}])

    def test_bool_latency_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "latency_ms must be a real number"):
            analyze_route_latency([{"timestamp_s": 1.0, "latency_ms": True}])

    def test_none_timestamp_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "timestamp_s must be a real number"):
            analyze_route_latency([{"timestamp_s": None, "latency_ms": 1.0}])

    def test_nan_latency_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "latency_ms must be finite"):
            analyze_route_latency([{"timestamp_s": 1.0, "latency_ms": float("nan")}])

    def test_infinite_timestamp_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "timestamp_s must be finite"):
            analyze_route_latency([{"timestamp_s": math.inf, "latency_ms": 1.0}])

    def test_negative_latency_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "latency_ms must be non-negative"):
            analyze_route_latency([{"timestamp_s": 1.0, "latency_ms": -0.1}])

    def test_negative_timestamp_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "timestamp_s must be non-negative"):
            analyze_route_latency([{"timestamp_s": -1.0, "latency_ms": 1.0}])

    def test_error_does_not_echo_raw_value(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            analyze_route_latency([{"timestamp_s": 1.0, "latency_ms": -987654.25}])
        self.assertNotIn("987654", str(ctx.exception))

    def test_latency_sample_with_bad_latency_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "latency_ms must be non-negative"):
            analyze_route_latency([LatencySample(0.0, -1.0)])

    def test_latency_sample_with_non_number_timestamp_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "timestamp_s must be a real number"):
            analyze_route_latency([LatencySample("0", 1.0)])  # type: ignore[arg-type]


class WindowParameterTests(unittest.TestCase):
    def test_window_without_threshold_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "provided together"):
            analyze_route_latency([], window_s=1.0)

    def test_threshold_without_window_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "provided together"):
            analyze_route_latency([], threshold_ms=1.0)

    def test_zero_window_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "window_s"):
            analyze_route_latency([], window_s=0, threshold_ms=1.0)

    def test_nan_window_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "window_s"):
            analyze_route_latency([], window_s=float("nan"), threshold_ms=1.0)

    def test_bool_window_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "window_s"):
            analyze_route_latency([], window_s=True, threshold_ms=1.0)

    def test_negative_threshold_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "threshold_ms"):
            analyze_route_latency([], window_s=1.0, threshold_ms=-1.0)

    def test_string_threshold_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "threshold_ms"):
            analyze_route_latency([], window_s=1.0, threshold_ms="5")  # type: ignore[arg-type]

    def test_infinite_threshold_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "threshold_ms"):
            analyze_route_latency([], window_s=1.0, threshold_ms=math.inf)


class BreachTests(unittest.TestCase):
    def test_no_breach_when_disabled(self) -> None:
        report = analyze_route_latency([sample(0.0, 1000.0)])
        self.assertEqual(report.breaches, ())

    def test_breach_detected_when_window_p95_exceeds_threshold(self) -> None:
        samples = [sample(float(i), 100.0 if i == 0 else 1.0) for i in range(20)]
        report = analyze_route_latency(samples, window_s=5.0, threshold_ms=50.0)
        # Only the window anchored at t=0 covers the slow sample; its p95 is 100
        # because ceil(0.95 * 5) = 5 selects the maximum.
        self.assertEqual(report.breaches[0], WindowBreach(0.0, 5.0, 5, 100.0))
        self.assertEqual(len(report.breaches), 1)

    def test_p95_equal_to_threshold_is_not_a_breach(self) -> None:
        report = analyze_route_latency([sample(0.0, 50.0)], window_s=1.0, threshold_ms=50.0)
        self.assertEqual(report.breaches, ())

    def test_p95_just_above_threshold_is_a_breach(self) -> None:
        report = analyze_route_latency([sample(0.0, 50.0001)], window_s=1.0, threshold_ms=50.0)
        self.assertEqual(len(report.breaches), 1)

    def test_window_end_is_exclusive(self) -> None:
        samples = [sample(0.0, 1.0), sample(10.0, 500.0)]
        report = analyze_route_latency(samples, window_s=10.0, threshold_ms=100.0)
        starts = [b.start_s for b in report.breaches]
        self.assertEqual(starts, [10.0])
        self.assertEqual(report.breaches[0].samples, 1)

    def test_breaches_ordered_by_start(self) -> None:
        samples = [sample(3.0, 500.0), sample(1.0, 500.0), sample(2.0, 1.0)]
        report = analyze_route_latency(samples, window_s=0.5, threshold_ms=100.0)
        self.assertEqual([b.start_s for b in report.breaches], [1.0, 3.0])

    def test_breach_sample_count_reflects_window(self) -> None:
        samples = [sample(0.0, 1.0), sample(0.5, 200.0), sample(0.9, 200.0)]
        report = analyze_route_latency(samples, window_s=1.0, threshold_ms=100.0)
        self.assertEqual(report.breaches[0].samples, 3)
        self.assertEqual(report.breaches[0].p95_ms, 200.0)

    def test_breach_order_independent_of_input(self) -> None:
        base = [sample(float(i) * 0.7, float((i * 13) % 40)) for i in range(15)]
        a = analyze_route_latency(base, window_s=2.0, threshold_ms=20.0)
        b = analyze_route_latency(list(reversed(base)), window_s=2.0, threshold_ms=20.0)
        self.assertEqual(a, b)

    def test_duplicate_timestamps_do_not_duplicate_breaches(self) -> None:
        samples = [sample(0.0, 500.0), sample(0.0, 500.0), sample(0.0, 1.0)]
        report = analyze_route_latency(samples, window_s=1.0, threshold_ms=100.0)
        self.assertEqual(len(report.breaches), 1)
        self.assertEqual(report.breaches[0].samples, 3)


class DeterminismTests(unittest.TestCase):
    def test_repeated_calls_are_identical(self) -> None:
        samples = [sample(float(i), float((i * 7) % 23), i % 5 == 0) for i in range(40)]
        first = analyze_route_latency(samples, window_s=3.0, threshold_ms=15.0)
        second = analyze_route_latency(samples, window_s=3.0, threshold_ms=15.0)
        self.assertEqual(first, second)

    def test_input_not_mutated(self) -> None:
        samples = [sample(2.0, 5.0), sample(1.0, 3.0)]
        snapshot = [dict(s) for s in samples]
        analyze_route_latency(samples, window_s=1.0, threshold_ms=1.0)
        self.assertEqual(samples, snapshot)

    def test_breach_type_is_window_breach(self) -> None:
        report = analyze_route_latency([sample(0.0, 9.0)], window_s=1.0, threshold_ms=1.0)
        self.assertIsInstance(report.breaches[0], WindowBreach)


if __name__ == "__main__":
    unittest.main()
