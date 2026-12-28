import math
import unittest

from repo_ready.d28a_route_latency_028 import (
    LatencyReport,
    RouteLatencyError,
    RouteSample,
    WindowBreach,
    nearest_rank_percentile,
    parse_samples,
    sliding_window_breaches,
    summarize_latency,
)


def rec(ts, lat, timed_out=None):
    r = {"timestamp": ts, "latency_ms": lat}
    if timed_out is not None:
        r["timed_out"] = timed_out
    return r


class TestNearestRankPercentile(unittest.TestCase):
    def test_hundred_values_exact_ranks(self):
        values = list(range(1, 101))
        self.assertEqual(nearest_rank_percentile(values, 50), 50)
        self.assertEqual(nearest_rank_percentile(values, 95), 95)
        self.assertEqual(nearest_rank_percentile(values, 99), 99)

    def test_order_of_input_does_not_matter(self):
        self.assertEqual(nearest_rank_percentile([5, 1, 3, 2, 4], 50), 3)
        self.assertEqual(nearest_rank_percentile([4, 2, 5, 1, 3], 50), 3)

    def test_rank_rounds_up_not_interpolated(self):
        # n=4, p=50 -> rank ceil(2)=2 -> 2nd smallest
        self.assertEqual(nearest_rank_percentile([10, 20, 30, 40], 50), 20)
        # n=3, p=50 -> rank ceil(1.5)=2
        self.assertEqual(nearest_rank_percentile([1, 2, 3], 50), 2)

    def test_p0_returns_minimum_and_p100_returns_maximum(self):
        self.assertEqual(nearest_rank_percentile([7, 3, 9], 0), 3)
        self.assertEqual(nearest_rank_percentile([7, 3, 9], 100), 9)

    def test_single_value_is_every_percentile(self):
        for p in (0, 1, 50, 99, 100):
            self.assertEqual(nearest_rank_percentile([42.5], p), 42.5)

    def test_fractional_percentile_uses_exact_rank(self):
        # p=0.1, n=1000 -> rank ceil(1.0)=1 exactly, not 2 from float error
        values = list(range(1, 1001))
        self.assertEqual(nearest_rank_percentile(values, 0.1), 1)

    def test_empty_values_raise(self):
        with self.assertRaisesRegex(RouteLatencyError, "no values"):
            nearest_rank_percentile([], 50)

    def test_percentile_out_of_range_raises(self):
        with self.assertRaisesRegex(RouteLatencyError, "between 0 and 100"):
            nearest_rank_percentile([1], -0.5)
        with self.assertRaisesRegex(RouteLatencyError, "between 0 and 100"):
            nearest_rank_percentile([1], 100.01)

    def test_percentile_bool_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "percentile must be a finite number"):
            nearest_rank_percentile([1], True)

    def test_percentile_nan_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "percentile must be a finite number"):
            nearest_rank_percentile([1], math.nan)

    def test_non_finite_value_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "value must be a finite number"):
            nearest_rank_percentile([1, math.inf], 50)

    def test_string_values_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "sequence of numbers"):
            nearest_rank_percentile("123", 50)

    def test_non_sequence_values_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "sequence of numbers"):
            nearest_rank_percentile({1, 2}, 50)


class TestParseSamples(unittest.TestCase):
    def test_sorted_by_timestamp_then_latency(self):
        samples = parse_samples([rec(3, 1), rec(1, 9), rec(1, 2), rec(2, 5)])
        self.assertEqual(
            [(s.timestamp, s.latency_ms) for s in samples],
            [(1, 2), (1, 9), (2, 5), (3, 1)],
        )

    def test_timed_out_defaults_false_and_is_kept(self):
        samples = parse_samples([rec(1, 10), rec(2, 20, True)])
        self.assertEqual(samples[0], RouteSample(1.0, 10.0, False))
        self.assertTrue(samples[1].timed_out)

    def test_unknown_keys_ignored(self):
        samples = parse_samples([{"timestamp": 1, "latency_ms": 2, "route": "/x"}])
        self.assertEqual(len(samples), 1)

    def test_empty_sequence_returns_empty_tuple(self):
        self.assertEqual(parse_samples([]), ())

    def test_zero_latency_and_zero_timestamp_allowed(self):
        samples = parse_samples([rec(0, 0)])
        self.assertEqual(samples[0].latency_ms, 0.0)

    def test_negative_timestamp_allowed(self):
        self.assertEqual(parse_samples([rec(-5, 1)])[0].timestamp, -5.0)

    def test_records_must_be_sequence(self):
        with self.assertRaisesRegex(RouteLatencyError, "records must be a sequence"):
            parse_samples(None)
        with self.assertRaisesRegex(RouteLatencyError, "records must be a sequence"):
            parse_samples("abc")

    def test_record_must_be_mapping(self):
        with self.assertRaisesRegex(RouteLatencyError, "record 1 must be a mapping"):
            parse_samples([rec(1, 1), [1, 2]])

    def test_missing_timestamp_named(self):
        with self.assertRaisesRegex(RouteLatencyError, "record 0 is missing required field 'timestamp'"):
            parse_samples([{"latency_ms": 1}])

    def test_missing_latency_named(self):
        with self.assertRaisesRegex(RouteLatencyError, "record 0 is missing required field 'latency_ms'"):
            parse_samples([{"timestamp": 1}])

    def test_non_numeric_timestamp_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "record 0 field 'timestamp' must be a finite number"):
            parse_samples([{"timestamp": "12", "latency_ms": 1}])

    def test_bool_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "field 'latency_ms' must be a finite number"):
            parse_samples([{"timestamp": 1, "latency_ms": True}])

    def test_nan_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "field 'latency_ms' must be a finite number"):
            parse_samples([{"timestamp": 1, "latency_ms": math.nan}])

    def test_infinite_timestamp_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "field 'timestamp' must be a finite number"):
            parse_samples([{"timestamp": math.inf, "latency_ms": 1}])

    def test_negative_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "record 0 field 'latency_ms' must be non-negative"):
            parse_samples([{"timestamp": 1, "latency_ms": -0.1}])

    def test_non_bool_timed_out_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "field 'timed_out' must be a bool"):
            parse_samples([{"timestamp": 1, "latency_ms": 1, "timed_out": 1}])
        with self.assertRaisesRegex(RouteLatencyError, "field 'timed_out' must be a bool"):
            parse_samples([{"timestamp": 1, "latency_ms": 1, "timed_out": "yes"}])

    def test_error_message_does_not_echo_value(self):
        with self.assertRaises(RouteLatencyError) as ctx:
            parse_samples([{"timestamp": 1, "latency_ms": "secret-token"}])
        self.assertNotIn("secret-token", str(ctx.exception))

    def test_failure_reports_first_bad_index(self):
        with self.assertRaisesRegex(RouteLatencyError, "record 2"):
            parse_samples([rec(1, 1), rec(2, 2), {"timestamp": 3}])


class TestSummarizeLatency(unittest.TestCase):
    def test_empty_input_report(self):
        report = summarize_latency([])
        self.assertEqual(report, LatencyReport(0, None, None, None, 0, 0.0))

    def test_percentiles_and_timeouts(self):
        records = [rec(i, float(i), timed_out=(i % 10 == 0)) for i in range(1, 101)]
        report = summarize_latency(records)
        self.assertEqual(report.count, 100)
        self.assertEqual(report.p50_ms, 50.0)
        self.assertEqual(report.p95_ms, 95.0)
        self.assertEqual(report.p99_ms, 99.0)
        self.assertEqual(report.timeout_count, 10)
        self.assertEqual(report.timeout_rate, 0.1)

    def test_single_sample(self):
        report = summarize_latency([rec(1, 12.5, True)])
        self.assertEqual((report.count, report.p50_ms, report.p95_ms, report.p99_ms), (1, 12.5, 12.5, 12.5))
        self.assertEqual(report.timeout_rate, 1.0)

    def test_no_timeouts_rate_zero(self):
        self.assertEqual(summarize_latency([rec(1, 1), rec(2, 2)]).timeout_rate, 0.0)

    def test_order_independent(self):
        a = [rec(1, 5), rec(2, 1, True), rec(3, 9)]
        b = list(reversed(a))
        self.assertEqual(summarize_latency(a), summarize_latency(b))

    def test_malformed_record_propagates(self):
        with self.assertRaises(RouteLatencyError):
            summarize_latency([rec(1, 1), {"timestamp": 1}])

    def test_report_is_frozen(self):
        report = summarize_latency([rec(1, 1)])
        with self.assertRaises(Exception):
            report.count = 5  # type: ignore[misc]


class TestSlidingWindowBreaches(unittest.TestCase):
    def test_empty_input_returns_empty(self):
        self.assertEqual(sliding_window_breaches([], 10, 100), ())

    def test_one_window_per_distinct_timestamp_ascending(self):
        out = sliding_window_breaches([rec(5, 1), rec(1, 1), rec(5, 2)], 10, 100)
        self.assertEqual([b.window_end for b in out], [1.0, 5.0])

    def test_window_covers_inclusive_bounds(self):
        # window ending at 10 with width 5 covers [5, 10]: includes ts=5, excludes ts=4
        records = [rec(4, 1000), rec(5, 1), rec(10, 2)]
        out = sliding_window_breaches(records, 5, 100)
        last = out[-1]
        self.assertEqual(last.window_start, 5.0)
        self.assertEqual(last.sample_count, 2)
        self.assertEqual(last.p95_ms, 2)
        self.assertFalse(last.breached)

    def test_breach_when_p95_exceeds_threshold(self):
        records = [rec(1, 10), rec(2, 10), rec(3, 500)]
        out = sliding_window_breaches(records, 10, 100)
        self.assertEqual(out[-1].p95_ms, 500)
        self.assertTrue(out[-1].breached)
        self.assertFalse(out[0].breached)

    def test_p95_equal_to_threshold_is_not_breach(self):
        out = sliding_window_breaches([rec(1, 100)], 1, 100)
        self.assertEqual(out[0], WindowBreach(0.0, 1.0, 1, 100.0, False))

    def test_zero_threshold_breaches_any_positive_latency(self):
        out = sliding_window_breaches([rec(1, 0.5)], 1, 0)
        self.assertTrue(out[0].breached)

    def test_zero_threshold_zero_latency_not_breached(self):
        out = sliding_window_breaches([rec(1, 0)], 1, 0)
        self.assertFalse(out[0].breached)

    def test_old_samples_leave_window(self):
        records = [rec(0, 900), rec(100, 1)]
        out = sliding_window_breaches(records, 10, 100)
        self.assertTrue(out[0].breached)
        self.assertFalse(out[1].breached)
        self.assertEqual(out[1].sample_count, 1)

    def test_window_width_must_be_positive(self):
        for bad in (0, -1):
            with self.assertRaisesRegex(RouteLatencyError, "window_s must be greater than zero"):
                sliding_window_breaches([rec(1, 1)], bad, 10)

    def test_window_width_must_be_finite_number(self):
        for bad in (math.nan, math.inf, "5", True, None):
            with self.assertRaisesRegex(RouteLatencyError, "window_s must be a finite number"):
                sliding_window_breaches([rec(1, 1)], bad, 10)

    def test_threshold_must_be_finite_number(self):
        for bad in (math.nan, math.inf, "10", False):
            with self.assertRaisesRegex(RouteLatencyError, "threshold_ms must be a finite number"):
                sliding_window_breaches([rec(1, 1)], 5, bad)

    def test_threshold_must_be_non_negative(self):
        with self.assertRaisesRegex(RouteLatencyError, "threshold_ms must be non-negative"):
            sliding_window_breaches([rec(1, 1)], 5, -1)

    def test_invalid_records_rejected_even_with_bad_window(self):
        with self.assertRaisesRegex(RouteLatencyError, "window_s"):
            sliding_window_breaches([{"timestamp": 1}], 0, 1)

    def test_results_independent_of_input_order(self):
        a = [rec(1, 10), rec(2, 300), rec(3, 20), rec(7, 1)]
        self.assertEqual(
            sliding_window_breaches(a, 3, 50),
            sliding_window_breaches(list(reversed(a)), 3, 50),
        )

    def test_returns_frozen_dataclass_instances(self):
        out = sliding_window_breaches([rec(1, 1)], 1, 1)
        self.assertIsInstance(out, tuple)
        self.assertIsInstance(out[0], WindowBreach)
        with self.assertRaises(Exception):
            out[0].breached = True  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
