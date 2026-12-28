import dataclasses
import unittest

from repo_ready.d28a_route_latency_008 import (
    LatencySample,
    RouteLatencyError,
    RouteLatencySummary,
    WindowBreach,
    parse_sample,
    parse_samples,
    percentile,
    sliding_window_breaches,
    summarize,
)


def rec(ts, lat, timed_out=None):
    d = {"timestamp_s": ts, "latency_ms": lat}
    if timed_out is not None:
        d["timed_out"] = timed_out
    return d


class TestPercentile(unittest.TestCase):
    def test_nearest_rank_p50(self):
        self.assertEqual(percentile([1, 2, 3, 4], 50), 2)

    def test_nearest_rank_p95_and_p99(self):
        values = list(range(1, 101))
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile(values, 99), 99)

    def test_unsorted_input_is_sorted(self):
        self.assertEqual(percentile([9, 1, 5], 100), 9)

    def test_single_value(self):
        self.assertEqual(percentile([7.5], 1), 7.5)

    def test_exact_rank_boundary_uses_ceiling(self):
        # ceil(0.5 * 3) = 2 -> second value, not interpolated
        self.assertEqual(percentile([10, 20, 30], 50), 20)

    def test_float_percentile_is_exact(self):
        # 0.1 * 10 / 100 must not round up to rank 2
        self.assertEqual(percentile(list(range(1, 11)), 10), 1)

    def test_empty_sequence_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "empty"):
            percentile([], 50)

    def test_percent_zero_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, r"\(0, 100\]"):
            percentile([1], 0)

    def test_percent_above_100_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, r"\(0, 100\]"):
            percentile([1], 100.5)

    def test_percent_nan_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "finite"):
            percentile([1], float("nan"))

    def test_percent_bool_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "finite"):
            percentile([1], True)

    def test_negative_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "index 1.*non-negative"):
            percentile([1, -2], 50)

    def test_non_numeric_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "index 0.*finite number"):
            percentile(["5"], 50)

    def test_string_sequence_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "sequence"):
            percentile("abc", 50)

    def test_infinite_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "finite"):
            percentile([float("inf")], 50)


class TestParseSample(unittest.TestCase):
    def test_mapping_defaults_timed_out_false(self):
        s = parse_sample(rec(1, 2))
        self.assertEqual(s, LatencySample(1.0, 2.0, False))

    def test_mapping_with_timed_out(self):
        self.assertTrue(parse_sample(rec(1, 2, True)).timed_out)

    def test_latency_sample_passthrough(self):
        s = LatencySample(3, 4, True)
        self.assertEqual(parse_sample(s), LatencySample(3.0, 4.0, True))

    def test_latency_sample_invalid_timed_out(self):
        with self.assertRaisesRegex(RouteLatencyError, "timed_out must be a bool"):
            parse_sample(LatencySample(1, 1, 1))

    def test_zero_latency_and_zero_timestamp_allowed(self):
        s = parse_sample(rec(0, 0))
        self.assertEqual((s.timestamp_s, s.latency_ms), (0.0, 0.0))

    def test_missing_timestamp_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "missing required field timestamp_s"):
            parse_sample({"latency_ms": 1})

    def test_missing_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "missing required field latency_ms"):
            parse_sample({"timestamp_s": 1})

    def test_unknown_field_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "unknown field.*route"):
            parse_sample({**rec(1, 2), "route": "/x"})

    def test_non_mapping_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "mapping"):
            parse_sample([1, 2])

    def test_bool_timestamp_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "timestamp_s must be a finite number"):
            parse_sample(rec(True, 1))

    def test_string_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "latency_ms must be a finite number"):
            parse_sample(rec(1, "5"))

    def test_nan_timestamp_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "timestamp_s must be a finite number"):
            parse_sample(rec(float("nan"), 1))

    def test_infinite_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "latency_ms must be a finite number"):
            parse_sample(rec(1, float("inf")))

    def test_negative_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "latency_ms must be non-negative"):
            parse_sample(rec(1, -0.5))

    def test_non_bool_timed_out_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "timed_out must be a bool"):
            parse_sample(rec(1, 1, 1))

    def test_error_message_does_not_echo_value(self):
        with self.assertRaises(RouteLatencyError) as ctx:
            parse_sample(rec(1, "secret-value"))
        self.assertNotIn("secret-value", str(ctx.exception))

    def test_index_appears_in_error_message(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample at index 4"):
            parse_sample(rec(1, -1), index=4)


class TestParseSamples(unittest.TestCase):
    def test_empty_input_returns_empty_tuple(self):
        self.assertEqual(parse_samples([]), ())

    def test_sorted_by_timestamp_then_latency_then_timed_out(self):
        out = parse_samples([rec(2, 1), rec(1, 9, True), rec(1, 9, False), rec(1, 3)])
        self.assertEqual(
            [(s.timestamp_s, s.latency_ms, s.timed_out) for s in out],
            [(1.0, 3.0, False), (1.0, 9.0, False), (1.0, 9.0, True), (2.0, 1.0, False)],
        )

    def test_order_independent(self):
        a = [rec(3, 5), rec(1, 2), rec(2, 8, True)]
        self.assertEqual(parse_samples(a), parse_samples(list(reversed(a))))

    def test_error_reports_index_of_bad_record(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample at index 2"):
            parse_samples([rec(1, 1), rec(2, 2), rec(3, -3)])

    def test_string_input_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "sequence"):
            parse_samples("abc")

    def test_non_sequence_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "sequence"):
            parse_samples(rec(1, 1) for _ in range(1))


class TestSummarize(unittest.TestCase):
    def test_empty_input_gives_none_percentiles(self):
        s = summarize([])
        self.assertEqual(s, RouteLatencySummary(0, 0, 0.0, None, None, None))

    def test_happy_path_percentiles_and_timeouts(self):
        records = [rec(i, float(i), i % 4 == 0) for i in range(1, 101)]
        s = summarize(records)
        self.assertEqual(s.samples, 100)
        self.assertEqual(s.timeouts, 25)
        self.assertEqual(s.timeout_rate, 0.25)
        self.assertEqual((s.p50_ms, s.p95_ms, s.p99_ms), (50.0, 95.0, 99.0))

    def test_single_sample(self):
        s = summarize([rec(1, 42, True)])
        self.assertEqual((s.samples, s.timeouts, s.timeout_rate), (1, 1, 1.0))
        self.assertEqual((s.p50_ms, s.p95_ms, s.p99_ms), (42.0, 42.0, 42.0))

    def test_timed_out_samples_count_latency(self):
        s = summarize([rec(1, 10), rec(2, 1000, True)])
        self.assertEqual(s.p99_ms, 1000.0)

    def test_no_timeouts_rate_zero(self):
        self.assertEqual(summarize([rec(1, 1)]).timeout_rate, 0.0)

    def test_summary_is_frozen(self):
        s = summarize([rec(1, 1)])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            s.samples = 5  # type: ignore[misc]

    def test_malformed_record_propagates(self):
        with self.assertRaises(RouteLatencyError):
            summarize([rec(1, 1), {"timestamp_s": 1}])


class TestSlidingWindow(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(sliding_window_breaches([], 10, 100), ())

    def test_breach_when_p95_exceeds_threshold(self):
        out = sliding_window_breaches([rec(0, 500), rec(1, 10)], window_s=10, threshold_ms=100)
        self.assertEqual(out[0].window_end_s, 0.0)
        self.assertTrue(out[0].breached)
        self.assertEqual(out[0].p95_ms, 500.0)

    def test_p95_equal_to_threshold_is_not_breach(self):
        out = sliding_window_breaches([rec(0, 100)], window_s=5, threshold_ms=100)
        self.assertFalse(out[0].breached)

    def test_window_is_half_open_at_start(self):
        # window ending at 10 with width 5 covers (5, 10]; sample at 5 excluded
        out = sliding_window_breaches([rec(5, 999), rec(10, 1)], window_s=5, threshold_ms=100)
        self.assertEqual(out[1].samples, 1)
        self.assertFalse(out[1].breached)

    def test_window_includes_end_timestamp(self):
        out = sliding_window_breaches([rec(5, 999), rec(10, 1)], window_s=5.0001, threshold_ms=100)
        self.assertEqual(out[1].samples, 2)
        self.assertTrue(out[1].breached)

    def test_window_timeouts_counted(self):
        out = sliding_window_breaches([rec(1, 1, True), rec(2, 1), rec(3, 1, True)], 10, 1000)
        self.assertEqual(out[-1].timeouts, 2)
        self.assertEqual(out[-1].samples, 3)

    def test_outputs_are_window_breach_instances(self):
        out = sliding_window_breaches([rec(1, 1)], 1, 1)
        self.assertIsInstance(out[0], WindowBreach)

    def test_one_indicator_per_sample_in_timestamp_order(self):
        out = sliding_window_breaches([rec(3, 1), rec(1, 1), rec(2, 1)], 10, 10)
        self.assertEqual([b.window_end_s for b in out], [1.0, 2.0, 3.0])

    def test_zero_threshold_allowed(self):
        out = sliding_window_breaches([rec(1, 1)], 1, 0)
        self.assertTrue(out[0].breached)

    def test_window_must_be_positive(self):
        with self.assertRaisesRegex(RouteLatencyError, "window_s must be positive"):
            sliding_window_breaches([rec(1, 1)], 0, 10)

    def test_negative_window_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "window_s must be positive"):
            sliding_window_breaches([rec(1, 1)], -1, 10)

    def test_window_must_be_finite(self):
        with self.assertRaisesRegex(RouteLatencyError, "window_s must be a finite number"):
            sliding_window_breaches([rec(1, 1)], float("inf"), 10)

    def test_window_bool_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "window_s must be a finite number"):
            sliding_window_breaches([rec(1, 1)], True, 10)

    def test_negative_threshold_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "threshold_ms must be non-negative"):
            sliding_window_breaches([rec(1, 1)], 10, -1)

    def test_threshold_must_be_finite(self):
        with self.assertRaisesRegex(RouteLatencyError, "threshold_ms must be a finite number"):
            sliding_window_breaches([rec(1, 1)], 10, float("nan"))

    def test_malformed_sample_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample at index 0"):
            sliding_window_breaches([rec(1, "x")], 10, 10)

    def test_deterministic_across_input_order(self):
        a = [rec(1, 50), rec(2, 300, True), rec(4, 20)]
        self.assertEqual(
            sliding_window_breaches(a, 2.5, 100),
            sliding_window_breaches(list(reversed(a)), 2.5, 100),
        )


if __name__ == "__main__":
    unittest.main()
