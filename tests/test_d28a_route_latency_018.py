import dataclasses
import unittest

from repo_ready.d28a_route_latency_018 import (
    LatencySample,
    RouteLatencyError,
    nearest_rank_percentile,
    parse_samples,
    sliding_window_breaches,
    summarize_latency,
    timeout_rate,
)


def rec(ts, lat, to=None):
    d = {"timestamp_s": ts, "latency_ms": lat}
    if to is not None:
        d["timed_out"] = to
    return d


class TestNearestRankPercentile(unittest.TestCase):
    def test_p50_of_four_is_second_smallest(self):
        self.assertEqual(nearest_rank_percentile([4, 1, 3, 2], 50), 2.0)

    def test_p95_of_twenty_is_nineteenth(self):
        self.assertEqual(nearest_rank_percentile(list(range(1, 21)), 95), 19.0)

    def test_p99_of_hundred_is_ninetyninth(self):
        self.assertEqual(nearest_rank_percentile(list(range(1, 101)), 99), 99.0)

    def test_p100_is_maximum(self):
        self.assertEqual(nearest_rank_percentile([3, 9, 1], 100), 9.0)

    def test_tiny_percentile_clamps_to_minimum(self):
        self.assertEqual(nearest_rank_percentile([3, 9, 1], 0.001), 1.0)

    def test_single_value(self):
        self.assertEqual(nearest_rank_percentile([7.5], 99), 7.5)

    def test_empty_returns_none(self):
        self.assertIsNone(nearest_rank_percentile([], 50))

    def test_result_is_an_observed_value(self):
        values = [10.0, 20.0, 35.5]
        self.assertIn(nearest_rank_percentile(values, 73), values)

    def test_rejects_zero_percentile(self):
        with self.assertRaisesRegex(RouteLatencyError, "percentile"):
            nearest_rank_percentile([1], 0)

    def test_rejects_percentile_above_100(self):
        with self.assertRaisesRegex(RouteLatencyError, "percentile"):
            nearest_rank_percentile([1], 100.5)

    def test_rejects_nan_percentile(self):
        with self.assertRaisesRegex(RouteLatencyError, "percentile"):
            nearest_rank_percentile([1], float("nan"))

    def test_rejects_bool_percentile(self):
        with self.assertRaisesRegex(RouteLatencyError, "percentile"):
            nearest_rank_percentile([1], True)


class TestParseSamples(unittest.TestCase):
    def test_parses_mapping_with_defaults(self):
        (s,) = parse_samples([rec(1, 5)])
        self.assertEqual(s, LatencySample(1.0, 5.0, False))

    def test_accepts_latency_sample_instances(self):
        s = LatencySample(2.0, 3.0, True)
        self.assertEqual(parse_samples([s]), (s,))

    def test_orders_canonically_regardless_of_input_order(self):
        a = parse_samples([rec(2, 1), rec(1, 9), rec(1, 3)])
        b = parse_samples([rec(1, 3), rec(2, 1), rec(1, 9)])
        self.assertEqual(a, b)
        self.assertEqual([(s.timestamp_s, s.latency_ms) for s in a], [(1, 3), (1, 9), (2, 1)])

    def test_timed_out_breaks_ties_after_latency(self):
        out = parse_samples([rec(1, 5, True), rec(1, 5, False)])
        self.assertEqual([s.timed_out for s in out], [False, True])

    def test_accepts_zero_boundary_values(self):
        (s,) = parse_samples([rec(0, 0)])
        self.assertEqual((s.timestamp_s, s.latency_ms), (0.0, 0.0))

    def test_empty_input_gives_empty_tuple(self):
        self.assertEqual(parse_samples([]), ())

    def test_rejects_non_iterable(self):
        with self.assertRaisesRegex(RouteLatencyError, "iterable"):
            parse_samples(5)

    def test_rejects_mapping_as_records(self):
        with self.assertRaisesRegex(RouteLatencyError, "iterable"):
            parse_samples({"timestamp_s": 1})

    def test_rejects_string_as_records(self):
        with self.assertRaisesRegex(RouteLatencyError, "iterable"):
            parse_samples("abc")

    def test_rejects_non_mapping_item(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: must be a mapping"):
            parse_samples([[1, 2]])

    def test_rejects_missing_timestamp(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 1: missing 'timestamp_s'"):
            parse_samples([rec(1, 1), {"latency_ms": 2}])

    def test_rejects_missing_latency(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: missing 'latency_ms'"):
            parse_samples([{"timestamp_s": 1}])

    def test_rejects_string_latency(self):
        with self.assertRaisesRegex(RouteLatencyError, "'latency_ms' must be a real number"):
            parse_samples([rec(1, "5")])

    def test_rejects_bool_timestamp(self):
        with self.assertRaisesRegex(RouteLatencyError, "'timestamp_s' must be a real number"):
            parse_samples([rec(True, 1)])

    def test_rejects_none_latency(self):
        with self.assertRaisesRegex(RouteLatencyError, "'latency_ms' must be a real number"):
            parse_samples([rec(1, None)])

    def test_rejects_nan_latency(self):
        with self.assertRaisesRegex(RouteLatencyError, "'latency_ms' must be finite"):
            parse_samples([rec(1, float("nan"))])

    def test_rejects_infinite_timestamp(self):
        with self.assertRaisesRegex(RouteLatencyError, "'timestamp_s' must be finite"):
            parse_samples([rec(float("inf"), 1)])

    def test_rejects_negative_latency(self):
        with self.assertRaisesRegex(RouteLatencyError, "'latency_ms' must be non-negative"):
            parse_samples([rec(1, -0.1)])

    def test_rejects_negative_timestamp(self):
        with self.assertRaisesRegex(RouteLatencyError, "'timestamp_s' must be non-negative"):
            parse_samples([rec(-1, 1)])

    def test_rejects_non_bool_timed_out(self):
        with self.assertRaisesRegex(RouteLatencyError, "'timed_out' must be a bool"):
            parse_samples([rec(1, 1, "yes")])

    def test_error_does_not_echo_raw_value(self):
        with self.assertRaises(RouteLatencyError) as ctx:
            parse_samples([rec(1, "secret-token-xyz")])
        self.assertNotIn("secret-token-xyz", str(ctx.exception))

    def test_samples_are_frozen(self):
        (s,) = parse_samples([rec(1, 1)])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            s.latency_ms = 2  # type: ignore[misc]


class TestSummarize(unittest.TestCase):
    def test_empty_summary(self):
        s = summarize_latency([])
        self.assertEqual(s.sample_count, 0)
        self.assertIsNone(s.p50_ms)
        self.assertIsNone(s.p95_ms)
        self.assertIsNone(s.p99_ms)
        self.assertEqual(s.timeout_count, 0)
        self.assertEqual(s.timeout_rate, 0.0)

    def test_percentiles_over_hundred_samples(self):
        s = summarize_latency([rec(i, float(i)) for i in range(1, 101)])
        self.assertEqual((s.p50_ms, s.p95_ms, s.p99_ms), (50.0, 95.0, 99.0))
        self.assertEqual(s.sample_count, 100)

    def test_p50_distinct_from_p95(self):
        s = summarize_latency([rec(i, float(i)) for i in range(1, 21)])
        self.assertEqual(s.p50_ms, 10.0)
        self.assertEqual(s.p95_ms, 19.0)

    def test_timeout_count_and_rate(self):
        s = summarize_latency([rec(1, 1, True), rec(2, 1, False), rec(3, 1), rec(4, 1, True)])
        self.assertEqual(s.timeout_count, 2)
        self.assertEqual(s.timeout_rate, 0.5)

    def test_summary_is_order_independent(self):
        data = [rec(3, 30), rec(1, 10, True), rec(2, 20)]
        self.assertEqual(summarize_latency(data), summarize_latency(list(reversed(data))))

    def test_summary_rejects_malformed_record(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 0"):
            summarize_latency([{"timestamp_s": 1}])

    def test_timeout_rate_helper_empty(self):
        self.assertEqual(timeout_rate([]), 0.0)

    def test_timeout_rate_helper_all_timeouts(self):
        self.assertEqual(timeout_rate(parse_samples([rec(1, 1, True), rec(2, 1, True)])), 1.0)


class TestSlidingWindows(unittest.TestCase):
    def kw(self, **over):
        base = dict(window_s=2.0, step_s=1.0, max_latency_ms=100.0, max_timeout_rate=0.5)
        base.update(over)
        return base

    def test_empty_input_has_no_windows(self):
        self.assertEqual(sliding_window_breaches([], **self.kw()), ())

    def test_window_layout_overlaps_by_step(self):
        out = sliding_window_breaches([rec(0, 1), rec(3, 1)], **self.kw())
        self.assertEqual([(w.start_s, w.end_s) for w in out], [(0, 2), (1, 3), (2, 4), (3, 5)])

    def test_window_end_is_exclusive(self):
        out = sliding_window_breaches([rec(0, 1), rec(2, 1)], **self.kw(window_s=2.0, step_s=2.0))
        self.assertEqual([w.sample_count for w in out], [1, 1])

    def test_empty_window_reports_none_and_not_breached(self):
        out = sliding_window_breaches([rec(0, 1), rec(5, 1)], **self.kw(step_s=2.0))
        empty = [w for w in out if w.sample_count == 0]
        self.assertTrue(empty)
        self.assertIsNone(empty[0].latency_ms)
        self.assertFalse(empty[0].breached)

    def test_latency_breach_detected(self):
        out = sliding_window_breaches([rec(0, 50), rec(0.5, 500)], **self.kw(window_s=1.0, step_s=1.0))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].latency_ms, 500.0)
        self.assertTrue(out[0].breached)

    def test_latency_equal_to_threshold_is_not_breach(self):
        out = sliding_window_breaches([rec(0, 100)], **self.kw(window_s=1.0, step_s=1.0))
        self.assertFalse(out[0].breached)

    def test_timeout_breach_detected(self):
        out = sliding_window_breaches(
            [rec(0, 1, True), rec(0.1, 1, True), rec(0.2, 1)],
            **self.kw(window_s=1.0, step_s=1.0, max_timeout_rate=0.5),
        )
        self.assertAlmostEqual(out[0].timeout_rate, 2 / 3)
        self.assertTrue(out[0].breached)

    def test_timeout_rate_equal_to_threshold_is_not_breach(self):
        out = sliding_window_breaches(
            [rec(0, 1, True), rec(0.1, 1)],
            **self.kw(window_s=1.0, step_s=1.0, max_timeout_rate=0.5),
        )
        self.assertFalse(out[0].breached)

    def test_min_samples_suppresses_breach(self):
        out = sliding_window_breaches(
            [rec(0, 999)], **self.kw(window_s=1.0, step_s=1.0, min_samples=2)
        )
        self.assertEqual(out[0].latency_ms, 999.0)
        self.assertFalse(out[0].breached)

    def test_min_samples_allows_breach_when_met(self):
        out = sliding_window_breaches(
            [rec(0, 999), rec(0.1, 999)], **self.kw(window_s=1.0, step_s=1.0, min_samples=2)
        )
        self.assertTrue(out[0].breached)

    def test_percentile_parameter_is_used(self):
        data = [rec(0, 10), rec(0.1, 10), rec(0.2, 10), rec(0.3, 1000)]
        p50 = sliding_window_breaches(data, **self.kw(window_s=1.0, step_s=1.0, percentile=50))
        p95 = sliding_window_breaches(data, **self.kw(window_s=1.0, step_s=1.0, percentile=95))
        self.assertEqual(p50[0].latency_ms, 10.0)
        self.assertFalse(p50[0].breached)
        self.assertEqual(p95[0].latency_ms, 1000.0)
        self.assertTrue(p95[0].breached)

    def test_windows_are_deterministic_under_reordering(self):
        data = [rec(0, 5), rec(1.5, 500), rec(3, 7)]
        a = sliding_window_breaches(data, **self.kw())
        b = sliding_window_breaches(list(reversed(data)), **self.kw())
        self.assertEqual(a, b)

    def test_rejects_non_positive_window(self):
        with self.assertRaisesRegex(RouteLatencyError, "window_s"):
            sliding_window_breaches([rec(0, 1)], **self.kw(window_s=0))

    def test_rejects_non_finite_window(self):
        with self.assertRaisesRegex(RouteLatencyError, "window_s"):
            sliding_window_breaches([rec(0, 1)], **self.kw(window_s=float("inf")))

    def test_rejects_non_positive_step(self):
        with self.assertRaisesRegex(RouteLatencyError, "step_s"):
            sliding_window_breaches([rec(0, 1)], **self.kw(step_s=-1))

    def test_rejects_negative_latency_threshold(self):
        with self.assertRaisesRegex(RouteLatencyError, "max_latency_ms"):
            sliding_window_breaches([rec(0, 1)], **self.kw(max_latency_ms=-1))

    def test_rejects_timeout_rate_out_of_range(self):
        with self.assertRaisesRegex(RouteLatencyError, "max_timeout_rate"):
            sliding_window_breaches([rec(0, 1)], **self.kw(max_timeout_rate=1.5))

    def test_rejects_bool_min_samples(self):
        with self.assertRaisesRegex(RouteLatencyError, "min_samples"):
            sliding_window_breaches([rec(0, 1)], **self.kw(min_samples=True))

    def test_rejects_zero_min_samples(self):
        with self.assertRaisesRegex(RouteLatencyError, "min_samples"):
            sliding_window_breaches([rec(0, 1)], **self.kw(min_samples=0))

    def test_rejects_invalid_percentile(self):
        with self.assertRaisesRegex(RouteLatencyError, "percentile"):
            sliding_window_breaches([rec(0, 1)], **self.kw(percentile=0))

    def test_rejects_malformed_samples(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 0"):
            sliding_window_breaches([{"latency_ms": 1}], **self.kw())


if __name__ == "__main__":
    unittest.main()
