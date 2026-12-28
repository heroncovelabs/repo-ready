"""Deterministic tests for repo_ready.d28a_route_latency_148."""

import unittest

from repo_ready.d28a_route_latency_148 import (
    LatencySample,
    RouteLatencyError,
    WindowBreach,
    nearest_rank_percentile,
    parse_samples,
    sliding_window_breaches,
    summarize_latency,
    timeout_rate,
)


def rec(ts, lat, timed_out=None):
    record = {"timestamp_s": ts, "latency_ms": lat}
    if timed_out is not None:
        record["timed_out"] = timed_out
    return record


class TestNearestRankPercentile(unittest.TestCase):
    def test_p50_of_even_count_uses_lower_middle(self):
        self.assertEqual(nearest_rank_percentile([1, 2, 3, 4], 50), 2.0)

    def test_p95_of_twenty_values_is_nineteenth(self):
        values = list(range(1, 21))
        self.assertEqual(nearest_rank_percentile(values, 95), 19.0)

    def test_p99_of_hundred_values_is_ninety_ninth(self):
        self.assertEqual(nearest_rank_percentile(list(range(1, 101)), 99), 99.0)

    def test_percentile_100_returns_maximum(self):
        self.assertEqual(nearest_rank_percentile([5, 1, 9], 100), 9.0)

    def test_tiny_percentile_returns_minimum(self):
        self.assertEqual(nearest_rank_percentile([7, 3, 5], 0.001), 3.0)

    def test_single_value_is_returned_for_any_percentile(self):
        self.assertEqual(nearest_rank_percentile([42.5], 1), 42.5)
        self.assertEqual(nearest_rank_percentile([42.5], 99.9), 42.5)

    def test_result_is_an_input_value_not_interpolated(self):
        self.assertEqual(nearest_rank_percentile([10, 20], 75), 20.0)
        self.assertEqual(nearest_rank_percentile([10, 20], 50), 10.0)

    def test_order_of_values_does_not_matter(self):
        self.assertEqual(
            nearest_rank_percentile([9, 1, 5, 3, 7], 60),
            nearest_rank_percentile([1, 3, 5, 7, 9], 60),
        )

    def test_empty_values_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "must not be empty"):
            nearest_rank_percentile([], 50)

    def test_non_sequence_values_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "sequence"):
            nearest_rank_percentile({1, 2}, 50)
        with self.assertRaisesRegex(RouteLatencyError, "sequence"):
            nearest_rank_percentile("123", 50)

    def test_non_finite_value_rejected_with_index(self):
        with self.assertRaisesRegex(RouteLatencyError, "value 1 must be a finite number"):
            nearest_rank_percentile([1.0, float("nan")], 50)

    def test_bool_value_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "value 0"):
            nearest_rank_percentile([True], 50)

    def test_percentile_zero_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, r"\(0, 100\]"):
            nearest_rank_percentile([1], 0)

    def test_percentile_above_100_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, r"\(0, 100\]"):
            nearest_rank_percentile([1], 100.5)

    def test_percentile_nan_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, r"\(0, 100\]"):
            nearest_rank_percentile([1], float("nan"))

    def test_percentile_string_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "percentile must be a number"):
            nearest_rank_percentile([1], "50")

    def test_percentile_bool_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "percentile must be a number"):
            nearest_rank_percentile([1], True)


class TestParseSamples(unittest.TestCase):
    def test_happy_path_builds_typed_samples(self):
        samples = parse_samples([rec(1, 20.5, True), rec(0, 10)])
        self.assertEqual(
            samples,
            (LatencySample(0.0, 10.0, False), LatencySample(1.0, 20.5, True)),
        )
        self.assertIsInstance(samples[0], LatencySample)

    def test_empty_iterable_gives_empty_tuple(self):
        self.assertEqual(parse_samples([]), ())

    def test_generator_input_accepted(self):
        samples = parse_samples(rec(i, i) for i in range(3))
        self.assertEqual(len(samples), 3)

    def test_output_sorted_by_timestamp_then_latency_then_timeout(self):
        samples = parse_samples(
            [
                rec(2, 5),
                rec(1, 9, True),
                rec(1, 9, False),
                rec(1, 3),
            ]
        )
        self.assertEqual(
            [(s.timestamp_s, s.latency_ms, s.timed_out) for s in samples],
            [(1.0, 3.0, False), (1.0, 9.0, False), (1.0, 9.0, True), (2.0, 5.0, False)],
        )

    def test_timed_out_defaults_to_false(self):
        self.assertFalse(parse_samples([rec(0, 1)])[0].timed_out)

    def test_zero_timestamp_and_zero_latency_are_boundary_valid(self):
        samples = parse_samples([rec(0, 0)])
        self.assertEqual(samples[0].timestamp_s, 0.0)
        self.assertEqual(samples[0].latency_ms, 0.0)

    def test_integer_values_converted_to_float(self):
        self.assertIsInstance(parse_samples([rec(1, 2)])[0].latency_ms, float)

    def test_non_iterable_input_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "iterable of mappings"):
            parse_samples(5)

    def test_mapping_input_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "iterable of mappings"):
            parse_samples({"timestamp_s": 1, "latency_ms": 2})

    def test_string_input_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "iterable of mappings"):
            parse_samples("abc")

    def test_non_mapping_record_rejected_with_index(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 1: must be a mapping"):
            parse_samples([rec(0, 1), [0, 1]])

    def test_missing_timestamp_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, r"sample 0: missing.*timestamp_s"):
            parse_samples([{"latency_ms": 1}])

    def test_missing_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, r"sample 0: missing.*latency_ms"):
            parse_samples([{"timestamp_s": 1}])

    def test_unknown_field_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, r"sample 0: unknown.*extra"):
            parse_samples([{**rec(0, 1), "extra": 1}])

    def test_string_timestamp_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: timestamp_s must be a number"):
            parse_samples([rec("1", 1)])

    def test_string_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: latency_ms must be a number"):
            parse_samples([rec(1, "2")])

    def test_bool_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "latency_ms must be a number"):
            parse_samples([rec(1, True)])

    def test_none_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "latency_ms must be a number"):
            parse_samples([rec(1, None)])

    def test_nan_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "latency_ms must be finite"):
            parse_samples([rec(1, float("nan"))])

    def test_infinite_timestamp_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "timestamp_s must be finite"):
            parse_samples([rec(float("inf"), 1)])

    def test_negative_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "latency_ms must be non-negative"):
            parse_samples([rec(1, -0.1)])

    def test_negative_timestamp_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "timestamp_s must be non-negative"):
            parse_samples([rec(-1, 1)])

    def test_non_boolean_timed_out_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: timed_out must be a boolean"):
            parse_samples([rec(1, 1, 1)])

    def test_error_messages_do_not_echo_values(self):
        with self.assertRaises(RouteLatencyError) as ctx:
            parse_samples([rec(1, "secret-value-xyz")])
        self.assertNotIn("secret-value-xyz", str(ctx.exception))

    def test_route_latency_error_is_value_error(self):
        self.assertTrue(issubclass(RouteLatencyError, ValueError))


class TestSummarizeLatency(unittest.TestCase):
    def test_empty_samples_have_no_percentiles(self):
        summary = summarize_latency([])
        self.assertEqual(summary.count, 0)
        self.assertIsNone(summary.p50_ms)
        self.assertIsNone(summary.p95_ms)
        self.assertIsNone(summary.p99_ms)
        self.assertEqual(summary.timeout_count, 0)
        self.assertEqual(summary.timeout_rate, 0.0)

    def test_percentiles_exact_on_hundred_samples(self):
        samples = parse_samples(rec(i, float(i)) for i in range(1, 101))
        summary = summarize_latency(samples)
        self.assertEqual(summary.count, 100)
        self.assertEqual(summary.p50_ms, 50.0)
        self.assertEqual(summary.p95_ms, 95.0)
        self.assertEqual(summary.p99_ms, 99.0)

    def test_single_sample_all_percentiles_equal(self):
        summary = summarize_latency(parse_samples([rec(0, 12.5, True)]))
        self.assertEqual((summary.p50_ms, summary.p95_ms, summary.p99_ms), (12.5, 12.5, 12.5))
        self.assertEqual(summary.timeout_count, 1)
        self.assertEqual(summary.timeout_rate, 1.0)

    def test_timeout_rate_is_fraction_of_samples(self):
        samples = parse_samples([rec(0, 1, True), rec(1, 1), rec(2, 1), rec(3, 1, True)])
        summary = summarize_latency(samples)
        self.assertEqual(summary.timeout_count, 2)
        self.assertEqual(summary.timeout_rate, 0.5)

    def test_timeouts_are_counted_separately_from_latency(self):
        samples = parse_samples([rec(0, 1000, True), rec(1, 1)])
        summary = summarize_latency(samples)
        self.assertEqual(summary.p50_ms, 1.0)
        self.assertEqual(summary.p99_ms, 1000.0)

    def test_summary_independent_of_input_order(self):
        records = [rec(i, (i * 37) % 11, i % 3 == 0) for i in range(15)]
        forward = summarize_latency(parse_samples(records))
        backward = summarize_latency(parse_samples(list(reversed(records))))
        self.assertEqual(forward, backward)

    def test_non_sample_objects_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: must be a LatencySample"):
            summarize_latency([{"timestamp_s": 0, "latency_ms": 1}])

    def test_summarize_accepts_tuple_and_generator(self):
        samples = parse_samples([rec(0, 1)])
        self.assertEqual(summarize_latency(samples).count, 1)
        self.assertEqual(summarize_latency(iter(samples)).count, 1)


class TestTimeoutRate(unittest.TestCase):
    def test_empty_is_zero(self):
        self.assertEqual(timeout_rate([]), 0.0)

    def test_all_timeouts_is_one(self):
        self.assertEqual(timeout_rate(parse_samples([rec(0, 1, True), rec(1, 1, True)])), 1.0)

    def test_no_timeouts_is_zero(self):
        self.assertEqual(timeout_rate(parse_samples([rec(0, 1), rec(1, 1)])), 0.0)

    def test_fractional_rate(self):
        samples = parse_samples([rec(0, 1, True), rec(1, 1), rec(2, 1)])
        self.assertAlmostEqual(timeout_rate(samples), 1 / 3)


class TestSlidingWindowBreaches(unittest.TestCase):
    def test_window_breach_flagged_above_threshold(self):
        samples = parse_samples([rec(0, 100), rec(1, 900), rec(2, 950)])
        breaches = sliding_window_breaches(samples, window_s=10, threshold_ms=500)
        self.assertEqual(len(breaches), 3)
        self.assertIsInstance(breaches[0], WindowBreach)
        self.assertEqual(breaches[0].window_start_s, 0.0)
        self.assertEqual(breaches[0].sample_count, 3)
        self.assertEqual(breaches[0].percentile_latency_ms, 950.0)
        self.assertTrue(breaches[0].breached)

    def test_threshold_is_strict_equal_value_not_breached(self):
        samples = parse_samples([rec(0, 500)])
        breaches = sliding_window_breaches(samples, window_s=5, threshold_ms=500)
        self.assertFalse(breaches[0].breached)

    def test_value_just_above_threshold_breached(self):
        samples = parse_samples([rec(0, 500.001)])
        breaches = sliding_window_breaches(samples, window_s=5, threshold_ms=500)
        self.assertTrue(breaches[0].breached)

    def test_window_end_is_exclusive(self):
        samples = parse_samples([rec(0, 1), rec(10, 1)])
        breaches = sliding_window_breaches(samples, window_s=10, threshold_ms=5)
        # Window starting at 0 covers [0, 10), so the sample at 10 is excluded.
        self.assertEqual(breaches[0].sample_count, 1)
        self.assertEqual(breaches[1].window_start_s, 10.0)
        self.assertEqual(breaches[1].sample_count, 1)

    def test_window_start_is_inclusive(self):
        samples = parse_samples([rec(5, 1000)])
        breaches = sliding_window_breaches(samples, window_s=1, threshold_ms=10)
        self.assertEqual(breaches[0].sample_count, 1)
        self.assertTrue(breaches[0].breached)

    def test_windows_sorted_by_start_and_one_per_distinct_timestamp(self):
        samples = parse_samples([rec(3, 1), rec(1, 1), rec(1, 2)])
        breaches = sliding_window_breaches(samples, window_s=1, threshold_ms=10)
        self.assertEqual([b.window_start_s for b in breaches], [1.0, 3.0])
        self.assertEqual(breaches[0].sample_count, 2)

    def test_min_samples_skips_sparse_windows(self):
        samples = parse_samples([rec(0, 900), rec(1, 900), rec(100, 900)])
        breaches = sliding_window_breaches(
            samples, window_s=10, threshold_ms=500, min_samples=2
        )
        self.assertEqual([b.window_start_s for b in breaches], [0.0])

    def test_min_samples_default_keeps_single_sample_window(self):
        samples = parse_samples([rec(0, 900)])
        self.assertEqual(len(sliding_window_breaches(samples, window_s=1, threshold_ms=5)), 1)

    def test_window_timeout_rate_reported(self):
        samples = parse_samples([rec(0, 1, True), rec(1, 1), rec(20, 1)])
        breaches = sliding_window_breaches(samples, window_s=5, threshold_ms=10)
        self.assertEqual(breaches[0].timeout_rate, 0.5)
        self.assertEqual(breaches[1].timeout_rate, 0.0)

    def test_custom_percentile_used(self):
        samples = parse_samples(rec(0, float(i)) for i in range(1, 11))
        p50 = sliding_window_breaches(samples, window_s=100, threshold_ms=100, percentile=50)[0]
        p99 = sliding_window_breaches(samples, window_s=100, threshold_ms=100, percentile=99)[0]
        self.assertEqual(p50.percentile_latency_ms, 5.0)
        self.assertEqual(p99.percentile_latency_ms, 10.0)
        self.assertEqual(p50.percentile, 50.0)

    def test_empty_samples_give_no_windows(self):
        self.assertEqual(sliding_window_breaches([], window_s=1, threshold_ms=1), ())

    def test_result_independent_of_input_order(self):
        records = [rec(i % 7, (i * 13) % 50, i % 4 == 0) for i in range(30)]
        a = sliding_window_breaches(parse_samples(records), window_s=2, threshold_ms=30)
        b = sliding_window_breaches(parse_samples(reversed(records)), window_s=2, threshold_ms=30)
        self.assertEqual(a, b)

    def test_invalid_window_rejected(self):
        samples = parse_samples([rec(0, 1)])
        for bad in (0, -1, float("nan"), float("inf"), "5", True):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(RouteLatencyError, "window_s"):
                    sliding_window_breaches(samples, window_s=bad, threshold_ms=1)

    def test_invalid_threshold_rejected(self):
        samples = parse_samples([rec(0, 1)])
        for bad in (0, -5, float("nan"), None):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(RouteLatencyError, "threshold_ms"):
                    sliding_window_breaches(samples, window_s=1, threshold_ms=bad)

    def test_invalid_percentile_rejected(self):
        samples = parse_samples([rec(0, 1)])
        with self.assertRaisesRegex(RouteLatencyError, r"\(0, 100\]"):
            sliding_window_breaches(samples, window_s=1, threshold_ms=1, percentile=0)
        with self.assertRaisesRegex(RouteLatencyError, "percentile must be a number"):
            sliding_window_breaches(samples, window_s=1, threshold_ms=1, percentile="95")

    def test_invalid_min_samples_rejected(self):
        samples = parse_samples([rec(0, 1)])
        for bad in (0, -1, 1.5, True):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(RouteLatencyError, "min_samples"):
                    sliding_window_breaches(samples, window_s=1, threshold_ms=1, min_samples=bad)

    def test_non_sample_objects_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: must be a LatencySample"):
            sliding_window_breaches([rec(0, 1)], window_s=1, threshold_ms=1)


if __name__ == "__main__":
    unittest.main()
