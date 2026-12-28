import dataclasses
import unittest

from repo_ready.d28a_route_latency_188 import (
    LatencySample,
    RouteLatencyError,
    nearest_rank_percentile,
    parse_samples,
    sliding_window_breaches,
    summarize_latency,
    timeout_rate,
)


def rec(ts, latency, timed_out=False):
    return {"timestamp_s": ts, "latency_ms": latency, "timed_out": timed_out}


def smp(ts, latency, timed_out=False):
    return LatencySample(timestamp_s=float(ts), latency_ms=float(latency), timed_out=timed_out)


class TestPercentiles(unittest.TestCase):
    def test_p50_nearest_rank_even_count(self):
        self.assertEqual(nearest_rank_percentile([4, 1, 3, 2], 50), 2)

    def test_p95_nearest_rank_for_hundred_values(self):
        self.assertEqual(nearest_rank_percentile(list(range(1, 101)), 95), 95)

    def test_p99_nearest_rank_for_hundred_values(self):
        self.assertEqual(nearest_rank_percentile(list(range(1, 101)), 99), 99)

    def test_p100_returns_maximum(self):
        self.assertEqual(nearest_rank_percentile([5, 9, 1], 100), 9)

    def test_single_value_is_every_percentile(self):
        self.assertEqual(nearest_rank_percentile([7.5], 1), 7.5)
        self.assertEqual(nearest_rank_percentile([7.5], 99), 7.5)

    def test_small_percentile_uses_rank_one(self):
        self.assertEqual(nearest_rank_percentile([3, 8, 9], 0.0001), 3)

    def test_empty_input_returns_none(self):
        self.assertIsNone(nearest_rank_percentile([], 50))

    def test_exact_rank_boundary_not_rounded_up(self):
        # 10 values, p=50 -> rank exactly 5, not 6.
        self.assertEqual(nearest_rank_percentile(list(range(1, 11)), 50), 5)

    def test_input_list_not_mutated(self):
        values = [3, 1, 2]
        nearest_rank_percentile(values, 50)
        self.assertEqual(values, [3, 1, 2])

    def test_percentile_zero_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, r"\(0, 100\]"):
            nearest_rank_percentile([1], 0)

    def test_percentile_above_hundred_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, r"\(0, 100\]"):
            nearest_rank_percentile([1], 100.5)

    def test_percentile_nan_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "finite"):
            nearest_rank_percentile([1], float("nan"))

    def test_percentile_bool_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "finite number"):
            nearest_rank_percentile([1], True)

    def test_latency_value_non_numeric_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "latency_ms"):
            nearest_rank_percentile([1, "2"], 50)

    def test_latency_value_negative_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "non-negative"):
            nearest_rank_percentile([1, -2], 50)

    def test_latency_value_infinite_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "finite"):
            nearest_rank_percentile([float("inf")], 50)

    def test_latencies_string_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "sequence"):
            nearest_rank_percentile("123", 50)


class TestParseSamples(unittest.TestCase):
    def test_parses_valid_records(self):
        result = parse_samples([rec(1, 10, True)])
        self.assertEqual(result, (smp(1, 10, True),))
        self.assertIsInstance(result[0], LatencySample)

    def test_empty_sequence_gives_empty_tuple(self):
        self.assertEqual(parse_samples([]), ())

    def test_output_sorted_by_timestamp_then_latency_then_timeout(self):
        result = parse_samples([rec(2, 1), rec(1, 9), rec(1, 3, True), rec(1, 3, False)])
        self.assertEqual(
            [(s.timestamp_s, s.latency_ms, s.timed_out) for s in result],
            [(1.0, 3.0, False), (1.0, 3.0, True), (1.0, 9.0, False), (2.0, 1.0, False)],
        )

    def test_order_independent(self):
        a = parse_samples([rec(3, 5), rec(1, 2), rec(2, 4)])
        b = parse_samples([rec(2, 4), rec(3, 5), rec(1, 2)])
        self.assertEqual(a, b)

    def test_zero_latency_and_zero_timestamp_allowed(self):
        self.assertEqual(parse_samples([rec(0, 0)]), (smp(0, 0),))

    def test_negative_timestamp_allowed(self):
        self.assertEqual(parse_samples([rec(-1.5, 2)])[0].timestamp_s, -1.5)

    def test_non_sequence_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "sequence of mappings"):
            parse_samples(rec(1, 2))

    def test_string_rejected_as_samples(self):
        with self.assertRaisesRegex(RouteLatencyError, "sequence of mappings"):
            parse_samples("abc")

    def test_non_mapping_record_rejected_with_index(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 1: must be a mapping"):
            parse_samples([rec(1, 2), 42])

    def test_missing_timestamp_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "missing field 'timestamp_s'"):
            parse_samples([{"latency_ms": 1, "timed_out": False}])

    def test_missing_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "missing field 'latency_ms'"):
            parse_samples([{"timestamp_s": 1, "timed_out": False}])

    def test_missing_timed_out_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "missing field 'timed_out'"):
            parse_samples([{"timestamp_s": 1, "latency_ms": 1}])

    def test_timestamp_must_be_number(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: 'timestamp_s' must be a number"):
            parse_samples([rec("1", 2)])

    def test_timestamp_bool_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "'timestamp_s' must be a number"):
            parse_samples([rec(True, 2)])

    def test_timestamp_nan_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "'timestamp_s' must be finite"):
            parse_samples([rec(float("nan"), 2)])

    def test_timestamp_infinite_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "'timestamp_s' must be finite"):
            parse_samples([rec(float("-inf"), 2)])

    def test_latency_must_be_number(self):
        with self.assertRaisesRegex(RouteLatencyError, "'latency_ms' must be a number"):
            parse_samples([rec(1, None)])

    def test_latency_nan_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "'latency_ms' must be finite"):
            parse_samples([rec(1, float("nan"))])

    def test_latency_negative_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "'latency_ms' must be non-negative"):
            parse_samples([rec(1, -0.5)])

    def test_timed_out_must_be_bool(self):
        with self.assertRaisesRegex(RouteLatencyError, "'timed_out' must be a boolean"):
            parse_samples([rec(1, 2, 1)])

    def test_error_does_not_echo_input_value(self):
        with self.assertRaises(RouteLatencyError) as ctx:
            parse_samples([rec(1, "secret-token-123")])
        self.assertNotIn("secret-token-123", str(ctx.exception))

    def test_first_malformed_record_reported_by_index(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 2"):
            parse_samples([rec(1, 1), rec(2, 2), rec(3, -1)])


class TestTimeoutRate(unittest.TestCase):
    def test_empty_is_zero(self):
        self.assertEqual(timeout_rate([]), 0.0)

    def test_fraction_of_timeouts(self):
        self.assertEqual(timeout_rate([smp(1, 1, True), smp(2, 1), smp(3, 1), smp(4, 1, True)]), 0.5)

    def test_all_timeouts_is_one(self):
        self.assertEqual(timeout_rate([smp(1, 1, True)]), 1.0)

    def test_no_timeouts_is_zero(self):
        self.assertEqual(timeout_rate([smp(1, 1)]), 0.0)


class TestSummarizeLatency(unittest.TestCase):
    def test_empty_report(self):
        report = summarize_latency([])
        self.assertEqual(report.sample_count, 0)
        self.assertIsNone(report.p50_ms)
        self.assertIsNone(report.p95_ms)
        self.assertIsNone(report.p99_ms)
        self.assertEqual(report.timeout_count, 0)
        self.assertEqual(report.timeout_rate, 0.0)

    def test_full_report(self):
        samples = [smp(i, i, i % 10 == 0) for i in range(1, 101)]
        report = summarize_latency(samples)
        self.assertEqual(report.sample_count, 100)
        self.assertEqual(report.p50_ms, 50)
        self.assertEqual(report.p95_ms, 95)
        self.assertEqual(report.p99_ms, 99)
        self.assertEqual(report.timeout_count, 10)
        self.assertEqual(report.timeout_rate, 0.1)

    def test_report_is_frozen(self):
        report = summarize_latency([smp(1, 1)])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.p50_ms = 3

    def test_report_independent_of_input_order(self):
        a = summarize_latency([smp(1, 5), smp(2, 1), smp(3, 9, True)])
        b = summarize_latency([smp(3, 9, True), smp(1, 5), smp(2, 1)])
        self.assertEqual(a, b)


class TestSlidingWindowBreaches(unittest.TestCase):
    def test_empty_samples_give_no_windows(self):
        self.assertEqual(
            sliding_window_breaches([], window_s=10, p95_threshold_ms=100), ()
        )

    def test_windows_start_at_each_distinct_timestamp(self):
        result = sliding_window_breaches(
            [smp(0, 1), smp(0, 2), smp(5, 3)], window_s=10, p95_threshold_ms=100
        )
        self.assertEqual([w.start_s for w in result], [0.0, 5.0])
        self.assertEqual([w.end_s for w in result], [10.0, 15.0])
        self.assertEqual([w.sample_count for w in result], [3, 1])

    def test_window_end_is_exclusive(self):
        result = sliding_window_breaches(
            [smp(0, 1), smp(10, 500)], window_s=10, p95_threshold_ms=100
        )
        self.assertEqual(result[0].sample_count, 1)
        self.assertFalse(result[0].breached)

    def test_latency_breach_when_p95_exceeds_threshold(self):
        samples = [smp(0, 10) for _ in range(18)] + [smp(0, 500), smp(0, 500)]
        result = sliding_window_breaches(samples, window_s=5, p95_threshold_ms=100)
        self.assertEqual(result[0].p95_ms, 500)
        self.assertTrue(result[0].breached)

    def test_p95_equal_to_threshold_is_not_breach(self):
        result = sliding_window_breaches([smp(0, 100)], window_s=5, p95_threshold_ms=100)
        self.assertFalse(result[0].breached)

    def test_timeout_breach_when_rate_exceeds_maximum(self):
        samples = [smp(0, 1, True), smp(0, 1)]
        result = sliding_window_breaches(
            samples, window_s=5, p95_threshold_ms=1000, max_timeout_rate=0.4
        )
        self.assertEqual(result[0].timeout_rate, 0.5)
        self.assertTrue(result[0].breached)

    def test_timeout_rate_equal_to_maximum_not_breach(self):
        samples = [smp(0, 1, True), smp(0, 1)]
        result = sliding_window_breaches(
            samples, window_s=5, p95_threshold_ms=1000, max_timeout_rate=0.5
        )
        self.assertFalse(result[0].breached)

    def test_default_max_timeout_rate_never_breaches_on_timeouts(self):
        result = sliding_window_breaches([smp(0, 1, True)], window_s=5, p95_threshold_ms=1000)
        self.assertFalse(result[0].breached)

    def test_overlapping_windows_share_samples(self):
        result = sliding_window_breaches(
            [smp(0, 1), smp(4, 1), smp(8, 1)], window_s=5, p95_threshold_ms=100
        )
        self.assertEqual([w.sample_count for w in result], [2, 2, 1])

    def test_window_without_samples_not_produced(self):
        result = sliding_window_breaches(
            [smp(0, 1), smp(100, 1)], window_s=5, p95_threshold_ms=100
        )
        self.assertEqual([w.start_s for w in result], [0.0, 100.0])

    def test_breach_result_fields(self):
        result = sliding_window_breaches([smp(2, 7)], window_s=3, p95_threshold_ms=100)
        w = result[0]
        self.assertEqual((w.start_s, w.end_s, w.sample_count, w.p95_ms), (2.0, 5.0, 1, 7.0))
        self.assertFalse(w.breached)

    def test_input_order_does_not_change_output(self):
        a = sliding_window_breaches([smp(5, 1), smp(0, 900)], window_s=3, p95_threshold_ms=100)
        b = sliding_window_breaches([smp(0, 900), smp(5, 1)], window_s=3, p95_threshold_ms=100)
        self.assertEqual(a, b)

    def test_window_must_be_positive(self):
        with self.assertRaisesRegex(RouteLatencyError, "'window_s' must be a finite positive number"):
            sliding_window_breaches([smp(0, 1)], window_s=0, p95_threshold_ms=1)

    def test_window_negative_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "'window_s'"):
            sliding_window_breaches([smp(0, 1)], window_s=-1, p95_threshold_ms=1)

    def test_window_nan_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "'window_s'"):
            sliding_window_breaches([smp(0, 1)], window_s=float("nan"), p95_threshold_ms=1)

    def test_window_non_number_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "'window_s' must be a number"):
            sliding_window_breaches([smp(0, 1)], window_s="5", p95_threshold_ms=1)

    def test_window_bool_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "'window_s' must be a number"):
            sliding_window_breaches([smp(0, 1)], window_s=True, p95_threshold_ms=1)

    def test_threshold_negative_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "'p95_threshold_ms'"):
            sliding_window_breaches([smp(0, 1)], window_s=5, p95_threshold_ms=-1)

    def test_threshold_infinite_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "'p95_threshold_ms'"):
            sliding_window_breaches([smp(0, 1)], window_s=5, p95_threshold_ms=float("inf"))

    def test_threshold_zero_allowed(self):
        result = sliding_window_breaches([smp(0, 1)], window_s=5, p95_threshold_ms=0)
        self.assertTrue(result[0].breached)

    def test_max_timeout_rate_above_one_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "at most 1"):
            sliding_window_breaches(
                [smp(0, 1)], window_s=5, p95_threshold_ms=1, max_timeout_rate=1.5
            )

    def test_max_timeout_rate_negative_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "'max_timeout_rate'"):
            sliding_window_breaches(
                [smp(0, 1)], window_s=5, p95_threshold_ms=1, max_timeout_rate=-0.1
            )

    def test_raw_mapping_rejected_as_sample(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: must be a LatencySample"):
            sliding_window_breaches([rec(0, 1)], window_s=5, p95_threshold_ms=1)


if __name__ == "__main__":
    unittest.main()
