import dataclasses
import unittest

from repo_ready.d28a_route_latency_088 import (
    LatencySummary,
    RouteLatencyError,
    RouteSample,
    WindowIndicator,
    parse_samples,
    percentile,
    sliding_window_indicators,
    summarize,
)


def rec(ts: object, latency: object, timed_out: object = None) -> dict:
    record = {"timestamp": ts, "latency_ms": latency}
    if timed_out is not None:
        record["timed_out"] = timed_out
    return record


RECORDS = [rec(float(i), float(i * 10)) for i in range(1, 21)]  # latencies 10..200


class TestPercentile(unittest.TestCase):
    def test_nearest_rank_p50(self) -> None:
        self.assertEqual(percentile([1, 2, 3, 4], 50), 2.0)

    def test_nearest_rank_p95_of_twenty_is_exact(self) -> None:
        self.assertEqual(percentile(list(range(1, 21)), 95), 19.0)

    def test_p99_of_hundred(self) -> None:
        self.assertEqual(percentile(list(range(1, 101)), 99), 99.0)

    def test_single_value_all_percentiles(self) -> None:
        for pct in (0.5, 50, 99, 100):
            self.assertEqual(percentile([7.5], pct), 7.5)

    def test_unsorted_input_is_sorted(self) -> None:
        self.assertEqual(percentile([9, 1, 5], 100), 9.0)
        self.assertEqual(percentile([9, 1, 5], 50), 5.0)

    def test_tiny_percentile_returns_minimum(self) -> None:
        self.assertEqual(percentile([3, 1, 2], 0.001), 1.0)

    def test_percentile_result_is_observed_value(self) -> None:
        values = [0.1, 0.7, 2.3, 9.9]
        self.assertIn(percentile(values, 73), values)

    def test_empty_values_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "no values"):
            percentile([], 50)

    def test_zero_percentile_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, r"\(0, 100\]"):
            percentile([1.0], 0)

    def test_percentile_above_100_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, r"\(0, 100\]"):
            percentile([1.0], 100.5)

    def test_non_numeric_percentile_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "percentile must be a number"):
            percentile([1.0], "50")

    def test_bool_percentile_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "percentile must be a number"):
            percentile([1.0], True)

    def test_nan_value_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "value 1 must be a finite number"):
            percentile([1.0, float("nan")], 50)

    def test_string_values_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "sequence of numbers"):
            percentile("abc", 50)  # type: ignore[arg-type]


class TestParseSamples(unittest.TestCase):
    def test_parses_and_sorts_deterministically(self) -> None:
        out = parse_samples([rec(2, 5), rec(1, 9, True), rec(1, 3)])
        self.assertEqual(
            out,
            (
                RouteSample(1.0, 3.0, False),
                RouteSample(1.0, 9.0, True),
                RouteSample(2.0, 5.0, False),
            ),
        )

    def test_order_of_input_does_not_change_output(self) -> None:
        a = parse_samples(RECORDS)
        b = parse_samples(list(reversed(RECORDS)))
        self.assertEqual(a, b)

    def test_timed_out_defaults_false(self) -> None:
        self.assertFalse(parse_samples([rec(0, 1)])[0].timed_out)

    def test_empty_iterable_gives_empty_tuple(self) -> None:
        self.assertEqual(parse_samples([]), ())

    def test_generator_input_accepted(self) -> None:
        self.assertEqual(len(parse_samples(r for r in RECORDS)), 20)

    def test_zero_boundary_values_accepted(self) -> None:
        out = parse_samples([rec(0, 0)])
        self.assertEqual(out, (RouteSample(0.0, 0.0, False),))

    def test_non_mapping_record_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "sample 1: record must be a mapping"):
            parse_samples([rec(0, 1), [0, 1]])

    def test_string_records_container_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "iterable of mappings"):
            parse_samples({"timestamp": 0, "latency_ms": 1})  # type: ignore[arg-type]

    def test_non_iterable_records_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "iterable of mappings"):
            parse_samples(5)  # type: ignore[arg-type]

    def test_missing_timestamp_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: missing field timestamp"):
            parse_samples([{"latency_ms": 1}])

    def test_missing_latency_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: missing field latency_ms"):
            parse_samples([{"timestamp": 1}])

    def test_unknown_field_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "unknown field\\(s\\): route"):
            parse_samples([{"timestamp": 1, "latency_ms": 1, "route": "/x"}])

    def test_string_timestamp_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: timestamp must be a number"):
            parse_samples([rec("1", 1)])

    def test_bool_latency_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: latency_ms must be a number"):
            parse_samples([rec(1, True)])

    def test_nan_latency_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: latency_ms must be finite"):
            parse_samples([rec(1, float("nan"))])

    def test_infinite_timestamp_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: timestamp must be finite"):
            parse_samples([rec(float("inf"), 1)])

    def test_negative_latency_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "sample 2: latency_ms must be non-negative"):
            parse_samples([rec(0, 1), rec(1, 2), rec(2, -0.5)])

    def test_negative_timestamp_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "timestamp must be non-negative"):
            parse_samples([rec(-1, 1)])

    def test_non_bool_timed_out_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "timed_out must be a bool"):
            parse_samples([rec(0, 1, "yes")])

    def test_int_timed_out_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "timed_out must be a bool"):
            parse_samples([rec(0, 1, 1)])

    def test_error_message_does_not_echo_value(self) -> None:
        with self.assertRaises(RouteLatencyError) as ctx:
            parse_samples([rec(0, "secret-value-123")])
        self.assertNotIn("secret-value-123", str(ctx.exception))


class TestSummarize(unittest.TestCase):
    def test_happy_path_percentiles(self) -> None:
        summary = summarize(RECORDS)
        self.assertEqual(summary.count, 20)
        self.assertEqual(summary.p50_ms, 100.0)
        self.assertEqual(summary.p95_ms, 190.0)
        self.assertEqual(summary.p99_ms, 200.0)

    def test_timeout_rate(self) -> None:
        records = [rec(0, 1, True), rec(1, 2), rec(2, 3, False), rec(3, 4, True)]
        summary = summarize(records)
        self.assertEqual(summary.timeout_count, 2)
        self.assertEqual(summary.timeout_rate, 0.5)

    def test_no_timeouts_rate_zero(self) -> None:
        self.assertEqual(summarize(RECORDS).timeout_rate, 0.0)

    def test_empty_input_yields_none_percentiles(self) -> None:
        summary = summarize([])
        self.assertEqual(summary, LatencySummary(0, None, None, None, 0, 0.0))

    def test_accepts_route_samples(self) -> None:
        samples = parse_samples(RECORDS)
        self.assertEqual(summarize(samples), summarize(RECORDS))

    def test_summary_is_frozen(self) -> None:
        summary = summarize(RECORDS)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            summary.count = 0  # type: ignore[misc]

    def test_invalid_record_propagates(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "sample 0"):
            summarize([{"timestamp": 0}])

    def test_non_iterable_samples_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "samples must be an iterable"):
            summarize(42)  # type: ignore[arg-type]

    def test_generator_samples_are_not_consumed_twice(self) -> None:
        summary = summarize(r for r in RECORDS)
        self.assertEqual(summary.count, 20)


class TestSlidingWindow(unittest.TestCase):
    def test_one_indicator_per_distinct_timestamp(self) -> None:
        records = [rec(0, 10), rec(0, 20), rec(5, 30)]
        out = sliding_window_indicators(records, window_s=10, threshold_ms=100)
        self.assertEqual([w.end_timestamp for w in out], [0.0, 5.0])
        self.assertEqual(out[0].sample_count, 2)
        self.assertEqual(out[1].sample_count, 3)

    def test_window_bounds_are_half_open(self) -> None:
        # Window ending at 10 with width 10 covers (0, 10]; the sample at 0 is excluded.
        records = [rec(0, 1000), rec(10, 5)]
        out = sliding_window_indicators(records, window_s=10, threshold_ms=100)
        self.assertEqual(out[1].sample_count, 1)
        self.assertFalse(out[1].breached)

    def test_sample_at_window_start_excluded_and_end_included(self) -> None:
        records = [rec(1, 500), rec(2, 5)]
        out = sliding_window_indicators(records, window_s=1, threshold_ms=100)
        # Window ending at 2 covers (1, 2], so the sample at 1 is excluded.
        self.assertEqual(out[1].sample_count, 1)
        self.assertEqual(out[1].percentile_ms, 5.0)

    def test_breach_when_percentile_exceeds_threshold(self) -> None:
        records = [rec(float(i), float(i)) for i in range(1, 21)]  # 1..20 ms
        out = sliding_window_indicators(records, window_s=100, threshold_ms=18, pct=95)
        self.assertEqual(out[-1].percentile_ms, 19.0)
        self.assertTrue(out[-1].breached)

    def test_equal_to_threshold_is_not_breach(self) -> None:
        records = [rec(0, 50.0)]
        out = sliding_window_indicators(records, window_s=1, threshold_ms=50.0)
        self.assertFalse(out[0].breached)

    def test_window_timeout_rate(self) -> None:
        records = [rec(0, 1, True), rec(1, 1), rec(2, 1, True), rec(3, 1)]
        out = sliding_window_indicators(records, window_s=1.5, threshold_ms=100)
        self.assertEqual(out[-1].sample_count, 2)
        self.assertEqual(out[-1].timeout_rate, 0.5)

    def test_empty_input_gives_no_indicators(self) -> None:
        self.assertEqual(sliding_window_indicators([], window_s=1, threshold_ms=1), ())

    def test_output_independent_of_input_order(self) -> None:
        a = sliding_window_indicators(RECORDS, window_s=5, threshold_ms=120)
        b = sliding_window_indicators(list(reversed(RECORDS)), window_s=5, threshold_ms=120)
        self.assertEqual(a, b)

    def test_indicator_type(self) -> None:
        out = sliding_window_indicators([rec(0, 1)], window_s=1, threshold_ms=0)
        self.assertIsInstance(out[0], WindowIndicator)
        self.assertTrue(out[0].breached)

    def test_zero_threshold_allowed(self) -> None:
        out = sliding_window_indicators([rec(0, 0)], window_s=1, threshold_ms=0)
        self.assertFalse(out[0].breached)

    def test_zero_window_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "window_s must be"):
            sliding_window_indicators([rec(0, 1)], window_s=0, threshold_ms=1)

    def test_negative_window_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "window_s must be"):
            sliding_window_indicators([rec(0, 1)], window_s=-1, threshold_ms=1)

    def test_non_finite_window_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "window_s must be"):
            sliding_window_indicators([rec(0, 1)], window_s=float("inf"), threshold_ms=1)

    def test_bool_window_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "window_s must be"):
            sliding_window_indicators([rec(0, 1)], window_s=True, threshold_ms=1)

    def test_negative_threshold_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "threshold_ms must be"):
            sliding_window_indicators([rec(0, 1)], window_s=1, threshold_ms=-1)

    def test_nan_threshold_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "threshold_ms must be"):
            sliding_window_indicators([rec(0, 1)], window_s=1, threshold_ms=float("nan"))

    def test_invalid_pct_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, r"\(0, 100\]"):
            sliding_window_indicators([rec(0, 1)], window_s=1, threshold_ms=1, pct=0)

    def test_malformed_sample_rejected(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "sample 0"):
            sliding_window_indicators([{"timestamp": 0, "latency_ms": -1}], window_s=1, threshold_ms=1)


class TestRouteSample(unittest.TestCase):
    def test_sample_ordering_is_by_timestamp_then_latency(self) -> None:
        a = RouteSample(1.0, 5.0)
        b = RouteSample(1.0, 6.0)
        c = RouteSample(0.5, 100.0)
        self.assertEqual(sorted([b, a, c]), [c, a, b])


if __name__ == "__main__":
    unittest.main()
