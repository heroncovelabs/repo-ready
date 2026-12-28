import dataclasses
import unittest

from repo_ready.d28a_route_latency_038 import (
    LatencyReport,
    LatencySample,
    RouteLatencyError,
    WindowIndicator,
    analyze_route_latency,
    nearest_rank_percentile,
    normalize_samples,
)


def s(t, lat, timed_out=None):
    rec = {"timestamp_s": t, "latency_ms": lat}
    if timed_out is not None:
        rec["timed_out"] = timed_out
    return rec


def hundred():
    # latencies 1..100 ms, one per second
    return [s(float(i), float(i)) for i in range(1, 101)]


class TestNearestRankPercentile(unittest.TestCase):
    def test_p50_p95_p99_on_hundred_values(self):
        vals = [float(i) for i in range(1, 101)]
        self.assertEqual(nearest_rank_percentile(vals, 50), 50.0)
        self.assertEqual(nearest_rank_percentile(vals, 95), 95.0)
        self.assertEqual(nearest_rank_percentile(vals, 99), 99.0)

    def test_single_value(self):
        self.assertEqual(nearest_rank_percentile([7.0], 99), 7.0)

    def test_rank_rounds_up(self):
        # n=4: p50 rank = ceil(2) = 2 -> index 1; p51 rank = ceil(2.04) = 3
        vals = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(nearest_rank_percentile(vals, 50), 2.0)
        self.assertEqual(nearest_rank_percentile(vals, 51), 3.0)

    def test_percentile_one_returns_minimum(self):
        self.assertEqual(nearest_rank_percentile([3.0, 9.0], 1), 3.0)

    def test_percentile_bounds_rejected(self):
        for bad in (0, 101, -5):
            with self.subTest(bad=bad), self.assertRaises(RouteLatencyError):
                nearest_rank_percentile([1.0], bad)

    def test_percentile_must_be_int(self):
        with self.assertRaises(RouteLatencyError):
            nearest_rank_percentile([1.0], 50.0)  # type: ignore[arg-type]
        with self.assertRaises(RouteLatencyError):
            nearest_rank_percentile([1.0], True)  # type: ignore[arg-type]

    def test_empty_sequence_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "empty"):
            nearest_rank_percentile([], 50)


class TestEmptyInput(unittest.TestCase):
    def test_empty_samples_yield_empty_report(self):
        report = analyze_route_latency([], threshold_ms=100)
        self.assertEqual(report.sample_count, 0)
        self.assertEqual(report.timeout_count, 0)
        self.assertEqual(report.timeout_rate, 0.0)
        self.assertIsNone(report.p50_ms)
        self.assertIsNone(report.p95_ms)
        self.assertIsNone(report.p99_ms)
        self.assertEqual(report.windows, ())
        self.assertEqual(report.breach_count, 0)

    def test_empty_tuple_accepted(self):
        self.assertEqual(analyze_route_latency((), threshold_ms=0).sample_count, 0)


class TestPercentilesAndTimeouts(unittest.TestCase):
    def test_percentiles_over_all_samples(self):
        report = analyze_route_latency(hundred(), threshold_ms=1000)
        self.assertEqual((report.p50_ms, report.p95_ms, report.p99_ms), (50.0, 95.0, 99.0))
        self.assertEqual(report.sample_count, 100)

    def test_percentiles_independent_of_input_order(self):
        forward = analyze_route_latency(hundred(), threshold_ms=1000)
        backward = analyze_route_latency(list(reversed(hundred())), threshold_ms=1000)
        self.assertEqual(forward, backward)

    def test_timeout_rate_counts_timed_out_samples(self):
        recs = [s(1, 10, True), s(2, 20), s(3, 30), s(4, 40, False)]
        report = analyze_route_latency(recs, threshold_ms=1000)
        self.assertEqual(report.timeout_count, 1)
        self.assertEqual(report.timeout_rate, 0.25)

    def test_timed_out_defaults_to_false(self):
        report = analyze_route_latency([s(1, 10), s(2, 20)], threshold_ms=1000)
        self.assertEqual(report.timeout_count, 0)
        self.assertEqual(report.timeout_rate, 0.0)

    def test_timeouts_still_contribute_latency(self):
        report = analyze_route_latency([s(1, 500, True)], threshold_ms=1000)
        self.assertEqual(report.p50_ms, 500.0)

    def test_report_is_frozen(self):
        report = analyze_route_latency([s(1, 1)], threshold_ms=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.sample_count = 3  # type: ignore[misc]


class TestWindows(unittest.TestCase):
    def test_one_window_per_distinct_timestamp_sorted(self):
        recs = [s(5, 1), s(1, 1), s(1, 2), s(3, 1)]
        report = analyze_route_latency(recs, threshold_ms=1000, window_s=10)
        self.assertEqual([w.window_end_s for w in report.windows], [1.0, 3.0, 5.0])

    def test_window_is_half_open_on_the_left(self):
        # window_s=10 ending at t=10 covers (0, 10]; sample at 0 excluded, at 10 included
        recs = [s(0, 999), s(10, 1)]
        report = analyze_route_latency(recs, threshold_ms=500, window_s=10)
        last = report.windows[-1]
        self.assertEqual(last.window_end_s, 10.0)
        self.assertEqual(last.sample_count, 1)
        self.assertEqual(last.p95_ms, 1.0)
        self.assertFalse(last.latency_breach)

    def test_window_includes_samples_inside_length(self):
        recs = [s(1, 1), s(5, 2), s(9, 3)]
        report = analyze_route_latency(recs, threshold_ms=1000, window_s=9)
        self.assertEqual(report.windows[-1].sample_count, 3)
        # window_s=8 at t=9 covers (1, 9], so the t=1 sample drops out
        report = analyze_route_latency(recs, threshold_ms=1000, window_s=8)
        self.assertEqual(report.windows[-1].sample_count, 2)

    def test_latency_breach_when_window_p95_exceeds_threshold(self):
        recs = [s(1, 10), s(2, 10), s(3, 900)]
        report = analyze_route_latency(recs, threshold_ms=500, window_s=60)
        w = report.windows[-1]
        self.assertEqual(w.p95_ms, 900.0)
        self.assertTrue(w.latency_breach)
        self.assertTrue(w.breached)
        self.assertEqual(report.breach_count, 1)
        self.assertEqual([w.breached for w in report.windows], [False, False, True])

    def test_p95_equal_to_threshold_is_not_a_breach(self):
        report = analyze_route_latency([s(1, 100)], threshold_ms=100)
        self.assertFalse(report.windows[0].latency_breach)

    def test_timeout_breach_when_window_rate_exceeds_limit(self):
        recs = [s(1, 1, True), s(2, 1), s(3, 1)]
        report = analyze_route_latency(recs, threshold_ms=1000, window_s=60, max_timeout_rate=0.2)
        w = report.windows[-1]
        self.assertAlmostEqual(w.timeout_rate, 1 / 3)
        self.assertTrue(w.timeout_breach)
        self.assertFalse(w.latency_breach)
        self.assertTrue(w.breached)

    def test_timeout_rate_equal_to_limit_is_not_a_breach(self):
        recs = [s(1, 1, True), s(2, 1)]
        report = analyze_route_latency(recs, threshold_ms=1000, max_timeout_rate=0.5)
        self.assertFalse(report.windows[-1].timeout_breach)

    def test_clean_window_not_breached(self):
        report = analyze_route_latency([s(1, 1), s(2, 2)], threshold_ms=10)
        self.assertEqual(report.breach_count, 0)
        self.assertFalse(any(w.breached for w in report.windows))

    def test_breach_count_counts_breached_windows(self):
        recs = [s(1, 1), s(100, 999), s(200, 1)]
        report = analyze_route_latency(recs, threshold_ms=10, window_s=5)
        self.assertEqual([w.breached for w in report.windows], [False, True, False])
        self.assertEqual(report.breach_count, 1)

    def test_window_dataclass_fields(self):
        report = analyze_route_latency([s(1, 5)], threshold_ms=10)
        self.assertIsInstance(report, LatencyReport)
        self.assertIsInstance(report.windows[0], WindowIndicator)


class TestNormalizeSamples(unittest.TestCase):
    def test_returns_sorted_typed_samples(self):
        out = normalize_samples([s(2, 1), s(1, 9, True), s(1, 3)])
        self.assertEqual(
            out,
            (
                LatencySample(1.0, 3.0, False),
                LatencySample(1.0, 9.0, True),
                LatencySample(2.0, 1.0, False),
            ),
        )

    def test_ints_are_converted_to_float(self):
        out = normalize_samples([{"timestamp_s": 1, "latency_ms": 2}])
        self.assertIsInstance(out[0].timestamp_s, float)
        self.assertIsInstance(out[0].latency_ms, float)

    def test_boundary_zero_values_accepted(self):
        out = normalize_samples([s(0, 0)])
        self.assertEqual(out[0], LatencySample(0.0, 0.0, False))

    def test_non_sequence_rejected(self):
        for bad in ("abc", b"abc", 5, None, {"timestamp_s": 1}):
            with self.subTest(bad=bad), self.assertRaisesRegex(RouteLatencyError, "sequence"):
                normalize_samples(bad)  # type: ignore[arg-type]

    def test_non_mapping_record_rejected_with_index(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 1: must be a mapping"):
            normalize_samples([s(1, 1), [1, 2]])  # type: ignore[list-item]

    def test_missing_timestamp_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: missing required key 'timestamp_s'"):
            normalize_samples([{"latency_ms": 1}])

    def test_missing_latency_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "missing required key 'latency_ms'"):
            normalize_samples([{"timestamp_s": 1}])

    def test_unknown_key_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "unknown key 'extra'"):
            normalize_samples([{"timestamp_s": 1, "latency_ms": 1, "extra": 1}])

    def test_non_numeric_value_rejected(self):
        for field in ("timestamp_s", "latency_ms"):
            rec = s(1, 1)
            rec[field] = "5"
            with self.subTest(field=field), self.assertRaisesRegex(RouteLatencyError, f"'{field}' must be a number"):
                normalize_samples([rec])

    def test_bool_value_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "'latency_ms' must be a number"):
            normalize_samples([s(1, True)])

    def test_nan_and_inf_rejected(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaisesRegex(RouteLatencyError, "must be finite"):
                normalize_samples([s(bad, 1)])
            with self.subTest(bad=bad), self.assertRaisesRegex(RouteLatencyError, "must be finite"):
                normalize_samples([s(1, bad)])

    def test_negative_values_rejected(self):
        with self.assertRaisesRegex(RouteLatencyError, "'timestamp_s' must be non-negative"):
            normalize_samples([s(-1, 1)])
        with self.assertRaisesRegex(RouteLatencyError, "'latency_ms' must be non-negative"):
            normalize_samples([s(1, -0.5)])

    def test_non_bool_timed_out_rejected(self):
        for bad in (1, "yes", None):
            rec = {"timestamp_s": 1, "latency_ms": 1, "timed_out": bad}
            with self.subTest(bad=bad), self.assertRaisesRegex(RouteLatencyError, "'timed_out' must be a bool"):
                normalize_samples([rec])

    def test_error_message_does_not_echo_values(self):
        with self.assertRaises(RouteLatencyError) as ctx:
            normalize_samples([s(1, "secret-value-123")])
        self.assertNotIn("secret-value-123", str(ctx.exception))


class TestAnalyzeParameterValidation(unittest.TestCase):
    def test_threshold_must_be_non_negative_finite(self):
        for bad in (-1, float("nan"), float("inf"), True, "10"):
            with self.subTest(bad=bad), self.assertRaisesRegex(RouteLatencyError, "threshold_ms"):
                analyze_route_latency([], threshold_ms=bad)  # type: ignore[arg-type]

    def test_threshold_zero_allowed(self):
        self.assertEqual(analyze_route_latency([s(1, 0)], threshold_ms=0).breach_count, 0)

    def test_window_must_be_positive_finite(self):
        for bad in (0, -1, float("nan"), float("inf"), False):
            with self.subTest(bad=bad), self.assertRaisesRegex(RouteLatencyError, "window_s"):
                analyze_route_latency([], threshold_ms=1, window_s=bad)  # type: ignore[arg-type]

    def test_max_timeout_rate_must_be_in_unit_interval(self):
        for bad in (-0.1, 1.1, float("nan"), True, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(RouteLatencyError, "max_timeout_rate"):
                analyze_route_latency([], threshold_ms=1, max_timeout_rate=bad)  # type: ignore[arg-type]

    def test_max_timeout_rate_bounds_allowed(self):
        analyze_route_latency([], threshold_ms=1, max_timeout_rate=0)
        analyze_route_latency([], threshold_ms=1, max_timeout_rate=1)

    def test_sample_error_propagates_from_analyze(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 0"):
            analyze_route_latency([{"timestamp_s": 1}], threshold_ms=1)

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(RouteLatencyError, ValueError))


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_identical(self):
        recs = [s(3, 40, True), s(1, 10), s(2, 900), s(2, 5)]
        a = analyze_route_latency(recs, threshold_ms=100, window_s=2, max_timeout_rate=0.1)
        b = analyze_route_latency(recs, threshold_ms=100, window_s=2, max_timeout_rate=0.1)
        self.assertEqual(a, b)

    def test_input_records_not_mutated(self):
        recs = [s(2, 1), s(1, 2, True)]
        before = [dict(r) for r in recs]
        analyze_route_latency(recs, threshold_ms=1)
        self.assertEqual(recs, before)


if __name__ == "__main__":
    unittest.main()
