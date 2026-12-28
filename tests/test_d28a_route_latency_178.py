import dataclasses
import math
import unittest

from repo_ready.d28a_route_latency_178 import (
    LatencySample,
    LatencySummary,
    RouteLatencyError,
    WindowIndicator,
    analyze_route_latency,
    parse_samples,
    percentile,
    sliding_windows,
    summarize,
)


def record(ts: float, ms: float, timed_out: bool = False) -> dict:
    return {"timestamp_s": ts, "latency_ms": ms, "timed_out": timed_out}


class TestPercentile(unittest.TestCase):
    def test_nearest_rank_on_one_to_hundred(self) -> None:
        values = list(range(100, 0, -1))
        self.assertEqual(percentile(values, 50), 50)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile(values, 99), 99)
        self.assertEqual(percentile(values, 100), 100)

    def test_result_is_an_observed_value(self) -> None:
        values = [10.0, 20.0, 30.0]
        self.assertEqual(percentile(values, 50), 20.0)
        self.assertEqual(percentile(values, 95), 30.0)
        self.assertEqual(percentile(values, 1), 10.0)

    def test_single_value(self) -> None:
        self.assertEqual(percentile([7.5], 99), 7.5)

    def test_invalid_arguments(self) -> None:
        cases = [
            ([], 50, "values must not be empty"),
            ([1.0], 0, "q must be positive"),
            ([1.0], 100.5, "q must be at most 100"),
            ([1.0], math.nan, "q must be finite"),
            ([1.0], True, "q must be a number"),
            ([1.0], "50", "q must be a number"),
        ]
        for values, q, message in cases:
            with self.subTest(q=q), self.assertRaises(RouteLatencyError) as ctx:
                percentile(values, q)
            self.assertEqual(str(ctx.exception), message)


class TestParseSamples(unittest.TestCase):
    def test_sorted_and_defaults(self) -> None:
        samples = parse_samples(
            [record(2, 5.0), {"timestamp_s": 1, "latency_ms": 9}, record(1, 3.0, True)]
        )
        self.assertEqual(
            samples,
            (
                LatencySample(1.0, 3.0, True),
                LatencySample(1.0, 9.0, False),
                LatencySample(2.0, 5.0, False),
            ),
        )
        self.assertIsInstance(samples[1].latency_ms, float)

    def test_empty_and_zero_boundaries(self) -> None:
        self.assertEqual(parse_samples([]), ())
        self.assertEqual(parse_samples([record(0, 0)]), (LatencySample(0.0, 0.0),))

    def test_samples_are_frozen(self) -> None:
        sample = parse_samples([record(0, 1)])[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            sample.latency_ms = 2.0  # type: ignore[misc]

    def test_does_not_mutate_input(self) -> None:
        records = [record(2, 1), record(1, 1)]
        snapshot = [dict(r) for r in records]
        parse_samples(records)
        self.assertEqual(records, snapshot)

    def test_malformed_records(self) -> None:
        cases = [
            ("not a list", "records must be a sequence of mappings"),
            (None, "records must be a sequence of mappings"),
            ([["x"]], "record 0 must be a mapping"),
            ([record(0, 1), {"latency_ms": 1}], "record 1 is missing timestamp_s"),
            ([{"timestamp_s": 0}], "record 0 is missing latency_ms"),
            ([record(-1, 1)], "record 0 timestamp_s must be non-negative"),
            ([record(0, -0.5)], "record 0 latency_ms must be non-negative"),
            ([record(math.inf, 1)], "record 0 timestamp_s must be finite"),
            ([record(0, math.nan)], "record 0 latency_ms must be finite"),
            ([record(0, "12")], "record 0 latency_ms must be a number"),
            ([record(True, 1)], "record 0 timestamp_s must be a number"),
            ([{"timestamp_s": 0, "latency_ms": 1, "timed_out": 1}],
             "record 0 timed_out must be a boolean"),
        ]
        for records, message in cases:
            with self.subTest(message=message), self.assertRaises(RouteLatencyError) as ctx:
                parse_samples(records)  # type: ignore[arg-type]
            self.assertEqual(str(ctx.exception), message)

    def test_error_does_not_echo_values(self) -> None:
        with self.assertRaises(RouteLatencyError) as ctx:
            parse_samples([record(0, "hunter2")])
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)


class TestSummarize(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(summarize(()), LatencySummary(0, 0, 0.0, None, None, None))

    def test_percentiles_and_timeouts(self) -> None:
        samples = parse_samples(
            [record(i, float(i), timed_out=i > 95) for i in range(1, 101)]
        )
        self.assertEqual(summarize(samples), LatencySummary(100, 5, 0.05, 50.0, 95.0, 99.0))

    def test_small_sample_tail_is_max(self) -> None:
        summary = summarize(parse_samples([record(0, 10), record(1, 200), record(2, 30)]))
        self.assertEqual((summary.p50_ms, summary.p95_ms, summary.p99_ms), (30.0, 200.0, 200.0))
        self.assertEqual(summary.timeout_rate, 0.0)


class TestSlidingWindows(unittest.TestCase):
    def test_window_excludes_left_edge(self) -> None:
        samples = parse_samples([record(0, 100), record(5, 10), record(10, 10)])
        windows = sliding_windows(samples, window_s=5, p95_threshold_ms=50)
        self.assertEqual(
            windows,
            (
                WindowIndicator(0.0, 1, 100.0, 0.0, True, False),
                WindowIndicator(5.0, 1, 10.0, 0.0, False, False),
                WindowIndicator(10.0, 1, 10.0, 0.0, False, False),
            ),
        )

    def test_one_window_per_distinct_timestamp(self) -> None:
        samples = parse_samples([record(1, 10), record(1, 90), record(2, 20)])
        windows = sliding_windows(samples, window_s=10, p95_threshold_ms=90)
        self.assertEqual([(w.end_s, w.sample_count, w.p95_ms) for w in windows],
                         [(1.0, 2, 90.0), (2.0, 3, 90.0)])
        # Equal to the threshold is not a breach.
        self.assertFalse(any(w.breached for w in windows))

    def test_timeout_breach_and_min_samples(self) -> None:
        samples = parse_samples(
            [record(0, 10, True), record(1, 10), record(2, 10, True), record(3, 10)]
        )
        windows = sliding_windows(
            samples, window_s=3, p95_threshold_ms=1000, max_timeout_rate=0.5, min_samples=2
        )
        self.assertEqual(
            [(w.end_s, w.timeout_rate, w.timeout_breached) for w in windows],
            [
                (0.0, 1.0, False),  # below min_samples
                (1.0, 0.5, False),  # equal to the limit
                (2.0, 2 / 3, True),
                (3.0, 1 / 3, False),
            ],
        )
        self.assertEqual([w.breached for w in windows], [False, False, True, False])

    def test_empty_samples(self) -> None:
        self.assertEqual(sliding_windows((), window_s=1, p95_threshold_ms=1), ())

    def test_order_independent(self) -> None:
        samples = list(parse_samples([record(i % 7, (i * 37) % 101) for i in range(30)]))
        expected = sliding_windows(samples, window_s=3, p95_threshold_ms=80)
        self.assertEqual(
            sliding_windows(samples[::-1], window_s=3, p95_threshold_ms=80), expected
        )

    def test_invalid_parameters(self) -> None:
        samples = parse_samples([record(0, 1)])
        cases = [
            ({"window_s": 0, "p95_threshold_ms": 1}, "window_s must be positive"),
            ({"window_s": math.inf, "p95_threshold_ms": 1}, "window_s must be finite"),
            ({"window_s": 1, "p95_threshold_ms": -1}, "p95_threshold_ms must be non-negative"),
            ({"window_s": 1, "p95_threshold_ms": None}, "p95_threshold_ms must be a number"),
            ({"window_s": 1, "p95_threshold_ms": 1, "max_timeout_rate": 1.5},
             "max_timeout_rate must be at most 1"),
            ({"window_s": 1, "p95_threshold_ms": 1, "max_timeout_rate": -0.1},
             "max_timeout_rate must be non-negative"),
            ({"window_s": 1, "p95_threshold_ms": 1, "min_samples": 0},
             "min_samples must be a positive integer"),
            ({"window_s": 1, "p95_threshold_ms": 1, "min_samples": 2.0},
             "min_samples must be a positive integer"),
            ({"window_s": 1, "p95_threshold_ms": 1, "min_samples": True},
             "min_samples must be a positive integer"),
        ]
        for kwargs, message in cases:
            with self.subTest(message=message), self.assertRaises(RouteLatencyError) as ctx:
                sliding_windows(samples, **kwargs)  # type: ignore[arg-type]
            self.assertEqual(str(ctx.exception), message)


class TestAnalyzeRouteLatency(unittest.TestCase):
    def test_end_to_end(self) -> None:
        records = [record(3, 400, True), record(1, 100), record(2, 120)]
        report = analyze_route_latency(records, window_s=2, p95_threshold_ms=300)
        self.assertEqual(report.summary, LatencySummary(3, 1, 1 / 3, 120.0, 400.0, 400.0))
        self.assertEqual([w.end_s for w in report.windows], [1.0, 2.0, 3.0])
        self.assertEqual([w.latency_breached for w in report.windows], [False, False, True])
        self.assertEqual(report.breach_count, 1)

    def test_empty_records(self) -> None:
        report = analyze_route_latency([], window_s=60, p95_threshold_ms=250)
        self.assertEqual(report.summary.count, 0)
        self.assertEqual(report.windows, ())
        self.assertEqual(report.breach_count, 0)

    def test_validates_records_before_parameters(self) -> None:
        with self.assertRaises(RouteLatencyError) as ctx:
            analyze_route_latency([{}], window_s=0, p95_threshold_ms=1)
        self.assertEqual(str(ctx.exception), "record 0 is missing timestamp_s")

    def test_deterministic(self) -> None:
        records = [record(i // 3, (i * 53) % 97, i % 5 == 0) for i in range(40)]
        first = analyze_route_latency(records, window_s=4, p95_threshold_ms=90)
        self.assertEqual(first, analyze_route_latency(records[::-1], window_s=4, p95_threshold_ms=90))


if __name__ == "__main__":
    unittest.main()
