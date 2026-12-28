import dataclasses
import math
import unittest

from repo_ready.d28a_route_latency_138 import (
    LatencySample,
    LatencySummary,
    RouteLatencyError,
    parse_samples,
    percentile,
    sliding_window_breaches,
    summarize_latency,
)


def samples_at(*pairs: tuple[float, float], timed_out: frozenset[int] = frozenset()) -> list:
    return [
        LatencySample(timestamp=t, latency_ms=ms, timed_out=i in timed_out)
        for i, (t, ms) in enumerate(pairs)
    ]


class TestPercentile(unittest.TestCase):
    def test_nearest_rank_on_one_to_hundred(self) -> None:
        values = list(range(100, 0, -1))
        self.assertEqual(percentile(values, 50), 50)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile(values, 99), 99)
        self.assertEqual(percentile(values, 100), 100)

    def test_small_sample_rounds_rank_up(self) -> None:
        values = [10.0, 20.0, 30.0, 40.0]
        self.assertEqual(percentile(values, 50), 20.0)
        self.assertEqual(percentile(values, 51), 30.0)
        self.assertEqual(percentile(values, 95), 40.0)

    def test_single_value_and_tiny_q(self) -> None:
        self.assertEqual(percentile([7.5], 0.001), 7.5)
        self.assertEqual(percentile([3, 1, 2], 0.001), 1)

    def test_exact_rank_without_float_drift(self) -> None:
        # 0.95 * 20 == 19 exactly in rational arithmetic, so rank 19 is used.
        self.assertEqual(percentile(range(1, 21), 95), 19)

    def test_invalid_inputs(self) -> None:
        cases = [
            ([], 50, "cannot compute a percentile of no values"),
            ([1], 0, "q must be in (0, 100], got 0"),
            ([1], 100.5, "q must be in (0, 100], got 100.5"),
            ([1], math.nan, "q must be finite, got nan"),
            ([1], True, "q must be a number, got bool"),
            ([1, "2"], 50, "value must be a number, got str"),
            ([1, math.inf], 50, "value must be finite, got inf"),
        ]
        for values, q, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(RouteLatencyError) as ctx:
                    percentile(values, q)
                self.assertEqual(str(ctx.exception), message)
                self.assertIsInstance(ctx.exception, ValueError)


class TestLatencySample(unittest.TestCase):
    def test_defaults_and_frozen(self) -> None:
        sample = LatencySample(1, 0)
        self.assertFalse(sample.timed_out)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            sample.latency_ms = 5  # type: ignore[misc]

    def test_invalid_fields(self) -> None:
        cases = [
            (("1", 5.0, False), "timestamp must be a number, got str"),
            ((math.nan, 5.0, False), "timestamp must be finite, got nan"),
            ((0.0, -0.5, False), "latency_ms must be >= 0, got -0.5"),
            ((0.0, None, False), "latency_ms must be a number, got NoneType"),
            ((0.0, True, False), "latency_ms must be a number, got bool"),
            ((0.0, 1.0, 1), "timed_out must be a bool, got int"),
        ]
        for args, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(RouteLatencyError) as ctx:
                    LatencySample(*args)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)


class TestParseSamples(unittest.TestCase):
    def test_parses_records_in_input_order(self) -> None:
        records = [
            {"timestamp": 2, "latency_ms": 15.5, "timed_out": True},
            {"timestamp": 1.0, "latency_ms": 3},
        ]
        self.assertEqual(
            parse_samples(records),
            (LatencySample(2, 15.5, True), LatencySample(1.0, 3, False)),
        )

    def test_empty_records(self) -> None:
        self.assertEqual(parse_samples([]), ())

    def test_malformed_records(self) -> None:
        cases = [
            (["nope"], "record 0 must be a mapping, got str"),
            ([{"timestamp": 1, "latency_ms": 1}, {}], "record 1 is missing timestamp, latency_ms"),
            ([{"timestamp": 1}], "record 0 is missing latency_ms"),
            (
                [{"timestamp": 1, "latency_ms": -1}],
                "record 0: latency_ms must be >= 0, got -1",
            ),
            (
                [{"timestamp": 1, "latency_ms": 1, "timed_out": "yes"}],
                "record 0: timed_out must be a bool, got str",
            ),
        ]
        for records, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(RouteLatencyError) as ctx:
                    parse_samples(records)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)


class TestSummarizeLatency(unittest.TestCase):
    def test_summary_with_timeouts(self) -> None:
        samples = [LatencySample(i, float(i + 1), timed_out=i >= 98) for i in range(100)]
        self.assertEqual(
            summarize_latency(samples),
            LatencySummary(
                count=100,
                p50_ms=50.0,
                p95_ms=95.0,
                p99_ms=99.0,
                timeout_count=2,
                timeout_rate=0.02,
            ),
        )

    def test_empty_input(self) -> None:
        self.assertEqual(summarize_latency([]), LatencySummary(0, None, None, None, 0, 0.0))

    def test_order_independent(self) -> None:
        samples = samples_at((3, 30), (1, 10), (2, 20), timed_out=frozenset({0}))
        self.assertEqual(summarize_latency(samples), summarize_latency(reversed(samples)))

    def test_accepts_generator(self) -> None:
        summary = summarize_latency(LatencySample(i, 5.0) for i in range(3))
        self.assertEqual((summary.count, summary.p99_ms), (3, 5.0))

    def test_rejects_non_sample(self) -> None:
        with self.assertRaises(RouteLatencyError) as ctx:
            summarize_latency([LatencySample(0, 1), {"timestamp": 0}])  # type: ignore[list-item]
        self.assertEqual(str(ctx.exception), "sample 1 must be a LatencySample, got dict")


class TestSlidingWindowBreaches(unittest.TestCase):
    def test_tumbling_windows_and_breaches(self) -> None:
        samples = samples_at(
            (0, 10), (5, 20), (10, 500), (12, 30), (25, 15), timed_out=frozenset({3})
        )
        windows = sliding_window_breaches(
            samples, 10, 10, p95_threshold_ms=100, timeout_rate_threshold=0.25
        )
        self.assertEqual([(w.start, w.end) for w in windows], [(0, 10), (10, 20), (20, 30)])
        self.assertEqual([w.summary.count for w in windows], [2, 2, 1])
        self.assertEqual([w.summary.p95_ms for w in windows], [20, 500, 15])
        self.assertEqual([w.latency_breached for w in windows], [False, True, False])
        self.assertEqual([w.timeout_breached for w in windows], [False, True, False])
        self.assertEqual([w.breached for w in windows], [False, True, False])
        self.assertEqual(windows[1].summary.timeout_rate, 0.5)

    def test_overlapping_windows_are_half_open(self) -> None:
        samples = samples_at((0, 1), (1, 2), (2, 3))
        windows = sliding_window_breaches(samples, 2, 1, p95_threshold_ms=2)
        self.assertEqual([(w.start, w.summary.count) for w in windows], [(0, 2), (1, 2), (2, 1)])
        self.assertEqual([w.latency_breached for w in windows], [False, True, True])

    def test_threshold_equality_does_not_breach(self) -> None:
        samples = samples_at((0, 100), (1, 100), timed_out=frozenset({0}))
        (window,) = sliding_window_breaches(
            samples, 5, 5, p95_threshold_ms=100, timeout_rate_threshold=0.5
        )
        self.assertFalse(window.breached)

    def test_empty_window_never_breaches(self) -> None:
        samples = samples_at((0, 1), (30, 1))
        windows = sliding_window_breaches(
            samples, 10, 10, p95_threshold_ms=0, timeout_rate_threshold=0
        )
        self.assertEqual([w.summary.count for w in windows], [1, 0, 0, 1])
        self.assertEqual([w.breached for w in windows], [True, False, False, True])
        self.assertEqual(windows[1].summary, LatencySummary(0, None, None, None, 0, 0.0))

    def test_unchecked_metric_never_breaches(self) -> None:
        samples = samples_at((0, 999), timed_out=frozenset({0}))
        (latency_only,) = sliding_window_breaches(samples, 1, 1, p95_threshold_ms=1000)
        (timeout_only,) = sliding_window_breaches(samples, 1, 1, timeout_rate_threshold=1)
        self.assertFalse(latency_only.timeout_breached)
        self.assertFalse(timeout_only.latency_breached)

    def test_empty_input(self) -> None:
        self.assertEqual(sliding_window_breaches([], 10, 5, p95_threshold_ms=1), ())

    def test_deterministic_regardless_of_input_order(self) -> None:
        samples = samples_at((3.5, 4), (0.25, 9), (2, 1), (0.25, 7), timed_out=frozenset({1}))
        first = sliding_window_breaches(samples, 1.5, 0.5, timeout_rate_threshold=0.1)
        second = sliding_window_breaches(samples[::-1], 1.5, 0.5, timeout_rate_threshold=0.1)
        self.assertEqual(first, second)
        self.assertEqual([w.start for w in first], [0.25 + 0.5 * i for i in range(7)])

    def test_invalid_parameters(self) -> None:
        samples = samples_at((0, 1))
        cases = [
            ((0, 1), {"p95_threshold_ms": 1}, "window_s must be > 0, got 0"),
            ((1, -1), {"p95_threshold_ms": 1}, "step_s must be > 0, got -1"),
            ((math.inf, 1), {"p95_threshold_ms": 1}, "window_s must be finite, got inf"),
            ((1, 1), {}, "at least one of p95_threshold_ms or timeout_rate_threshold is required"),
            ((1, 1), {"p95_threshold_ms": -1}, "p95_threshold_ms must be >= 0, got -1"),
            (
                (1, 1),
                {"timeout_rate_threshold": 1.5},
                "timeout_rate_threshold must be in [0, 1], got 1.5",
            ),
            (
                (1, 1),
                {"timeout_rate_threshold": "0.1"},
                "timeout_rate_threshold must be a number, got str",
            ),
        ]
        for args, kwargs, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(RouteLatencyError) as ctx:
                    sliding_window_breaches(samples, *args, **kwargs)
                self.assertEqual(str(ctx.exception), message)

    def test_rejects_non_sample(self) -> None:
        with self.assertRaises(RouteLatencyError) as ctx:
            sliding_window_breaches([(0, 1)], 1, 1, p95_threshold_ms=1)  # type: ignore[list-item]
        self.assertEqual(str(ctx.exception), "sample 0 must be a LatencySample, got tuple")


if __name__ == "__main__":
    unittest.main()
