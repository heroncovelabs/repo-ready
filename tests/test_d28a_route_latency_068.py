import math
import unittest

from repo_ready.d28a_route_latency_068 import (
    LatencySample,
    LatencySummary,
    RouteLatencyError,
    parse_samples,
    percentile,
    sliding_window_breaches,
    summarize_latency,
)


def samples(*pairs, timeouts=()):
    return tuple(
        LatencySample(float(ts), float(ms), index in timeouts)
        for index, (ts, ms) in enumerate(pairs)
    )


class ParseSamplesTests(unittest.TestCase):
    def test_parses_and_sorts_records(self):
        records = [
            {"timestamp": 2, "latency_ms": 30.0, "timed_out": True},
            {"timestamp": 1.0, "latency_ms": 10},
        ]
        result = parse_samples(records)
        self.assertEqual(
            result,
            (LatencySample(1.0, 10.0, False), LatencySample(2.0, 30.0, True)),
        )
        self.assertIsInstance(result[0].timestamp, float)

    def test_order_is_independent_of_input_order(self):
        records = [
            {"timestamp": 1, "latency_ms": 5},
            {"timestamp": 1, "latency_ms": 3},
            {"timestamp": 0, "latency_ms": 9},
        ]
        self.assertEqual(parse_samples(records), parse_samples(reversed(records)))

    def test_empty_input(self):
        self.assertEqual(parse_samples([]), ())

    def test_zero_latency_and_negative_timestamp_allowed(self):
        self.assertEqual(
            parse_samples([{"timestamp": -5, "latency_ms": 0}]),
            (LatencySample(-5.0, 0.0),),
        )

    def test_malformed_records(self):
        cases = [
            (["nope"], "record 0: must be a mapping"),
            ([{"latency_ms": 1}], "record 0: missing field 'timestamp'"),
            ([{"timestamp": 1}], "record 0: missing field 'latency_ms'"),
            ([{"timestamp": "1", "latency_ms": 1}], "record 0: timestamp must be a number"),
            ([{"timestamp": True, "latency_ms": 1}], "record 0: timestamp must be a number"),
            ([{"timestamp": math.nan, "latency_ms": 1}], "record 0: timestamp must be finite"),
            ([{"timestamp": 1, "latency_ms": math.inf}], "record 0: latency_ms must be finite"),
            ([{"timestamp": 1, "latency_ms": -0.1}], "record 0: latency_ms must be non-negative"),
            (
                [{"timestamp": 0, "latency_ms": 1}, {"timestamp": 1, "latency_ms": 1, "timed_out": "yes"}],
                "record 1: timed_out must be a bool",
            ),
        ]
        for records, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(RouteLatencyError, f"^{message}$"):
                    parse_samples(records)

    def test_rejects_non_iterable_containers(self):
        for bad in ("abc", b"abc", {"timestamp": 1, "latency_ms": 1}):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(RouteLatencyError, "iterable of mappings"):
                    parse_samples(bad)

    def test_error_does_not_echo_values(self):
        with self.assertRaises(RouteLatencyError) as ctx:
            parse_samples([{"timestamp": "hunter2", "latency_ms": 1}])
        self.assertNotIn("hunter2", str(ctx.exception))


class LatencySampleTests(unittest.TestCase):
    def test_direct_construction_is_validated(self):
        with self.assertRaisesRegex(RouteLatencyError, "latency_ms must be non-negative"):
            LatencySample(0.0, -1.0)
        with self.assertRaisesRegex(RouteLatencyError, "timed_out must be a bool"):
            LatencySample(0.0, 1.0, 1)


class PercentileTests(unittest.TestCase):
    def test_nearest_rank_values(self):
        values = list(range(1, 101))
        self.assertEqual(percentile(values, 50), 50)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile(values, 99), 99)
        self.assertEqual(percentile(values, 100), 100)

    def test_small_samples_return_observed_values(self):
        self.assertEqual(percentile([7.0], 0.001), 7.0)
        self.assertEqual(percentile([7.0], 100), 7.0)
        self.assertEqual(percentile([3.0, 1.0, 2.0, 4.0], 50), 2.0)
        self.assertEqual(percentile([3.0, 1.0, 2.0, 4.0], 51), 3.0)

    def test_invalid_arguments(self):
        with self.assertRaisesRegex(RouteLatencyError, "values must not be empty"):
            percentile([], 50)
        for q in (0, -1, 100.5):
            with self.subTest(q=q):
                with self.assertRaisesRegex(RouteLatencyError, r"q must be in the range"):
                    percentile([1.0], q)
        with self.assertRaisesRegex(RouteLatencyError, "q must be finite"):
            percentile([1.0], math.nan)
        with self.assertRaisesRegex(RouteLatencyError, "value must be a number"):
            percentile([1.0, None], 50)


class SummarizeLatencyTests(unittest.TestCase):
    def test_summary(self):
        data = samples(*[(i, i + 1) for i in range(100)], timeouts={98, 99})
        self.assertEqual(
            summarize_latency(data),
            LatencySummary(
                count=100,
                timeout_count=2,
                timeout_rate=0.02,
                p50_ms=50.0,
                p95_ms=95.0,
                p99_ms=99.0,
            ),
        )

    def test_empty(self):
        self.assertEqual(
            summarize_latency(()), LatencySummary(0, 0, 0.0, None, None, None)
        )

    def test_single_sample(self):
        summary = summarize_latency(samples((0, 12.5), timeouts={0}))
        self.assertEqual(summary.timeout_rate, 1.0)
        self.assertEqual((summary.p50_ms, summary.p95_ms, summary.p99_ms), (12.5, 12.5, 12.5))

    def test_rejects_non_samples(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: must be a LatencySample"):
            summarize_latency([{"timestamp": 0, "latency_ms": 1}])
        with self.assertRaisesRegex(RouteLatencyError, "samples must be a sequence"):
            summarize_latency(iter(()))


class SlidingWindowTests(unittest.TestCase):
    def test_trailing_windows_and_breaches(self):
        data = samples((0, 100), (5, 300), (10, 100), (20, 100))
        results = sliding_window_breaches(data, window_s=10, threshold_ms=200, q=50)
        self.assertEqual([r.end for r in results], [0.0, 5.0, 10.0, 20.0])
        self.assertEqual([r.start for r in results], [-10.0, -5.0, 0.0, 10.0])
        self.assertEqual([r.count for r in results], [1, 2, 3, 2])
        self.assertEqual([r.percentile_ms for r in results], [100.0, 100.0, 100.0, 100.0])
        self.assertFalse(any(r.breached for r in results))

        high = sliding_window_breaches(data, window_s=10, threshold_ms=200, q=95)
        self.assertEqual([r.latency_breach for r in high], [False, True, True, False])

    def test_window_boundaries_are_inclusive(self):
        data = samples((0, 500), (10, 1))
        results = sliding_window_breaches(data, window_s=10, threshold_ms=499)
        self.assertEqual(results[-1].count, 2)
        self.assertTrue(results[-1].latency_breach)

    def test_threshold_equal_is_not_breach(self):
        results = sliding_window_breaches(samples((0, 200)), window_s=1, threshold_ms=200)
        self.assertFalse(results[0].latency_breach)

    def test_duplicate_timestamps_share_one_window(self):
        data = samples((1, 10), (1, 20), (2, 30))
        results = sliding_window_breaches(data, window_s=0.5, threshold_ms=100)
        self.assertEqual([(r.end, r.count) for r in results], [(1.0, 2), (2.0, 1)])

    def test_timeout_breach(self):
        data = samples((0, 1), (1, 1), (2, 1), timeouts={1})
        results = sliding_window_breaches(
            data, window_s=5, threshold_ms=100, max_timeout_rate=0.4
        )
        self.assertEqual([r.timeout_rate for r in results], [0.0, 0.5, 1 / 3])
        self.assertEqual([r.timeout_breach for r in results], [False, True, False])
        self.assertEqual([r.breached for r in results], [False, True, False])
        self.assertFalse(results[0].latency_breach)

    def test_timeout_breach_disabled_by_default(self):
        results = sliding_window_breaches(
            samples((0, 1), timeouts={0}), window_s=1, threshold_ms=100
        )
        self.assertFalse(results[0].timeout_breach)

    def test_order_independent(self):
        data = samples((3, 5), (0, 9), (1, 7))
        self.assertEqual(
            sliding_window_breaches(data, window_s=2, threshold_ms=6),
            sliding_window_breaches(tuple(reversed(data)), window_s=2, threshold_ms=6),
        )

    def test_empty(self):
        self.assertEqual(sliding_window_breaches((), window_s=1, threshold_ms=1), ())

    def test_invalid_parameters(self):
        data = samples((0, 1))
        cases = [
            ({"window_s": 0, "threshold_ms": 1}, "window_s must be positive"),
            ({"window_s": math.inf, "threshold_ms": 1}, "window_s must be finite"),
            ({"window_s": 1, "threshold_ms": -1}, "threshold_ms must be non-negative"),
            ({"window_s": 1, "threshold_ms": "1"}, "threshold_ms must be a number"),
            ({"window_s": 1, "threshold_ms": 1, "q": 0}, r"q must be in the range"),
            (
                {"window_s": 1, "threshold_ms": 1, "max_timeout_rate": 1.5},
                r"max_timeout_rate must be in the range",
            ),
        ]
        for kwargs, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(RouteLatencyError, message):
                    sliding_window_breaches(data, **kwargs)

    def test_rejects_non_samples(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: must be a LatencySample"):
            sliding_window_breaches([(0, 1)], window_s=1, threshold_ms=1)


if __name__ == "__main__":
    unittest.main()
