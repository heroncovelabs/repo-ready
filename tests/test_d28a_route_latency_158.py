import dataclasses
import math
import unittest

from repo_ready.d28a_route_latency_158 import (
    LatencyError,
    LatencySample,
    LatencySummary,
    WindowResult,
    parse_samples,
    percentile,
    sliding_window_breaches,
    summarize,
)


def samples(*latencies: float, timeouts: tuple[int, ...] = ()) -> list[LatencySample]:
    return [LatencySample(float(i), lat, i in timeouts) for i, lat in enumerate(latencies)]


class TestPercentile(unittest.TestCase):
    def test_nearest_rank_on_one_to_hundred(self) -> None:
        values = list(range(100, 0, -1))
        self.assertEqual(percentile(values, 50), 50)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile(values, 99), 99)
        self.assertEqual(percentile(values, 100), 100)
        self.assertEqual(percentile(values, 7), 7)

    def test_small_sample_returns_observed_values(self) -> None:
        values = [30.0, 10.0, 20.0]
        self.assertEqual(percentile(values, 50), 20.0)
        self.assertEqual(percentile(values, 95), 30.0)
        self.assertEqual(percentile(values, 0.001), 10.0)

    def test_single_value(self) -> None:
        self.assertEqual(percentile([7.5], 99), 7.5)

    def test_does_not_mutate_input(self) -> None:
        values = [3.0, 1.0, 2.0]
        percentile(values, 50)
        self.assertEqual(values, [3.0, 1.0, 2.0])

    def test_errors(self) -> None:
        cases = [
            (([], 50), "cannot compute a percentile of no values"),
            (([1.0], 0), "percentile must be in (0, 100]"),
            (([1.0], 100.5), "percentile must be in (0, 100]"),
            (([1.0], math.nan), "percentile must be finite"),
            (([1.0], "50"), "percentile must be a number, got str"),
            (([1.0, math.inf], 50), "value must be finite"),
            (([True], 50), "value must be a number, got bool"),
        ]
        for args, message in cases:
            with self.subTest(args=args):
                with self.assertRaises(LatencyError) as ctx:
                    percentile(*args)
                self.assertEqual(str(ctx.exception), message)


class TestLatencySample(unittest.TestCase):
    def test_defaults_and_frozen(self) -> None:
        sample = LatencySample(1.0, 2.0)
        self.assertFalse(sample.timed_out)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            sample.latency_ms = 3.0  # type: ignore[misc]

    def test_zero_latency_and_negative_timestamp_allowed(self) -> None:
        self.assertEqual(LatencySample(-5, 0).latency_ms, 0)

    def test_invalid_fields(self) -> None:
        cases = [
            ((math.nan, 1.0), "timestamp must be finite"),
            (("1", 1.0), "timestamp must be a number, got str"),
            ((0.0, -0.1), "latency_ms must be >= 0"),
            ((0.0, math.inf), "latency_ms must be finite"),
            ((0.0, None), "latency_ms must be a number, got NoneType"),
            ((0.0, 1.0, 1), "timed_out must be a bool"),
        ]
        for args, message in cases:
            with self.subTest(args=args):
                with self.assertRaises(LatencyError) as ctx:
                    LatencySample(*args)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)
                self.assertIsInstance(ctx.exception, ValueError)


class TestParseSamples(unittest.TestCase):
    def test_parses_records_in_order(self) -> None:
        parsed = parse_samples(
            [
                {"timestamp": 2, "latency_ms": 10.5},
                {"timestamp": 1, "latency_ms": 3, "timed_out": True},
            ]
        )
        self.assertEqual(parsed, (LatencySample(2, 10.5), LatencySample(1, 3, True)))

    def test_empty(self) -> None:
        self.assertEqual(parse_samples([]), ())

    def test_malformed_records(self) -> None:
        cases = [
            ([["timestamp", 1]], "record 0 must be a mapping"),
            ([{"latency_ms": 1}], "record 0 is missing 'timestamp'"),
            ([{"timestamp": 1}], "record 0 is missing 'latency_ms'"),
            (
                [{"timestamp": 1, "latency_ms": 1, "route": "/a", "code": 200}],
                "record 0 has unknown keys: code, route",
            ),
            (
                [{"timestamp": 1, "latency_ms": 1}, {"timestamp": 2, "latency_ms": -1}],
                "record 1: latency_ms must be >= 0",
            ),
            (
                [{"timestamp": 1, "latency_ms": 1, "timed_out": "yes"}],
                "record 0: timed_out must be a bool",
            ),
        ]
        for records, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(LatencyError) as ctx:
                    parse_samples(records)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)


class TestSummarize(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(summarize([]), LatencySummary(0, 0, 0.0, None, None, None))

    def test_percentiles_and_timeout_rate(self) -> None:
        data = samples(*range(1, 101), timeouts=(0, 50, 99))
        summary = summarize(reversed(data))
        self.assertEqual(summary, LatencySummary(100, 3, 0.03, 50, 95, 99))

    def test_single_sample(self) -> None:
        summary = summarize([LatencySample(0.0, 12.0, True)])
        self.assertEqual(summary, LatencySummary(1, 1, 1.0, 12.0, 12.0, 12.0))

    def test_order_independent(self) -> None:
        data = samples(5.0, 1.0, 9.0, 3.0, timeouts=(2,))
        self.assertEqual(summarize(data), summarize(list(reversed(data))))

    def test_rejects_non_samples(self) -> None:
        with self.assertRaises(LatencyError) as ctx:
            summarize([LatencySample(0, 1), {"timestamp": 0, "latency_ms": 1}])  # type: ignore[list-item]
        self.assertEqual(str(ctx.exception), "sample 1 must be a LatencySample")


class TestSlidingWindow(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(sliding_window_breaches([], 10, 100), ())

    def test_windows_per_timestamp_with_breaches(self) -> None:
        data = [
            LatencySample(0, 50),
            LatencySample(5, 300),
            LatencySample(10, 60),
            LatencySample(20, 70, True),
        ]
        results = sliding_window_breaches(data, 10, 200, max_timeout_rate=0.5)
        self.assertEqual(
            results,
            (
                WindowResult(-10, 0, 1, 50, 0.0, False, False),
                WindowResult(-5, 5, 2, 300, 0.0, True, False),
                WindowResult(0, 10, 2, 300, 0.0, True, False),
                WindowResult(10, 20, 1, 70, 1.0, False, True),
            ),
        )
        self.assertEqual([r.breached for r in results], [False, True, True, True])

    def test_window_start_is_exclusive_and_end_inclusive(self) -> None:
        results = sliding_window_breaches([LatencySample(0, 1), LatencySample(10, 2)], 10, 5)
        self.assertEqual([r.count for r in results], [1, 1])

    def test_threshold_equal_is_not_breach(self) -> None:
        (result,) = sliding_window_breaches(
            [LatencySample(0, 100, True), LatencySample(0, 100)], 1, 100, max_timeout_rate=0.5
        )
        self.assertEqual((result.count, result.timeout_rate), (2, 0.5))
        self.assertFalse(result.breached)

    def test_duplicate_timestamps_collapse_into_one_window(self) -> None:
        data = [LatencySample(3, 9), LatencySample(3, 1), LatencySample(1, 4)]
        results = sliding_window_breaches(data, 5, 100)
        self.assertEqual([(r.end, r.count) for r in results], [(1, 1), (3, 3)])

    def test_custom_quantile(self) -> None:
        data = samples(10, 20, 30, 40)
        results = sliding_window_breaches(data, 100, 25, quantile=50)
        self.assertEqual([r.latency_ms for r in results], [10, 10, 20, 20])
        self.assertEqual([r.latency_breached for r in results], [False, False, False, False])

    def test_deterministic_regardless_of_input_order(self) -> None:
        data = samples(5, 500, 7, 800, 3, timeouts=(1, 3))
        expected = sliding_window_breaches(data, 2, 100, 0.4)
        self.assertEqual(sliding_window_breaches(reversed(data), 2, 100, 0.4), expected)
        self.assertEqual([r.end for r in expected], [0, 1, 2, 3, 4])

    def test_invalid_parameters(self) -> None:
        data = samples(1.0)
        cases = [
            ({"window_s": 0, "latency_threshold_ms": 1}, "window_s must be > 0"),
            ({"window_s": math.inf, "latency_threshold_ms": 1}, "window_s must be finite"),
            ({"window_s": 1, "latency_threshold_ms": -1}, "latency_threshold_ms must be >= 0"),
            (
                {"window_s": 1, "latency_threshold_ms": 1, "max_timeout_rate": 1.5},
                "max_timeout_rate must be in [0, 1]",
            ),
            (
                {"window_s": 1, "latency_threshold_ms": 1, "quantile": 0},
                "percentile must be in (0, 100]",
            ),
            (
                {"window_s": "1", "latency_threshold_ms": 1},
                "window_s must be a number, got str",
            ),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(LatencyError) as ctx:
                    sliding_window_breaches(data, **kwargs)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)

    def test_rejects_non_samples(self) -> None:
        with self.assertRaises(LatencyError) as ctx:
            sliding_window_breaches([(0, 1)], 1, 1)  # type: ignore[list-item]
        self.assertEqual(str(ctx.exception), "sample 0 must be a LatencySample")


if __name__ == "__main__":
    unittest.main()
