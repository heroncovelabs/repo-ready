import dataclasses
import math
import unittest

from repo_ready.d28a_route_latency_058 import (
    LatencyError,
    LatencySample,
    LatencySummary,
    WindowBreach,
    parse_samples,
    percentile,
    sliding_window_breaches,
    summarize,
)


def samples(*latencies: float, timeouts: tuple[int, ...] = ()) -> list[LatencySample]:
    return [
        LatencySample(float(i), latency, i in timeouts) for i, latency in enumerate(latencies)
    ]


class TestPercentile(unittest.TestCase):
    def test_nearest_rank_on_one_to_hundred(self) -> None:
        values = list(range(100, 0, -1))
        self.assertEqual(percentile(values, 50), 50)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile(values, 99), 99)
        self.assertEqual(percentile(values, 100), 100)

    def test_small_inputs_return_observed_values(self) -> None:
        self.assertEqual(percentile([7.5], 50), 7.5)
        self.assertEqual(percentile([1, 2, 3, 4], 50), 2)
        self.assertEqual(percentile([1, 2, 3, 4], 95), 4)
        self.assertEqual(percentile([1, 2, 3, 4], 0.1), 1)

    def test_does_not_mutate_input(self) -> None:
        values = [3.0, 1.0, 2.0]
        percentile(values, 50)
        self.assertEqual(values, [3.0, 1.0, 2.0])

    def test_invalid_arguments(self) -> None:
        with self.assertRaisesRegex(LatencyError, "no values"):
            percentile([], 50)
        for q in (0, -1, 100.01):
            with self.assertRaisesRegex(LatencyError, r"q must be in \(0, 100\]"):
                percentile([1.0], q)
        with self.assertRaisesRegex(LatencyError, "q must be finite"):
            percentile([1.0], math.nan)
        with self.assertRaisesRegex(LatencyError, "q must be a number, got str"):
            percentile([1.0], "50")  # type: ignore[arg-type]


class TestLatencySample(unittest.TestCase):
    def test_normalizes_to_float_and_is_frozen(self) -> None:
        sample = LatencySample(1, 20)
        self.assertEqual(sample, LatencySample(1.0, 20.0, False))
        self.assertIsInstance(sample.latency_ms, float)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            sample.latency_ms = 1.0  # type: ignore[misc]

    def test_zero_latency_is_allowed(self) -> None:
        self.assertEqual(LatencySample(0, 0).latency_ms, 0.0)

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            ((0, -0.1), "latency_ms must be >= 0"),
            ((0, math.inf), "latency_ms must be finite"),
            ((math.nan, 1), "timestamp must be finite"),
            ((True, 1), "timestamp must be a number, got bool"),
            ((0, "5"), "latency_ms must be a number, got str"),
            ((0, 1, 1), "timed_out must be a bool, got int"),
        ]
        for args, message in cases:
            with self.subTest(args=args), self.assertRaisesRegex(LatencyError, message):
                LatencySample(*args)  # type: ignore[arg-type]


class TestParseSamples(unittest.TestCase):
    def test_sorts_by_timestamp_stably(self) -> None:
        parsed = parse_samples(
            [
                {"timestamp": 5, "latency_ms": 1},
                {"timestamp": 1, "latency_ms": 2, "timed_out": True},
                {"timestamp": 5, "latency_ms": 3},
            ]
        )
        self.assertEqual(
            parsed,
            (
                LatencySample(1, 2, True),
                LatencySample(5, 1),
                LatencySample(5, 3),
            ),
        )

    def test_empty_and_generator_input(self) -> None:
        self.assertEqual(parse_samples([]), ())
        records = ({"timestamp": t, "latency_ms": 1} for t in (2, 1))
        self.assertEqual([s.timestamp for s in parse_samples(records)], [1.0, 2.0])

    def test_malformed_records(self) -> None:
        cases = [
            ([["timestamp", 1]], "record 0 must be a mapping, got list"),
            ([{"latency_ms": 1}], "record 0 is missing required field 'timestamp'"),
            (
                [{"timestamp": 0, "latency_ms": 1}, {"timestamp": 1}],
                "record 1 is missing required field 'latency_ms'",
            ),
            ([{"timestamp": 0, "latency_ms": -1}], "record 0: latency_ms must be >= 0"),
            ([{"timestamp": None, "latency_ms": 1}], "record 0: timestamp must be a number"),
            (
                [{"timestamp": 0, "latency_ms": 1, "timed_out": "yes"}],
                "record 0: timed_out must be a bool",
            ),
        ]
        for records, message in cases:
            with self.subTest(records=records), self.assertRaisesRegex(LatencyError, message):
                parse_samples(records)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_samples([{}])


class TestSummarize(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(summarize([]), LatencySummary(0, None, None, None, 0, 0.0))

    def test_single_sample(self) -> None:
        self.assertEqual(
            summarize(samples(42, timeouts=(0,))),
            LatencySummary(1, 42.0, 42.0, 42.0, 1, 1.0),
        )

    def test_hundred_samples(self) -> None:
        data = samples(*range(1, 101), timeouts=(10, 20, 30, 40, 50))
        self.assertEqual(summarize(data), LatencySummary(100, 50.0, 95.0, 99.0, 5, 0.05))

    def test_order_independent(self) -> None:
        data = samples(9, 1, 5, 3, 7, timeouts=(2,))
        self.assertEqual(summarize(data), summarize(list(reversed(data))))

    def test_rejects_non_samples(self) -> None:
        with self.assertRaisesRegex(LatencyError, "sample 1 must be a LatencySample, got dict"):
            summarize([LatencySample(0, 1), {"timestamp": 1}])  # type: ignore[list-item]


class TestSlidingWindowBreaches(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(sliding_window_breaches([], 10, 100), ())

    def test_window_excludes_left_edge(self) -> None:
        data = [LatencySample(0, 500), LatencySample(5, 10), LatencySample(10, 10)]
        result = sliding_window_breaches(data, 10, 100)
        self.assertEqual(
            [(b.start, b.end, b.count, b.p95, b.breached) for b in result],
            [
                (-10.0, 0.0, 1, 500.0, True),
                (-5.0, 5.0, 2, 500.0, True),
                (0.0, 10.0, 2, 10.0, False),
            ],
        )

    def test_threshold_is_strict(self) -> None:
        (only,) = sliding_window_breaches([LatencySample(0, 100)], 1, 100)
        self.assertFalse(only.latency_breached)
        self.assertFalse(only.breached)

    def test_timeout_breach(self) -> None:
        data = samples(1, 1, 1, 1, timeouts=(1, 2))
        result = sliding_window_breaches(data, 2, 1000, max_timeout_rate=0.5)
        self.assertEqual(
            result,
            (
                WindowBreach(-2.0, 0.0, 1, 1.0, 0.0, False, False),
                WindowBreach(-1.0, 1.0, 2, 1.0, 0.5, False, False),
                WindowBreach(0.0, 2.0, 2, 1.0, 1.0, False, True),
                WindowBreach(1.0, 3.0, 2, 1.0, 0.5, False, False),
            ),
        )
        self.assertTrue(result[2].breached)

    def test_shared_timestamps_yield_one_window_and_unsorted_input(self) -> None:
        data = [LatencySample(3, 50), LatencySample(1, 10), LatencySample(3, 200)]
        result = sliding_window_breaches(data, 5, 100)
        self.assertEqual([(b.end, b.count, b.p95) for b in result], [(1.0, 1, 10.0), (3.0, 3, 200.0)])
        self.assertEqual(result, sliding_window_breaches(list(reversed(data)), 5, 100))

    def test_invalid_parameters(self) -> None:
        data = samples(1)
        cases = [
            ({"window_s": 0, "p95_threshold_ms": 1}, "window_s must be > 0"),
            ({"window_s": math.inf, "p95_threshold_ms": 1}, "window_s must be finite"),
            ({"window_s": 1, "p95_threshold_ms": -1}, "p95_threshold_ms must be >= 0"),
            (
                {"window_s": 1, "p95_threshold_ms": 1, "max_timeout_rate": 1.5},
                r"max_timeout_rate must be in \[0, 1\]",
            ),
            (
                {"window_s": 1, "p95_threshold_ms": 1, "max_timeout_rate": None},
                "max_timeout_rate must be a number, got NoneType",
            ),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(LatencyError, message):
                sliding_window_breaches(data, **kwargs)  # type: ignore[arg-type]

    def test_rejects_non_samples(self) -> None:
        with self.assertRaisesRegex(LatencyError, "sample 0 must be a LatencySample"):
            sliding_window_breaches([(0, 1)], 1, 1)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
