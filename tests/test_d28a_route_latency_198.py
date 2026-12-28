import dataclasses
import math
import unittest

from repo_ready.d28a_route_latency_198 import (
    LatencyInputError,
    LatencySample,
    LatencySummary,
    WindowBreach,
    parse_samples,
    percentile,
    sliding_window_breaches,
    summarize_latency,
)


def samples(*latencies: float, timed_out: tuple[int, ...] = ()) -> list[LatencySample]:
    return [LatencySample(float(i), lat, i in timed_out) for i, lat in enumerate(latencies)]


class TestPercentile(unittest.TestCase):
    def test_nearest_rank_on_hundred_values(self) -> None:
        values = list(range(100, 0, -1))
        self.assertEqual(percentile(values, 50), 50)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile(values, 99), 99)
        self.assertEqual(percentile(values, 100), 100)

    def test_small_sample_returns_observed_values(self) -> None:
        values = [10.0, 20.0, 30.0, 40.0]
        self.assertEqual(percentile(values, 50), 20.0)
        self.assertEqual(percentile(values, 95), 40.0)
        self.assertEqual(percentile(values, 0.001), 10.0)

    def test_single_value(self) -> None:
        self.assertEqual(percentile([7.5], 50), 7.5)

    def test_invalid_q(self) -> None:
        for q in (0, -1, 100.5, math.nan, True, "50"):
            with self.subTest(q=q), self.assertRaises(LatencyInputError):
                percentile([1.0], q)  # type: ignore[arg-type]

    def test_empty_values(self) -> None:
        with self.assertRaisesRegex(LatencyInputError, "empty"):
            percentile([], 50)


class TestLatencySample(unittest.TestCase):
    def test_valid_sample_is_frozen(self) -> None:
        sample = LatencySample(1, 0)
        self.assertFalse(sample.timed_out)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            sample.latency_ms = 5  # type: ignore[misc]

    def test_invalid_fields(self) -> None:
        cases = [
            ((math.inf, 1.0), "timestamp must be finite"),
            (("1", 1.0), "timestamp must be a number, got str"),
            ((1.0, -0.1), "latency_ms must be >= 0"),
            ((1.0, math.nan), "latency_ms must be finite"),
            ((1.0, True), "latency_ms must be a number, got bool"),
            ((1.0, 1.0, 1), "timed_out must be a bool, got int"),
        ]
        for args, message in cases:
            with self.subTest(args=args), self.assertRaisesRegex(LatencyInputError, message):
                LatencySample(*args)  # type: ignore[arg-type]


class TestParseSamples(unittest.TestCase):
    def test_parses_and_sorts(self) -> None:
        records = [
            {"timestamp": 2, "latency_ms": 5.0},
            {"timestamp": 1, "latency_ms": 9.0, "timed_out": True},
            {"timestamp": 1, "latency_ms": 3.0},
        ]
        self.assertEqual(
            parse_samples(records),
            (
                LatencySample(1, 3.0),
                LatencySample(1, 9.0, True),
                LatencySample(2, 5.0),
            ),
        )

    def test_empty_records(self) -> None:
        self.assertEqual(parse_samples([]), ())

    def test_malformed_records(self) -> None:
        cases = [
            ([{"latency_ms": 1}], "record 0 is missing required field 'timestamp'"),
            ([{"timestamp": 1, "latency_ms": 1}, {"timestamp": 2}], "record 1 is missing"),
            ([["timestamp", 1]], "record 0 must be a mapping, got list"),
            ([{"timestamp": 1, "latency_ms": None}], "record 0: latency_ms must be a number"),
            ([{"timestamp": 1, "latency_ms": 1, "timed_out": "no"}], "record 0: timed_out"),
        ]
        for records, message in cases:
            with self.subTest(records=records), self.assertRaisesRegex(
                LatencyInputError, message
            ):
                parse_samples(records)  # type: ignore[arg-type]

    def test_rejects_non_iterable_containers(self) -> None:
        for bad in ("abc", {"timestamp": 1, "latency_ms": 1}):
            with self.subTest(bad=bad), self.assertRaises(LatencyInputError):
                parse_samples(bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LatencyInputError, ValueError))


class TestSummarizeLatency(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(summarize_latency([]), LatencySummary(0, 0, 0.0, None, None, None))

    def test_hundred_samples(self) -> None:
        data = samples(*range(1, 101), timed_out=(98, 99))
        summary = summarize_latency(reversed(data))
        self.assertEqual(summary, LatencySummary(100, 2, 0.02, 50, 95, 99))

    def test_single_sample(self) -> None:
        summary = summarize_latency([LatencySample(0, 12.0, True)])
        self.assertEqual(summary, LatencySummary(1, 1, 1.0, 12.0, 12.0, 12.0))

    def test_order_independent(self) -> None:
        data = samples(5.0, 1.0, 3.0, 9.0, timed_out=(1,))
        self.assertEqual(summarize_latency(data), summarize_latency(data[::-1]))

    def test_rejects_non_samples(self) -> None:
        with self.assertRaisesRegex(LatencyInputError, r"samples\[1\] must be a LatencySample"):
            summarize_latency([LatencySample(0, 1), (1, 2)])  # type: ignore[list-item]
        with self.assertRaises(LatencyInputError):
            summarize_latency("abc")  # type: ignore[arg-type]


class TestSlidingWindowBreaches(unittest.TestCase):
    def test_flags_latency_breach(self) -> None:
        data = [
            LatencySample(0, 10.0),
            LatencySample(1, 20.0),
            LatencySample(2, 300.0),
            LatencySample(5, 15.0),
        ]
        result = sliding_window_breaches(data, window_s=2, threshold_ms=100, q=50)
        self.assertEqual(
            [(w.window_end, w.count, w.percentile_ms, w.breached) for w in result],
            [(0, 1, 10.0, False), (1, 2, 10.0, False), (2, 2, 20.0, False), (5, 1, 15.0, False)],
        )
        result = sliding_window_breaches(data, window_s=2, threshold_ms=100, q=99)
        self.assertEqual([w.breached for w in result], [False, False, True, False])
        self.assertEqual(result[2].window_start, 0)

    def test_window_excludes_start_boundary(self) -> None:
        data = [LatencySample(0, 500.0), LatencySample(10, 1.0)]
        result = sliding_window_breaches(data, window_s=10, threshold_ms=100)
        self.assertEqual([w.count for w in result], [1, 1])
        self.assertFalse(result[1].breached)

    def test_threshold_is_exclusive(self) -> None:
        result = sliding_window_breaches([LatencySample(0, 100.0)], 1, threshold_ms=100)
        self.assertFalse(result[0].latency_breached)

    def test_timeout_breach(self) -> None:
        data = samples(1.0, 1.0, 1.0, 1.0, timed_out=(2, 3))
        result = sliding_window_breaches(data, 10, 50, max_timeout_rate=0.25)
        self.assertEqual([w.timeout_rate for w in result], [0.0, 0.0, 1 / 3, 0.5])
        self.assertEqual([w.timeout_breached for w in result], [False, False, True, True])
        self.assertTrue(all(not w.latency_breached for w in result))
        self.assertTrue(result[3].breached)

    def test_duplicate_timestamps_yield_one_window(self) -> None:
        data = [LatencySample(1, 5.0), LatencySample(1, 50.0), LatencySample(1, 7.0)]
        result = sliding_window_breaches(data, 1, 10, q=99)
        self.assertEqual(
            result, (WindowBreach(0, 1, 3, 50.0, 0.0, latency_breached=True, timeout_breached=False),)
        )

    def test_min_samples_skips_sparse_windows(self) -> None:
        data = samples(1.0, 2.0, 3.0)
        result = sliding_window_breaches(data, 1.5, 10, min_samples=2)
        self.assertEqual([(w.window_end, w.count) for w in result], [(1.0, 2), (2.0, 2)])

    def test_empty_samples(self) -> None:
        self.assertEqual(sliding_window_breaches([], 60, 100), ())

    def test_deterministic_regardless_of_input_order(self) -> None:
        data = samples(4.0, 90.0, 2.0, 60.0, 8.0, timed_out=(1,))
        first = sliding_window_breaches(data, 3, 50, max_timeout_rate=0.2)
        self.assertEqual(first, sliding_window_breaches(data[::-1], 3, 50, max_timeout_rate=0.2))

    def test_invalid_parameters(self) -> None:
        data = samples(1.0)
        cases = [
            ({"window_s": 0, "threshold_ms": 1}, "window_s must be > 0"),
            ({"window_s": math.inf, "threshold_ms": 1}, "window_s must be finite"),
            ({"window_s": 1, "threshold_ms": -1}, "threshold_ms must be >= 0"),
            ({"window_s": 1, "threshold_ms": "1"}, "threshold_ms must be a number"),
            ({"window_s": 1, "threshold_ms": 1, "q": 0}, r"q must be in \(0, 100\]"),
            ({"window_s": 1, "threshold_ms": 1, "max_timeout_rate": 1.5}, "max_timeout_rate"),
            ({"window_s": 1, "threshold_ms": 1, "min_samples": 0}, "min_samples"),
            ({"window_s": 1, "threshold_ms": 1, "min_samples": 1.0}, "min_samples"),
            ({"window_s": 1, "threshold_ms": 1, "min_samples": True}, "min_samples"),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(LatencyInputError, message):
                sliding_window_breaches(data, **kwargs)  # type: ignore[arg-type]

    def test_rejects_non_samples(self) -> None:
        with self.assertRaisesRegex(LatencyInputError, r"samples\[0\]"):
            sliding_window_breaches([{"timestamp": 1, "latency_ms": 1}], 1, 1)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
