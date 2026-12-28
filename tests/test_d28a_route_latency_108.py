import unittest

from repo_ready.d28a_route_latency_108 import (
    LatencySample,
    LatencySummary,
    RouteLatencyError,
    WindowBreach,
    parse_sample,
    percentile,
    sliding_window_breaches,
    summarize,
)


def samples(*rows: tuple) -> list[LatencySample]:
    return [LatencySample(*row) for row in rows]


class TestLatencySample(unittest.TestCase):
    def test_normalizes_numbers_to_float(self) -> None:
        sample = LatencySample(1, 20)
        self.assertEqual(sample, LatencySample(1.0, 20.0, False))
        self.assertIsInstance(sample.timestamp, float)
        self.assertIsInstance(sample.latency_ms, float)

    def test_zero_latency_and_negative_timestamp_allowed(self) -> None:
        self.assertEqual(LatencySample(-5, 0).latency_ms, 0.0)

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            ("1", 10),
            (True, 10),
            (None, 10),
            (float("nan"), 10),
            (0, float("inf")),
            (0, -0.1),
            (0, False),
            (0, 10, 1),
            (0, 10, "yes"),
        ]
        for row in cases:
            with self.subTest(row=row), self.assertRaises(RouteLatencyError):
                LatencySample(*row)

    def test_error_message_names_field(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "latency_ms must be >= 0"):
            LatencySample(0, -1)


class TestParseSample(unittest.TestCase):
    def test_parses_record(self) -> None:
        self.assertEqual(
            parse_sample({"timestamp": 3, "latency_ms": 12.5, "timed_out": True}),
            LatencySample(3.0, 12.5, True),
        )
        self.assertFalse(parse_sample({"timestamp": 0, "latency_ms": 1}).timed_out)

    def test_rejects_malformed_records(self) -> None:
        cases = [
            ([("timestamp", 1)], "must be a mapping"),
            ({"latency_ms": 1}, "missing field\\(s\\): timestamp"),
            ({}, "missing field\\(s\\): timestamp, latency_ms"),
            ({"timestamp": 1, "latency_ms": 1, "route": "/a", "extra": 1}, "unknown field\\(s\\): extra, route"),
            ({"timestamp": "now", "latency_ms": 1}, "timestamp must be a number"),
            ({"timestamp": 1, "latency_ms": 1, "timed_out": None}, "timed_out must be a bool"),
        ]
        for record, message in cases:
            with self.subTest(record=record), self.assertRaisesRegex(RouteLatencyError, message):
                parse_sample(record)


class TestPercentile(unittest.TestCase):
    def test_nearest_rank_values(self) -> None:
        values = list(range(1, 101))
        self.assertEqual(percentile(values, 50), 50)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile(values, 99), 99)
        self.assertEqual(percentile(values, 100), 100)

    def test_unsorted_input_and_small_sets(self) -> None:
        self.assertEqual(percentile([30, 10, 20], 50), 20)
        self.assertEqual(percentile([30, 10, 20], 99), 30)
        self.assertEqual(percentile([7], 0.001), 7)
        self.assertEqual(percentile([1, 2, 3, 4], 50), 2)

    def test_does_not_mutate_input(self) -> None:
        values = [3, 1, 2]
        percentile(values, 50)
        self.assertEqual(values, [3, 1, 2])

    def test_rejects_invalid_input(self) -> None:
        cases = [
            ([], 50),
            ([1], 0),
            ([1], 100.5),
            ([1], True),
            ([1], float("nan")),
            ([1, "2"], 50),
            ([1, float("inf")], 50),
            ("123", 50),
        ]
        for values, q in cases:
            with self.subTest(values=values, q=q), self.assertRaises(RouteLatencyError):
                percentile(values, q)


class TestSummarize(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(summarize([]), LatencySummary(0, 0, 0.0, None, None, None))

    def test_happy_path(self) -> None:
        data = [LatencySample(i, float(i), i > 98) for i in range(1, 101)]
        self.assertEqual(summarize(reversed(data)), LatencySummary(100, 2, 0.02, 50.0, 95.0, 99.0))

    def test_single_sample(self) -> None:
        self.assertEqual(summarize(samples((0, 42, True))), LatencySummary(1, 1, 1.0, 42.0, 42.0, 42.0))

    def test_is_order_independent(self) -> None:
        data = samples((2, 5), (1, 9, True), (3, 1))
        self.assertEqual(summarize(data), summarize(list(reversed(data))))

    def test_rejects_non_samples(self) -> None:
        for bad in ([{"timestamp": 1, "latency_ms": 1}], [None], "abc", {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(RouteLatencyError):
                summarize(bad)


class TestSlidingWindowBreaches(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(sliding_window_breaches([], window_s=10, threshold_ms=100), ())

    def test_window_is_half_open_and_ordered(self) -> None:
        data = samples((20, 50), (0, 200), (10, 50))
        result = sliding_window_breaches(data, window_s=10, threshold_ms=100, q=99)
        self.assertEqual(
            result,
            (
                WindowBreach(-10.0, 0.0, 1, 200.0, 0.0, True),
                WindowBreach(0.0, 10.0, 1, 50.0, 0.0, False),
                WindowBreach(10.0, 20.0, 1, 50.0, 0.0, False),
            ),
        )

    def test_samples_inside_window_accumulate(self) -> None:
        data = samples((0, 10), (1, 300), (2, 10), (9, 10))
        result = sliding_window_breaches(data, window_s=5, threshold_ms=100, q=50)
        self.assertEqual([(w.end, w.count, w.latency_ms, w.breached) for w in result], [
            (0.0, 1, 10.0, False),
            (1.0, 2, 10.0, False),
            (2.0, 3, 10.0, False),
            (9.0, 1, 10.0, False),
        ])
        p99 = sliding_window_breaches(data, window_s=5, threshold_ms=100, q=99)
        self.assertEqual([w.breached for w in p99], [False, True, True, False])

    def test_threshold_boundary_is_not_a_breach(self) -> None:
        result = sliding_window_breaches(samples((0, 100)), window_s=1, threshold_ms=100)
        self.assertFalse(result[0].breached)

    def test_duplicate_timestamps_yield_one_window(self) -> None:
        data = samples((5, 30), (5, 10), (5, 20))
        result = sliding_window_breaches(data, window_s=1, threshold_ms=25, q=50)
        self.assertEqual(result, (WindowBreach(4.0, 5.0, 3, 20.0, 0.0, False),))

    def test_timeout_rate_breach(self) -> None:
        data = samples((0, 10, True), (1, 10), (2, 10), (3, 10, True))
        result = sliding_window_breaches(data, window_s=10, threshold_ms=1000, max_timeout_rate=0.4)
        self.assertEqual([w.timeout_rate for w in result], [1.0, 0.5, 1 / 3, 0.5])
        self.assertEqual([w.breached for w in result], [True, True, False, True])

    def test_min_samples_suppresses_sparse_windows(self) -> None:
        data = samples((0, 500), (1, 500))
        result = sliding_window_breaches(data, window_s=10, threshold_ms=100, min_samples=2)
        self.assertEqual([w.breached for w in result], [False, True])

    def test_is_deterministic(self) -> None:
        data = samples((3, 1), (1, 2, True), (2, 3))
        kwargs = {"window_s": 2, "threshold_ms": 2, "max_timeout_rate": 0.5}
        self.assertEqual(
            sliding_window_breaches(data, **kwargs),
            sliding_window_breaches(list(reversed(data)), **kwargs),
        )

    def test_rejects_invalid_parameters(self) -> None:
        data = samples((0, 1))
        cases = [
            {"window_s": 0, "threshold_ms": 1},
            {"window_s": -1, "threshold_ms": 1},
            {"window_s": "5", "threshold_ms": 1},
            {"window_s": 1, "threshold_ms": -1},
            {"window_s": 1, "threshold_ms": float("nan")},
            {"window_s": 1, "threshold_ms": 1, "q": 0},
            {"window_s": 1, "threshold_ms": 1, "max_timeout_rate": 1.5},
            {"window_s": 1, "threshold_ms": 1, "max_timeout_rate": -0.1},
            {"window_s": 1, "threshold_ms": 1, "min_samples": 0},
            {"window_s": 1, "threshold_ms": 1, "min_samples": True},
            {"window_s": 1, "threshold_ms": 1, "min_samples": 1.0},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(RouteLatencyError):
                sliding_window_breaches(data, **kwargs)

    def test_rejects_malformed_samples(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, r"samples\[1\] must be a LatencySample"):
            sliding_window_breaches([LatencySample(0, 1), (1, 1)], window_s=1, threshold_ms=1)


if __name__ == "__main__":
    unittest.main()
