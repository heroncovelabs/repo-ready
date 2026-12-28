import dataclasses
import math
import unittest

from repo_ready.d28a_route_latency_118 import (
    LatencySample,
    LatencySummary,
    RouteLatencyError,
    WindowStatus,
    nearest_rank_percentile,
    parse_samples,
    sliding_window_breaches,
    summarize_latency,
)


def record(timestamp: object, latency: object, timed_out: object = False) -> dict:
    return {"timestamp_s": timestamp, "latency_ms": latency, "timed_out": timed_out}


class TestNearestRankPercentile(unittest.TestCase):
    def test_exact_observed_values(self) -> None:
        values = [float(v) for v in range(1, 101)]
        self.assertEqual(nearest_rank_percentile(values, 50), 50.0)
        self.assertEqual(nearest_rank_percentile(values, 95), 95.0)
        self.assertEqual(nearest_rank_percentile(values, 99), 99.0)
        self.assertEqual(nearest_rank_percentile(values, 100), 100.0)

    def test_small_inputs_round_rank_up(self) -> None:
        self.assertEqual(nearest_rank_percentile([30.0, 10.0, 20.0], 50), 20.0)
        self.assertEqual(nearest_rank_percentile([30.0, 10.0, 20.0], 95), 30.0)
        self.assertEqual(nearest_rank_percentile([7.0], 0.001), 7.0)

    def test_does_not_mutate_input(self) -> None:
        values = [3.0, 1.0, 2.0]
        nearest_rank_percentile(values, 50)
        self.assertEqual(values, [3.0, 1.0, 2.0])

    def test_invalid_arguments(self) -> None:
        for pct in (0, -1, 100.5, math.nan, True, "50"):
            with self.subTest(pct=pct), self.assertRaises(RouteLatencyError):
                nearest_rank_percentile([1.0], pct)  # type: ignore[arg-type]
        with self.assertRaisesRegex(RouteLatencyError, "must not be empty"):
            nearest_rank_percentile([], 50)


class TestParseSamples(unittest.TestCase):
    def test_sorted_and_normalised(self) -> None:
        samples = parse_samples(
            [record(5, 20), {"timestamp_s": 1.5, "latency_ms": 10}, record(5, 10, True)]
        )
        self.assertEqual(
            samples,
            (
                LatencySample(1.5, 10.0, False),
                LatencySample(5.0, 10.0, True),
                LatencySample(5.0, 20.0, False),
            ),
        )
        self.assertTrue(all(isinstance(s.latency_ms, float) for s in samples))

    def test_empty_and_zero_boundaries(self) -> None:
        self.assertEqual(parse_samples([]), ())
        self.assertEqual(parse_samples([record(0, 0)]), (LatencySample(0.0, 0.0),))

    def test_input_order_does_not_matter(self) -> None:
        records = [record(3, 30), record(1, 10, True), record(2, 20)]
        self.assertEqual(parse_samples(records), parse_samples(records[::-1]))

    def test_malformed_records(self) -> None:
        cases = [
            ([1], "record 0 must be a mapping"),
            ([record(1, 1), {"latency_ms": 1}], "record 1 is missing field timestamp_s"),
            ([{"timestamp_s": 1}], "record 0 is missing field latency_ms"),
            ([{**record(1, 1), "route": "/x"}], "record 0 has unknown fields"),
            ([record(-1, 1)], "record 0: timestamp_s must be finite and non-negative"),
            ([record(1, math.inf)], "record 0: latency_ms must be finite and non-negative"),
            ([record(1, math.nan)], "record 0: latency_ms must be finite and non-negative"),
            ([record(True, 1)], "record 0: timestamp_s must be a real number"),
            ([record(1, "5")], "record 0: latency_ms must be a real number"),
            ([record(1, 1, "yes")], "record 0: timed_out must be a bool"),
        ]
        for records, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(RouteLatencyError) as ctx:
                    parse_samples(records)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)
                self.assertIsInstance(ctx.exception, ValueError)

    def test_rejects_non_sequence(self) -> None:
        for records in ("abc", None, {"timestamp_s": 1}):
            with self.subTest(records=records), self.assertRaises(RouteLatencyError):
                parse_samples(records)  # type: ignore[arg-type]

    def test_error_does_not_echo_values(self) -> None:
        with self.assertRaises(RouteLatencyError) as ctx:
            parse_samples([record(1, "hunter2")])
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_sample_is_frozen(self) -> None:
        sample = LatencySample(1, 2)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            sample.latency_ms = 3.0  # type: ignore[misc]


class TestSummarizeLatency(unittest.TestCase):
    def test_happy_path(self) -> None:
        samples = parse_samples(
            [record(i, float(i * 10), timed_out=i % 25 == 0) for i in range(1, 101)]
        )
        self.assertEqual(
            summarize_latency(samples),
            LatencySummary(
                count=100,
                timeout_count=4,
                timeout_rate=0.04,
                p50_ms=500.0,
                p95_ms=950.0,
                p99_ms=990.0,
            ),
        )

    def test_empty(self) -> None:
        self.assertEqual(summarize_latency(()), LatencySummary(0, 0, 0.0, None, None, None))

    def test_single_sample(self) -> None:
        summary = summarize_latency([LatencySample(0, 42, True)])
        self.assertEqual((summary.p50_ms, summary.p95_ms, summary.p99_ms), (42.0, 42.0, 42.0))
        self.assertEqual(summary.timeout_rate, 1.0)

    def test_order_independent(self) -> None:
        samples = [LatencySample(i, (i * 37) % 11) for i in range(20)]
        self.assertEqual(summarize_latency(samples), summarize_latency(samples[::-1]))

    def test_rejects_raw_records(self) -> None:
        with self.assertRaisesRegex(RouteLatencyError, "sample 0 must be a LatencySample"):
            summarize_latency([record(1, 1)])  # type: ignore[list-item]
        with self.assertRaises(RouteLatencyError):
            summarize_latency(None)  # type: ignore[arg-type]


class TestSlidingWindowBreaches(unittest.TestCase):
    def test_windows_and_breaches(self) -> None:
        samples = parse_samples(
            [record(0, 100), record(10, 120), record(20, 500), record(30, 110, True), record(40, 90)]
        )
        windows = sliding_window_breaches(
            samples, window_s=20, p95_threshold_ms=200, max_timeout_rate=0.4
        )
        self.assertEqual(
            windows,
            (
                WindowStatus(-20.0, 0.0, 1, 100.0, 0.0, False),
                WindowStatus(-10.0, 10.0, 2, 120.0, 0.0, False),
                WindowStatus(0.0, 20.0, 2, 500.0, 0.0, True),
                WindowStatus(10.0, 30.0, 2, 500.0, 0.5, True),
                WindowStatus(20.0, 40.0, 2, 110.0, 0.5, True),
            ),
        )

    def test_window_start_is_exclusive(self) -> None:
        samples = [LatencySample(0, 900), LatencySample(10, 10)]
        windows = sliding_window_breaches(samples, window_s=10, p95_threshold_ms=100)
        self.assertEqual(windows[-1].count, 1)
        self.assertFalse(windows[-1].breached)

    def test_threshold_is_not_a_breach(self) -> None:
        samples = [LatencySample(0, 100, True)]
        windows = sliding_window_breaches(
            samples, window_s=1, p95_threshold_ms=100, max_timeout_rate=1.0
        )
        self.assertFalse(windows[0].breached)

    def test_duplicate_timestamps_share_one_window(self) -> None:
        samples = [LatencySample(5, 10), LatencySample(5, 300), LatencySample(5, 20)]
        windows = sliding_window_breaches(samples, window_s=1, p95_threshold_ms=50)
        self.assertEqual(windows, (WindowStatus(4.0, 5.0, 3, 300.0, 0.0, True),))

    def test_min_samples_suppresses_breach(self) -> None:
        samples = [LatencySample(0, 900), LatencySample(1, 900)]
        windows = sliding_window_breaches(
            samples, window_s=5, p95_threshold_ms=100, min_samples=2
        )
        self.assertEqual([w.breached for w in windows], [False, True])

    def test_empty_and_order_independent(self) -> None:
        self.assertEqual(sliding_window_breaches([], window_s=1, p95_threshold_ms=1), ())
        samples = [LatencySample(i % 7, i * 13 % 50, i % 3 == 0) for i in range(30)]
        kwargs = {"window_s": 3, "p95_threshold_ms": 40, "max_timeout_rate": 0.3}
        self.assertEqual(
            sliding_window_breaches(samples, **kwargs),
            sliding_window_breaches(samples[::-1], **kwargs),
        )

    def test_invalid_parameters(self) -> None:
        samples = [LatencySample(0, 1)]
        cases = [
            ({"window_s": 0, "p95_threshold_ms": 1}, "window_s must be finite and positive"),
            ({"window_s": math.inf, "p95_threshold_ms": 1}, "window_s must be finite"),
            ({"window_s": True, "p95_threshold_ms": 1}, "window_s must be a real number"),
            ({"window_s": 1, "p95_threshold_ms": -1}, "p95_threshold_ms must be finite"),
            (
                {"window_s": 1, "p95_threshold_ms": 1, "max_timeout_rate": 1.5},
                "max_timeout_rate must be at most 1",
            ),
            (
                {"window_s": 1, "p95_threshold_ms": 1, "min_samples": 0},
                "min_samples must be a positive integer",
            ),
            (
                {"window_s": 1, "p95_threshold_ms": 1, "min_samples": 1.0},
                "min_samples must be a positive integer",
            ),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(RouteLatencyError, message):
                    sliding_window_breaches(samples, **kwargs)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
