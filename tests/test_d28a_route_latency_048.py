import unittest

from repo_ready.d28a_route_latency_048 import (
    LatencySample,
    LatencySummary,
    RouteLatencyError,
    WindowIndicator,
    parse_samples,
    percentile,
    sliding_window_breaches,
    summarize,
)


def samples(*pairs, timed_out=()):
    return [LatencySample(t, ms, t in timed_out) for t, ms in pairs]


class PercentileTests(unittest.TestCase):
    def test_nearest_rank_on_one_to_hundred(self):
        values = list(range(100, 0, -1))
        self.assertEqual(percentile(values, 50), 50)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile(values, 99), 99)
        self.assertEqual(percentile(values, 100), 100)

    def test_small_samples_return_observed_values(self):
        self.assertEqual(percentile([7.5], 1), 7.5)
        self.assertEqual(percentile([10, 20, 30, 40], 50), 20)
        self.assertEqual(percentile([10, 20, 30, 40], 51), 30)
        self.assertEqual(percentile([10, 20, 30, 40], 99), 40)

    def test_does_not_mutate_input(self):
        values = [3, 1, 2]
        percentile(values, 50)
        self.assertEqual(values, [3, 1, 2])

    def test_invalid_arguments(self):
        with self.assertRaisesRegex(RouteLatencyError, "no values"):
            percentile([], 50)
        for q in (0, -1, 100.5):
            with self.assertRaisesRegex(RouteLatencyError, r"q must be in \(0, 100\]"):
                percentile([1], q)
        with self.assertRaisesRegex(RouteLatencyError, "q must be a number"):
            percentile([1], True)
        with self.assertRaisesRegex(RouteLatencyError, "q must be finite"):
            percentile([1], float("nan"))


class SampleValidationTests(unittest.TestCase):
    def test_valid_sample_defaults(self):
        sample = LatencySample(1, 0)
        self.assertFalse(sample.timed_out)
        self.assertEqual(sample.latency_ms, 0)

    def test_rejects_bad_fields(self):
        cases = [
            ((1, -0.1), "latency_ms must be >= 0"),
            (("1", 5), "timestamp must be a number, got str"),
            ((1, None), "latency_ms must be a number, got NoneType"),
            ((True, 5), "timestamp must be a number, got bool"),
            ((float("inf"), 5), "timestamp must be finite"),
            ((1, float("nan")), "latency_ms must be finite"),
            ((1, 5, "yes"), "timed_out must be a bool, got str"),
        ]
        for args, message in cases:
            with self.subTest(args=args):
                with self.assertRaisesRegex(RouteLatencyError, message):
                    LatencySample(*args)

    def test_error_is_value_error(self):
        with self.assertRaises(ValueError):
            LatencySample(1, -1)


class ParseSamplesTests(unittest.TestCase):
    def test_parses_and_sorts_deterministically(self):
        records = [
            {"timestamp": 3, "latency_ms": 10},
            {"timestamp": 1, "latency_ms": 30, "timed_out": True},
            {"timestamp": 1, "latency_ms": 20},
        ]
        self.assertEqual(
            parse_samples(records),
            (LatencySample(1, 20), LatencySample(1, 30, True), LatencySample(3, 10)),
        )

    def test_empty_input(self):
        self.assertEqual(parse_samples([]), ())

    def test_malformed_records(self):
        cases = [
            (["nope"], "record 0: expected a mapping, got str"),
            ([{"timestamp": 1}], "record 0: missing key\\(s\\) latency_ms"),
            ([{}], "record 0: missing key\\(s\\) timestamp, latency_ms"),
            (
                [{"timestamp": 1, "latency_ms": 1}, {"timestamp": 1, "latency_ms": 1, "z": 0, "a": 0}],
                "record 1: unknown key\\(s\\) a, z",
            ),
            ([{"timestamp": 1, "latency_ms": -5}], "record 0: latency_ms must be >= 0"),
            ([{"timestamp": 1, "latency_ms": 5, "timed_out": 1}], "record 0: timed_out must be a bool"),
        ]
        for records, message in cases:
            with self.subTest(records=records):
                with self.assertRaisesRegex(RouteLatencyError, message):
                    parse_samples(records)


class SummarizeTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(
            summarize([]),
            LatencySummary(count=0, timeout_count=0, timeout_rate=0.0, p50=None, p95=None, p99=None),
        )

    def test_happy_path(self):
        data = [LatencySample(i, float(i), timed_out=i > 95) for i in range(1, 101)]
        self.assertEqual(
            summarize(reversed(data)),
            LatencySummary(count=100, timeout_count=5, timeout_rate=0.05, p50=50.0, p95=95.0, p99=99.0),
        )

    def test_single_sample(self):
        summary = summarize([LatencySample(0, 12.5, True)])
        self.assertEqual((summary.p50, summary.p95, summary.p99), (12.5, 12.5, 12.5))
        self.assertEqual(summary.timeout_rate, 1.0)

    def test_rejects_non_samples(self):
        with self.assertRaisesRegex(RouteLatencyError, "sample 1: expected LatencySample, got dict"):
            summarize([LatencySample(0, 1), {"timestamp": 0, "latency_ms": 1}])


class SlidingWindowTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(sliding_window_breaches([], window_s=10, threshold_ms=100), ())

    def test_window_bounds_and_breaches(self):
        data = samples((0, 50), (5, 150), (10, 60), (16, 70))
        result = sliding_window_breaches(reversed(data), window_s=10, threshold_ms=100, q=50)
        self.assertEqual(
            result,
            (
                WindowIndicator(-10, 0, 1, 50, False),
                WindowIndicator(-5, 5, 2, 50, False),
                # start bound is exclusive: the sample at t=0 drops out of (0, 10].
                WindowIndicator(0, 10, 2, 60, False),
                WindowIndicator(6, 16, 2, 60, False),
            ),
        )
        p95 = sliding_window_breaches(data, window_s=10, threshold_ms=100)
        self.assertEqual([w.breached for w in p95], [False, True, True, False])
        self.assertEqual([w.value_ms for w in p95], [50, 150, 150, 70])

    def test_threshold_is_strict(self):
        result = sliding_window_breaches(samples((0, 100)), window_s=1, threshold_ms=100)
        self.assertFalse(result[0].breached)
        result = sliding_window_breaches(samples((0, 100.001)), window_s=1, threshold_ms=100)
        self.assertTrue(result[0].breached)

    def test_duplicate_timestamps_produce_one_window(self):
        data = samples((1, 10), (1, 300), (2, 20))
        result = sliding_window_breaches(data, window_s=5, threshold_ms=200, q=99)
        self.assertEqual([(w.window_end, w.count, w.breached) for w in result], [(1, 2, True), (2, 3, True)])

    def test_is_deterministic(self):
        data = samples((3, 5), (1, 9), (2, 7), (1, 4))
        first = sliding_window_breaches(data, window_s=2, threshold_ms=6)
        second = sliding_window_breaches(list(reversed(data)), window_s=2, threshold_ms=6)
        self.assertEqual(first, second)

    def test_invalid_arguments(self):
        data = samples((0, 1))
        cases = [
            ({"window_s": 0, "threshold_ms": 1}, "window_s must be > 0"),
            ({"window_s": "5", "threshold_ms": 1}, "window_s must be a number"),
            ({"window_s": 1, "threshold_ms": -1}, "threshold_ms must be >= 0"),
            ({"window_s": 1, "threshold_ms": float("inf")}, "threshold_ms must be finite"),
            ({"window_s": 1, "threshold_ms": 1, "q": 0}, r"q must be in \(0, 100\]"),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(RouteLatencyError, message):
                    sliding_window_breaches(data, **kwargs)
        with self.assertRaisesRegex(RouteLatencyError, "sample 0: expected LatencySample, got tuple"):
            sliding_window_breaches([(0, 1)], window_s=1, threshold_ms=1)


if __name__ == "__main__":
    unittest.main()
