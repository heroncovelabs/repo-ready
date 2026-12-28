import dataclasses
import unittest

from repo_ready.d28a_route_latency_078 import (
    LatencySample,
    LatencySummary,
    WindowIndicator,
    percentile,
    sliding_window_breaches,
    summarize,
)


def S(ts: float, lat: float, timed_out: bool = False) -> LatencySample:
    return LatencySample(ts, lat, timed_out)


class TestPercentile(unittest.TestCase):
    def test_nearest_rank_exact_values(self) -> None:
        values = list(range(1, 101))  # 1..100
        self.assertEqual(percentile(values, 50), 50)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile(values, 99), 99)
        self.assertEqual(percentile(values, 100), 100)

    def test_unsorted_input_is_sorted(self) -> None:
        self.assertEqual(percentile([9, 1, 5, 3, 7], 50), 5)

    def test_single_value(self) -> None:
        self.assertEqual(percentile([42.5], 1), 42.5)
        self.assertEqual(percentile([42.5], 100), 42.5)

    def test_no_interpolation(self) -> None:
        # nearest-rank of 10% over 4 values -> rank ceil(0.4)=1
        self.assertEqual(percentile([10, 20, 30, 40], 10), 10)
        # 50% over 4 values -> rank 2 (not interpolated 25)
        self.assertEqual(percentile([10, 20, 30, 40], 50), 20)

    def test_accepts_generator(self) -> None:
        self.assertEqual(percentile((x for x in [3, 1, 2]), 100), 3)

    def test_empty_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            percentile([], 50)

    def test_pct_boundaries(self) -> None:
        with self.assertRaisesRegex(ValueError, "pct"):
            percentile([1], 0)
        with self.assertRaisesRegex(ValueError, "pct"):
            percentile([1], 100.5)
        with self.assertRaisesRegex(ValueError, "pct"):
            percentile([1], -1)

    def test_pct_wrong_type(self) -> None:
        with self.assertRaisesRegex(TypeError, "pct"):
            percentile([1], "50")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "pct"):
            percentile([1], True)  # type: ignore[arg-type]

    def test_pct_nan_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            percentile([1], float("nan"))

    def test_non_numeric_value_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "values item"):
            percentile([1, "2"], 50)  # type: ignore[list-item]

    def test_non_finite_value_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            percentile([1, float("inf")], 50)

    def test_string_values_rejected_as_iterable(self) -> None:
        with self.assertRaisesRegex(TypeError, "iterable"):
            percentile("123", 50)  # type: ignore[arg-type]

    def test_non_iterable_values_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "iterable"):
            percentile(5, 50)  # type: ignore[arg-type]


class TestLatencySample(unittest.TestCase):
    def test_defaults_timed_out_false(self) -> None:
        self.assertFalse(LatencySample(0, 1).timed_out)

    def test_zero_latency_allowed(self) -> None:
        self.assertEqual(S(0, 0).latency_ms, 0)

    def test_negative_latency_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "latency_ms"):
            S(0, -0.1)

    def test_nan_latency_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            S(0, float("nan"))

    def test_infinite_timestamp_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "timestamp_ms"):
            S(float("inf"), 1)

    def test_bool_timestamp_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "timestamp_ms"):
            S(True, 1)  # type: ignore[arg-type]

    def test_string_latency_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "latency_ms"):
            S(0, "10")  # type: ignore[arg-type]

    def test_non_bool_timed_out_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "timed_out"):
            LatencySample(0, 1, 1)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        sample = S(0, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            sample.latency_ms = 2  # type: ignore[misc]


class TestSummarize(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(summarize([]), LatencySummary(0, None, None, None, 0, None))

    def test_happy_path(self) -> None:
        samples = [S(i, float(i), timed_out=(i % 10 == 0)) for i in range(1, 101)]
        result = summarize(samples)
        self.assertEqual(result.count, 100)
        self.assertEqual(result.p50_ms, 50.0)
        self.assertEqual(result.p95_ms, 95.0)
        self.assertEqual(result.p99_ms, 99.0)
        self.assertEqual(result.timeout_count, 10)
        self.assertEqual(result.timeout_rate, 0.1)

    def test_single_sample(self) -> None:
        result = summarize([S(5, 7.5, True)])
        self.assertEqual((result.count, result.p50_ms, result.p99_ms), (1, 7.5, 7.5))
        self.assertEqual(result.timeout_rate, 1.0)

    def test_no_timeouts_rate_zero(self) -> None:
        self.assertEqual(summarize([S(0, 1), S(1, 2)]).timeout_rate, 0.0)

    def test_all_zero_latencies(self) -> None:
        result = summarize([S(0, 0), S(1, 0)])
        self.assertEqual((result.p50_ms, result.p95_ms, result.p99_ms), (0, 0, 0))

    def test_order_of_input_irrelevant(self) -> None:
        a = [S(0, 3), S(1, 1), S(2, 2)]
        self.assertEqual(summarize(a), summarize(list(reversed(a))))

    def test_generator_input(self) -> None:
        self.assertEqual(summarize(S(i, 1) for i in range(3)).count, 3)

    def test_malformed_record_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, r"samples\[1\]"):
            summarize([S(0, 1), (0, 1)])  # type: ignore[list-item]

    def test_dict_record_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, r"samples\[0\]"):
            summarize([{"timestamp_ms": 0, "latency_ms": 1}])  # type: ignore[list-item]

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "iterable"):
            summarize(None)  # type: ignore[arg-type]

    def test_string_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "iterable"):
            summarize("abc")  # type: ignore[arg-type]


class TestSlidingWindow(unittest.TestCase):
    def kw(self, **overrides):
        args = {"window_ms": 10, "threshold_ms": 100}
        args.update(overrides)
        return args

    def test_empty_input(self) -> None:
        self.assertEqual(sliding_window_breaches([], **self.kw()), ())

    def test_one_indicator_per_distinct_timestamp_sorted(self) -> None:
        out = sliding_window_breaches([S(20, 1), S(5, 1), S(5, 2)], **self.kw())
        self.assertEqual([w.end_ms for w in out], [5, 20])

    def test_window_boundaries_half_open(self) -> None:
        # window for end=20 with width 10 is (10, 20]; sample at 10 excluded, 20 included
        samples = [S(10, 500), S(20, 1)]
        out = sliding_window_breaches(samples, **self.kw())
        last = out[-1]
        self.assertEqual((last.start_ms, last.end_ms), (10, 20))
        self.assertEqual(last.count, 1)
        self.assertEqual(last.percentile_ms, 1)
        self.assertFalse(last.breached)

    def test_breach_when_percentile_exceeds_threshold(self) -> None:
        samples = [S(0, 10), S(1, 200), S(2, 300)]
        out = sliding_window_breaches(samples, **self.kw(window_ms=5, pct=100))
        self.assertEqual(out[-1].percentile_ms, 300)
        self.assertTrue(out[-1].breached)
        self.assertFalse(out[0].breached)

    def test_threshold_equality_is_not_breach(self) -> None:
        out = sliding_window_breaches([S(0, 100)], **self.kw())
        self.assertFalse(out[0].breached)

    def test_min_samples_gate(self) -> None:
        samples = [S(0, 500)]
        out = sliding_window_breaches(samples, **self.kw(min_samples=2))
        self.assertEqual(out[0].count, 1)
        self.assertFalse(out[0].breached)
        out2 = sliding_window_breaches(samples + [S(1, 500)], **self.kw(min_samples=2))
        self.assertTrue(out2[-1].breached)

    def test_window_slides_out_old_samples(self) -> None:
        samples = [S(0, 500), S(100, 1)]
        out = sliding_window_breaches(samples, **self.kw())
        self.assertEqual(out[-1].count, 1)
        self.assertFalse(out[-1].breached)

    def test_returns_window_indicator_type(self) -> None:
        out = sliding_window_breaches([S(0, 1)], **self.kw())
        self.assertIsInstance(out[0], WindowIndicator)
        self.assertEqual(out[0].percentile_ms, 1)

    def test_default_pct_is_95(self) -> None:
        samples = [S(i, float(i + 1)) for i in range(20)]  # 1..20 within window 100
        out = sliding_window_breaches(samples, window_ms=100, threshold_ms=18)
        self.assertEqual(out[-1].percentile_ms, 19)  # rank ceil(0.95*20)=19
        self.assertTrue(out[-1].breached)

    def test_deterministic_regardless_of_input_order(self) -> None:
        samples = [S(3, 7), S(1, 2), S(3, 1, True), S(2, 9)]
        self.assertEqual(
            sliding_window_breaches(samples, **self.kw()),
            sliding_window_breaches(list(reversed(samples)), **self.kw()),
        )

    def test_window_ms_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "window_ms"):
            sliding_window_breaches([], **self.kw(window_ms=0))

    def test_window_ms_type_checked(self) -> None:
        with self.assertRaisesRegex(TypeError, "window_ms"):
            sliding_window_breaches([], **self.kw(window_ms="10"))

    def test_threshold_must_be_non_negative(self) -> None:
        with self.assertRaisesRegex(ValueError, "threshold_ms"):
            sliding_window_breaches([], **self.kw(threshold_ms=-1))

    def test_threshold_type_checked(self) -> None:
        with self.assertRaisesRegex(TypeError, "threshold_ms"):
            sliding_window_breaches([], **self.kw(threshold_ms=None))

    def test_pct_out_of_range(self) -> None:
        with self.assertRaisesRegex(ValueError, "pct"):
            sliding_window_breaches([], **self.kw(pct=0))
        with self.assertRaisesRegex(ValueError, "pct"):
            sliding_window_breaches([], **self.kw(pct=101))

    def test_min_samples_must_be_positive_int(self) -> None:
        with self.assertRaisesRegex(ValueError, "min_samples"):
            sliding_window_breaches([], **self.kw(min_samples=0))
        with self.assertRaisesRegex(TypeError, "min_samples"):
            sliding_window_breaches([], **self.kw(min_samples=1.5))
        with self.assertRaisesRegex(TypeError, "min_samples"):
            sliding_window_breaches([], **self.kw(min_samples=True))

    def test_malformed_record_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, r"samples\[0\]"):
            sliding_window_breaches([(0, 1)], **self.kw())  # type: ignore[list-item]

    def test_keyword_only_arguments(self) -> None:
        with self.assertRaises(TypeError):
            sliding_window_breaches([], 10, 100)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
