import dataclasses
import unittest

from repo_ready.d28a_route_latency_128 import (
    LatencySummary,
    Sample,
    WindowBreach,
    coerce_samples,
    nearest_rank_percentile,
    sliding_window_breaches,
    summarize,
)


def _samples(*latencies: float) -> list[Sample]:
    return [Sample(timestamp=float(i), latency_ms=v) for i, v in enumerate(latencies)]


class SampleValidationTest(unittest.TestCase):
    def test_valid_sample_defaults_timed_out_false(self) -> None:
        self.assertFalse(Sample(1.0, 5.0).timed_out)

    def test_rejects_negative_timestamp(self) -> None:
        with self.assertRaisesRegex(ValueError, "timestamp must be non-negative"):
            Sample(-1.0, 5.0)

    def test_rejects_nan_latency(self) -> None:
        with self.assertRaisesRegex(ValueError, "latency_ms must be finite"):
            Sample(1.0, float("nan"))

    def test_rejects_infinite_timestamp(self) -> None:
        with self.assertRaisesRegex(ValueError, "timestamp must be finite"):
            Sample(float("inf"), 1.0)

    def test_rejects_bool_latency(self) -> None:
        with self.assertRaisesRegex(TypeError, "latency_ms must be a number"):
            Sample(1.0, True)

    def test_rejects_string_latency(self) -> None:
        with self.assertRaisesRegex(TypeError, "latency_ms must be a number"):
            Sample(1.0, "5")

    def test_rejects_non_bool_timed_out(self) -> None:
        with self.assertRaisesRegex(TypeError, "timed_out must be a bool"):
            Sample(1.0, 5.0, timed_out=1)  # type: ignore[arg-type]

    def test_sample_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Sample(1.0, 5.0).latency_ms = 6.0  # type: ignore[misc]


class CoerceSamplesTest(unittest.TestCase):
    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(coerce_samples([]), ())

    def test_mapping_records_are_converted(self) -> None:
        result = coerce_samples([{"timestamp": 2, "latency_ms": 10, "timed_out": True}])
        self.assertEqual(result, (Sample(2, 10, True),))

    def test_timed_out_defaults_to_false_in_mapping(self) -> None:
        self.assertFalse(coerce_samples([{"timestamp": 0, "latency_ms": 1}])[0].timed_out)

    def test_output_is_sorted_deterministically(self) -> None:
        records = [
            {"timestamp": 5, "latency_ms": 1},
            {"timestamp": 1, "latency_ms": 9},
            {"timestamp": 1, "latency_ms": 3, "timed_out": True},
            {"timestamp": 1, "latency_ms": 3, "timed_out": False},
        ]
        result = coerce_samples(records)
        self.assertEqual(
            [(s.timestamp, s.latency_ms, s.timed_out) for s in result],
            [(1, 3, False), (1, 3, True), (1, 9, False), (5, 1, False)],
        )
        self.assertEqual(result, coerce_samples(reversed(records)))

    def test_rejects_string_input(self) -> None:
        with self.assertRaisesRegex(TypeError, "iterable of Sample or mapping"):
            coerce_samples("abc")

    def test_rejects_single_mapping_instead_of_list(self) -> None:
        with self.assertRaisesRegex(TypeError, "iterable of Sample or mapping"):
            coerce_samples({"timestamp": 0, "latency_ms": 1})

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaisesRegex(TypeError, "iterable of Sample or mapping"):
            coerce_samples(42)  # type: ignore[arg-type]

    def test_rejects_non_mapping_record_with_index(self) -> None:
        with self.assertRaisesRegex(TypeError, r"record 1: must be a Sample or mapping, got int"):
            coerce_samples([Sample(0, 1), 7])

    def test_rejects_missing_latency_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 0: missing key 'latency_ms'"):
            coerce_samples([{"timestamp": 0}])

    def test_rejects_missing_timestamp_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 0: missing key 'timestamp'"):
            coerce_samples([{"latency_ms": 1}])

    def test_rejects_unknown_keys(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 0: unknown keys: extra"):
            coerce_samples([{"timestamp": 0, "latency_ms": 1, "extra": 2}])

    def test_reports_invalid_value_with_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 2: latency_ms must be non-negative"):
            coerce_samples([Sample(0, 1), Sample(1, 2), {"timestamp": 2, "latency_ms": -3}])

    def test_reports_wrong_type_with_record_index(self) -> None:
        with self.assertRaisesRegex(TypeError, "record 0: timestamp must be a number"):
            coerce_samples([{"timestamp": None, "latency_ms": 1}])


class NearestRankPercentileTest(unittest.TestCase):
    def test_median_of_four_uses_lower_middle_rank(self) -> None:
        self.assertEqual(nearest_rank_percentile([1, 2, 3, 4], 50), 2)

    def test_median_of_odd_count(self) -> None:
        self.assertEqual(nearest_rank_percentile([1, 2, 3, 4, 5], 50), 3)

    def test_p95_of_twenty_is_nineteenth_value(self) -> None:
        values = list(range(1, 21))
        self.assertEqual(nearest_rank_percentile(values, 95), 19)

    def test_p100_is_maximum(self) -> None:
        self.assertEqual(nearest_rank_percentile([1, 5, 9], 100), 9)

    def test_tiny_percentile_gives_minimum(self) -> None:
        self.assertEqual(nearest_rank_percentile([1, 5, 9], 0.001), 1)

    def test_single_value_is_every_percentile(self) -> None:
        self.assertEqual(nearest_rank_percentile([7.5], 99), 7.5)

    def test_exact_fraction_boundary_is_not_rounded_up(self) -> None:
        # 0.1 is not exact in binary; 10% of 10 values must still be rank 1.
        self.assertEqual(nearest_rank_percentile(list(range(1, 11)), 10), 1)

    def test_rejects_empty_sequence(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty sequence"):
            nearest_rank_percentile([], 50)

    def test_rejects_zero_percentile(self) -> None:
        with self.assertRaisesRegex(ValueError, r"percentile must be in \(0, 100\]"):
            nearest_rank_percentile([1], 0)

    def test_rejects_percentile_above_100(self) -> None:
        with self.assertRaisesRegex(ValueError, r"percentile must be in \(0, 100\]"):
            nearest_rank_percentile([1], 100.5)

    def test_rejects_nan_percentile(self) -> None:
        with self.assertRaisesRegex(ValueError, "percentile must be finite"):
            nearest_rank_percentile([1], float("nan"))

    def test_rejects_bool_percentile(self) -> None:
        with self.assertRaisesRegex(TypeError, "percentile must be a number"):
            nearest_rank_percentile([1], True)

    def test_rejects_unsorted_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "sorted in ascending order"):
            nearest_rank_percentile([2, 1], 50)

    def test_rejects_negative_value(self) -> None:
        with self.assertRaisesRegex(ValueError, "value 0 must be non-negative"):
            nearest_rank_percentile([-1, 2], 50)

    def test_rejects_non_numeric_value(self) -> None:
        with self.assertRaisesRegex(TypeError, "value 1 must be a number"):
            nearest_rank_percentile([1, "2"], 50)  # type: ignore[list-item]


class SummarizeTest(unittest.TestCase):
    def test_empty_input_has_undefined_fields_as_none(self) -> None:
        self.assertEqual(summarize([]), LatencySummary(0, None, None, None, 0, None))

    def test_single_sample(self) -> None:
        result = summarize([Sample(0, 12.5, timed_out=True)])
        self.assertEqual(result, LatencySummary(1, 12.5, 12.5, 12.5, 1, 1.0))

    def test_percentiles_of_hundred_latencies(self) -> None:
        result = summarize(_samples(*range(1, 101)))
        self.assertEqual((result.p50_ms, result.p95_ms, result.p99_ms), (50, 95, 99))
        self.assertEqual(result.count, 100)

    def test_percentiles_do_not_depend_on_input_order(self) -> None:
        values = [9, 1, 7, 3, 5]
        forward = summarize(_samples(*values))
        backward = summarize(_samples(*reversed(values)))
        self.assertEqual(forward, backward)

    def test_timeout_rate_counts_timed_out_samples(self) -> None:
        records = [{"timestamp": i, "latency_ms": 1, "timed_out": i % 4 == 0} for i in range(8)]
        result = summarize(records)
        self.assertEqual(result.timeout_count, 2)
        self.assertEqual(result.timeout_rate, 0.25)

    def test_no_timeouts_gives_zero_rate(self) -> None:
        self.assertEqual(summarize(_samples(1, 2)).timeout_rate, 0.0)

    def test_zero_latency_is_allowed(self) -> None:
        self.assertEqual(summarize(_samples(0, 0)).p50_ms, 0)

    def test_malformed_record_propagates_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1: missing key 'latency_ms'"):
            summarize([{"timestamp": 0, "latency_ms": 1}, {"timestamp": 1}])


class SlidingWindowBreachTest(unittest.TestCase):
    def test_empty_input_gives_no_windows(self) -> None:
        self.assertEqual(sliding_window_breaches([], window_s=10, threshold_ms=5), ())

    def test_window_breach_when_percentile_exceeds_threshold(self) -> None:
        records = [Sample(0, 10), Sample(1, 500)]
        result = sliding_window_breaches(records, window_s=5, threshold_ms=100, percentile=100)
        self.assertEqual(result[0], WindowBreach(0.0, 5.0, 2, 500, True))

    def test_latency_equal_to_threshold_is_not_a_breach(self) -> None:
        result = sliding_window_breaches([Sample(0, 100)], window_s=1, threshold_ms=100)
        self.assertFalse(result[0].breached)

    def test_window_end_is_exclusive(self) -> None:
        records = [Sample(0, 1), Sample(10, 999)]
        result = sliding_window_breaches(records, window_s=10, threshold_ms=5)
        self.assertEqual([w.count for w in result], [1, 1])
        self.assertEqual(result[0].end, 10.0)
        self.assertFalse(result[0].breached)

    def test_windows_start_at_each_distinct_timestamp_in_order(self) -> None:
        records = [Sample(3, 1), Sample(1, 1), Sample(1, 2), Sample(2, 1)]
        result = sliding_window_breaches(records, window_s=1, threshold_ms=0)
        self.assertEqual([w.start for w in result], [1.0, 2.0, 3.0])
        self.assertEqual(result[0].count, 2)

    def test_min_samples_filters_sparse_windows(self) -> None:
        records = [Sample(0, 1), Sample(1, 1), Sample(50, 1)]
        result = sliding_window_breaches(records, window_s=5, threshold_ms=0, min_samples=2)
        self.assertEqual([w.start for w in result], [0.0])

    def test_default_percentile_is_p95(self) -> None:
        records = [Sample(0, float(v)) for v in range(1, 21)]
        result = sliding_window_breaches(records, window_s=100, threshold_ms=18)
        self.assertEqual(result[0].percentile_ms, 19)
        self.assertTrue(result[0].breached)

    def test_rejects_non_positive_window(self) -> None:
        with self.assertRaisesRegex(ValueError, "window_s must be positive"):
            sliding_window_breaches([], window_s=0, threshold_ms=1)

    def test_rejects_negative_threshold(self) -> None:
        with self.assertRaisesRegex(ValueError, "threshold_ms must be non-negative"):
            sliding_window_breaches([], window_s=1, threshold_ms=-1)

    def test_rejects_invalid_percentile(self) -> None:
        with self.assertRaisesRegex(ValueError, r"percentile must be in \(0, 100\]"):
            sliding_window_breaches([], window_s=1, threshold_ms=1, percentile=0)

    def test_rejects_bool_min_samples(self) -> None:
        with self.assertRaisesRegex(TypeError, "min_samples must be an int"):
            sliding_window_breaches([], window_s=1, threshold_ms=1, min_samples=True)

    def test_rejects_zero_min_samples(self) -> None:
        with self.assertRaisesRegex(ValueError, "min_samples must be at least 1"):
            sliding_window_breaches([], window_s=1, threshold_ms=1, min_samples=0)

    def test_rejects_non_finite_window(self) -> None:
        with self.assertRaisesRegex(ValueError, "window_s must be finite"):
            sliding_window_breaches([], window_s=float("inf"), threshold_ms=1)

    def test_malformed_record_propagates_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 0: unknown keys: bogus"):
            sliding_window_breaches([{"timestamp": 0, "latency_ms": 1, "bogus": 1}], window_s=1, threshold_ms=1)


if __name__ == "__main__":
    unittest.main()
