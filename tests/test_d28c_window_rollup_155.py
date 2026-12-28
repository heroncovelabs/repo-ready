import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_155 import (
    MAX_WINDOWS,
    MetricSample,
    MetricSummary,
    WindowBucket,
    percentile,
    rollup_windows,
    summarize,
)

UTC = timezone.utc
T0 = datetime(2026, 1, 1, tzinfo=UTC)
MIN = timedelta(minutes=1)


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def sample(minutes: float, value: float) -> dict:
    return {"timestamp": at(minutes), "value": value}


class TestMetricSample(unittest.TestCase):
    def test_converts_timestamp_to_utc(self) -> None:
        offset = timezone(timedelta(hours=2))
        s = MetricSample(datetime(2026, 1, 1, 2, 0, tzinfo=offset), 1)
        self.assertEqual(s.timestamp, T0)
        self.assertEqual(s.timestamp.utcoffset(), timedelta(0))

    def test_value_is_float(self) -> None:
        self.assertIsInstance(MetricSample(T0, 3).value, float)

    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            MetricSample(datetime(2026, 1, 1), 1.0)

    def test_rejects_wrong_timestamp_type(self) -> None:
        with self.assertRaises(TypeError):
            MetricSample(1700000000, 1.0)  # type: ignore[arg-type]

    def test_rejects_bool_value(self) -> None:
        with self.assertRaises(TypeError):
            MetricSample(T0, True)  # type: ignore[arg-type]

    def test_rejects_non_numeric_value(self) -> None:
        with self.assertRaises(TypeError):
            MetricSample(T0, "1.0")  # type: ignore[arg-type]

    def test_rejects_non_finite_value(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                MetricSample(T0, bad)

    def test_rejects_too_large_int(self) -> None:
        with self.assertRaises(ValueError):
            MetricSample(T0, 10**400)

    def test_is_frozen(self) -> None:
        s = MetricSample(T0, 1.0)
        with self.assertRaises(FrozenInstanceError):
            s.value = 2.0  # type: ignore[misc]


class TestSummarize(unittest.TestCase):
    def test_summary_statistics(self) -> None:
        result = summarize([4, 1, 3, 2])
        self.assertEqual(
            result,
            MetricSummary(count=4, total=10.0, minimum=1.0, maximum=4.0,
                          mean=2.5, p50=2.0, p95=4.0),
        )

    def test_single_value(self) -> None:
        result = summarize([7])
        self.assertEqual((result.p50, result.p95, result.mean), (7.0, 7.0, 7.0))

    def test_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            summarize([])

    def test_non_iterable_raises(self) -> None:
        with self.assertRaises(TypeError):
            summarize(5)  # type: ignore[arg-type]

    def test_string_is_not_a_value_sequence(self) -> None:
        with self.assertRaises(TypeError):
            summarize("123")  # type: ignore[arg-type]

    def test_bad_element_raises(self) -> None:
        with self.assertRaises(TypeError):
            summarize([1, [2]])  # type: ignore[list-item]

    def test_bool_element_raises(self) -> None:
        with self.assertRaises(TypeError):
            summarize([1, True])  # type: ignore[list-item]

    def test_nan_element_raises(self) -> None:
        with self.assertRaises(ValueError):
            summarize([1.0, float("nan")])

    def test_sum_overflow_raises(self) -> None:
        with self.assertRaises(ValueError):
            summarize([1e308, 1e308])


class TestPercentile(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        values = list(range(1, 21))  # 1..20
        self.assertEqual(percentile(values, 50), 10)
        self.assertEqual(percentile(values, 95), 19)
        self.assertEqual(percentile(values, 100), 20)

    def test_low_percentile_returns_minimum(self) -> None:
        self.assertEqual(percentile([3, 1, 2], 0.001), 1)

    def test_order_of_input_is_irrelevant(self) -> None:
        self.assertEqual(percentile([5, 1, 9, 3], 50), percentile([9, 3, 5, 1], 50))

    def test_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            percentile([], 50)

    def test_pct_zero_raises(self) -> None:
        with self.assertRaises(ValueError):
            percentile([1, 2], 0)

    def test_pct_above_hundred_raises(self) -> None:
        with self.assertRaises(ValueError):
            percentile([1, 2], 100.5)

    def test_pct_nan_raises(self) -> None:
        with self.assertRaises(ValueError):
            percentile([1, 2], float("nan"))

    def test_pct_bool_raises(self) -> None:
        with self.assertRaises(TypeError):
            percentile([1, 2], True)  # type: ignore[arg-type]

    def test_pct_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            percentile([1, 2], "50")  # type: ignore[arg-type]


class TestRollupHappyPath(unittest.TestCase):
    def test_fixed_windows_aligned_to_epoch_and_summarized(self) -> None:
        samples = [sample(0.5, 1.0), sample(1.0, 3.0), sample(1.5, 2.0)]
        buckets = rollup_windows(samples, width=MIN)
        self.assertEqual([b.start for b in buckets], [at(0), at(1)])
        self.assertEqual([b.end for b in buckets], [at(1), at(2)])
        first, second = buckets
        self.assertEqual((first.count, first.total, first.minimum, first.maximum),
                         (1, 1.0, 1.0, 1.0))
        self.assertEqual((second.count, second.total, second.mean), (2, 5.0, 2.5))
        self.assertEqual((second.p50, second.p95), (2.0, 3.0))
        self.assertFalse(second.is_gap)

    def test_boundary_belongs_to_the_window_that_starts_there(self) -> None:
        buckets = rollup_windows([sample(0, 1.0), sample(1, 2.0)], width=MIN)
        self.assertEqual([b.count for b in buckets], [1, 1])
        self.assertEqual(buckets[1].start, at(1))

    def test_tumbling_windows_anchored_at_origin(self) -> None:
        buckets = rollup_windows(
            [sample(0, 1.0), sample(2, 4.0)],
            width=timedelta(minutes=2),
            origin=at(1),
        )
        self.assertEqual([b.start for b in buckets], [at(-1), at(1)])
        self.assertEqual([b.count for b in buckets], [1, 1])

    def test_origin_accepts_iso_string(self) -> None:
        buckets = rollup_windows(
            [sample(0, 1.0)], width=MIN, origin="2025-12-31T23:00:30+00:00"
        )
        self.assertEqual(buckets[0].start, at(-1) + timedelta(seconds=30))

    def test_timestamp_iso_string_and_offset_are_converted(self) -> None:
        buckets = rollup_windows(
            [{"timestamp": "2026-01-01T03:00:30+02:00", "value": 2}], width=MIN
        )
        self.assertEqual(buckets[0].start, at(60))
        self.assertEqual(buckets[0].start.tzinfo, UTC)

    def test_metric_sample_instances_accepted(self) -> None:
        buckets = rollup_windows([MetricSample(at(0), 1), MetricSample(at(0), 3)], width=MIN)
        self.assertEqual((buckets[0].count, buckets[0].total), (2, 4.0))

    def test_mixed_records_accepted(self) -> None:
        buckets = rollup_windows([MetricSample(at(0), 1), sample(0, 5)], width=MIN)
        self.assertEqual(buckets[0].count, 2)

    def test_input_order_does_not_change_output(self) -> None:
        forward = [sample(0, 1), sample(3, 2), sample(5, 9)]
        backward = list(reversed(forward))
        self.assertEqual(rollup_windows(forward, width=MIN),
                         rollup_windows(backward, width=MIN))

    def test_output_sorted_by_start(self) -> None:
        buckets = rollup_windows([sample(5, 1), sample(0, 1), sample(2, 1)], width=MIN)
        starts = [b.start for b in buckets]
        self.assertEqual(starts, sorted(starts))

    def test_returns_window_bucket_instances(self) -> None:
        buckets = rollup_windows([sample(0, 1)], width=MIN)
        self.assertIsInstance(buckets[0], WindowBucket)

    def test_negative_timestamps_before_epoch(self) -> None:
        buckets = rollup_windows(
            [{"timestamp": "1969-12-31T23:59:30Z", "value": 1}], width=MIN
        )
        self.assertEqual(buckets[0].start, datetime(1969, 12, 31, 23, 59, tzinfo=UTC))


class TestGapFilling(unittest.TestCase):
    def test_missing_windows_filled_with_empty_buckets(self) -> None:
        buckets = rollup_windows([sample(0, 1.0), sample(3, 2.0)], width=MIN)
        self.assertEqual([b.count for b in buckets], [1, 0, 0, 1])
        gap = buckets[1]
        self.assertTrue(gap.is_gap)
        self.assertEqual((gap.total, gap.minimum, gap.maximum), (0.0, None, None))
        self.assertEqual((gap.mean, gap.p50, gap.p95), (None, None, None))
        self.assertEqual(gap.start, at(1))
        self.assertEqual(gap.end, at(2))

    def test_fill_gaps_false_omits_empty_windows(self) -> None:
        buckets = rollup_windows(
            [sample(0, 1.0), sample(3, 2.0)], width=MIN, fill_gaps=False
        )
        self.assertEqual([b.start for b in buckets], [at(0), at(3)])

    def test_explicit_range_fills_leading_and_trailing_gaps(self) -> None:
        buckets = rollup_windows(
            [sample(2, 1.0)], width=MIN, start=at(0), end=at(5)
        )
        self.assertEqual([b.count for b in buckets], [0, 0, 1, 0, 0])
        self.assertEqual(buckets[0].start, at(0))
        self.assertEqual(buckets[-1].end, at(5))

    def test_explicit_range_ignores_samples_outside(self) -> None:
        buckets = rollup_windows(
            [sample(-1, 9.0), sample(1, 1.0), sample(5, 9.0)],
            width=MIN, start=at(0), end=at(3),
        )
        self.assertEqual([b.count for b in buckets], [0, 1, 0])

    def test_end_is_exclusive(self) -> None:
        buckets = rollup_windows([sample(3, 1.0)], width=MIN, start=at(0), end=at(3))
        self.assertEqual(sum(b.count for b in buckets), 0)
        self.assertEqual(len(buckets), 3)

    def test_empty_inputs_with_range_yield_gap_buckets(self) -> None:
        buckets = rollup_windows([], width=MIN, start=at(0), end=at(2))
        self.assertEqual([b.count for b in buckets], [0, 0])

    def test_empty_inputs_without_range_yield_nothing(self) -> None:
        self.assertEqual(rollup_windows([], width=MIN), [])

    def test_empty_inputs_with_range_and_no_fill_yield_nothing(self) -> None:
        self.assertEqual(
            rollup_windows([], width=MIN, start=at(0), end=at(2), fill_gaps=False), []
        )

    def test_range_entirely_outside_samples_without_fill(self) -> None:
        self.assertEqual(
            rollup_windows([sample(10, 1.0)], width=MIN, start=at(0), end=at(2),
                           fill_gaps=False),
            [],
        )

    def test_window_count_limit_is_enforced(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows(
                [], width=timedelta(microseconds=1),
                start=at(0), end=at(0) + timedelta(seconds=MAX_WINDOWS),
            )


class TestBoundaryValues(unittest.TestCase):
    def test_single_microsecond_windows(self) -> None:
        width = timedelta(microseconds=1)
        base = T0 + timedelta(microseconds=5)
        buckets = rollup_windows(
            [{"timestamp": base, "value": 1}], width=width
        )
        self.assertEqual(len(buckets), 1)
        self.assertEqual(buckets[0].end - buckets[0].start, width)

    def test_zero_value_counts(self) -> None:
        buckets = rollup_windows([sample(0, 0)], width=MIN)
        self.assertEqual((buckets[0].count, buckets[0].total), (1, 0.0))

    def test_negative_values_counts(self) -> None:
        buckets = rollup_windows([sample(0, -2), sample(0, -4)], width=MIN)
        self.assertEqual((buckets[0].minimum, buckets[0].maximum), (-4.0, -2.0))

    def test_huge_finite_value_is_accepted(self) -> None:
        buckets = rollup_windows([sample(0, 1e300)], width=MIN)
        self.assertEqual(buckets[0].maximum, 1e300)

    def test_large_int_within_float_range_accepted(self) -> None:
        buckets = rollup_windows([sample(0, 10**300)], width=MIN)
        self.assertEqual(buckets[0].maximum, float(10**300))


class TestInvalidInput(unittest.TestCase):
    def test_samples_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows(5, width=MIN)  # type: ignore[arg-type]

    def test_samples_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows("abc", width=MIN)  # type: ignore[arg-type]

    def test_samples_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows({"timestamp": at(0), "value": 1}, width=MIN)  # type: ignore[arg-type]

    def test_record_must_be_mapping_or_sample(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([(at(0), 1)], width=MIN)  # type: ignore[list-item]

    def test_record_missing_key(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([{"timestamp": at(0)}], width=MIN)

    def test_record_unknown_key(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([{"timestamp": at(0), "value": 1, "unit": "ms"}], width=MIN)

    def test_record_bad_value_type_names_sample(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            rollup_windows([sample(0, 1), {"timestamp": at(0), "value": [1]}], width=MIN)
        self.assertIn("sample 1", str(ctx.exception))

    def test_record_bool_value(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([{"timestamp": at(0), "value": False}], width=MIN)

    def test_record_nan_value(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, float("nan"))], width=MIN)

    def test_record_too_large_int(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, 10**400)], width=MIN)

    def test_record_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([{"timestamp": "2026-01-01T00:00:00", "value": 1}], width=MIN)

    def test_record_bad_timestamp_string(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([{"timestamp": "yesterday", "value": 1}], width=MIN)

    def test_record_timestamp_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([{"timestamp": 1767225600, "value": 1}], width=MIN)

    def test_record_timestamp_list_is_not_hashed_or_compared(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([{"timestamp": [at(0)], "value": 1}], width=MIN)

    def test_width_must_be_timedelta(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([sample(0, 1)], width=60)  # type: ignore[arg-type]

    def test_width_must_be_positive(self) -> None:
        for bad in (timedelta(0), timedelta(seconds=-1)):
            with self.subTest(width=bad), self.assertRaises(ValueError):
                rollup_windows([sample(0, 1)], width=bad)

    def test_origin_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([sample(0, 1)], width=MIN, origin=0)  # type: ignore[arg-type]

    def test_origin_naive(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, 1)], width=MIN, origin=datetime(2026, 1, 1))

    def test_start_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([], width=MIN, start=1767225600)  # type: ignore[arg-type]

    def test_end_naive(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([], width=MIN, start=at(0), end=datetime(2026, 1, 1))

    def test_start_not_before_end(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([], width=MIN, start=at(1), end=at(1))

    def test_fill_gaps_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([sample(0, 1)], width=MIN, fill_gaps=0)  # type: ignore[arg-type]

    def test_window_arithmetic_overflow_is_value_error(self) -> None:
        late = datetime(9999, 12, 31, 23, 59, tzinfo=UTC)
        with self.assertRaises(ValueError):
            rollup_windows([{"timestamp": late, "value": 1}],
                           width=timedelta(days=1))


if __name__ == "__main__":
    unittest.main()
