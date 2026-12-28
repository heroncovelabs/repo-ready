import unittest
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_115 import (
    MetricSample,
    WindowRollup,
    parse_sample,
    percentile,
    rollup_windows,
)

UTC = timezone.utc
MIN = timedelta(minutes=1)


def at(minute: int, second: int = 0) -> datetime:
    return datetime(2026, 1, 1, 0, minute, second, tzinfo=UTC)


def sample(minute: int, value: float, second: int = 0) -> MetricSample:
    return MetricSample(timestamp=at(minute, second), value=value)


class TestPercentile(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(percentile(values, 50), 2.0)
        self.assertEqual(percentile(values, 95), 4.0)
        self.assertEqual(percentile(values, 25), 1.0)

    def test_single_value(self) -> None:
        self.assertEqual(percentile([7.5], 50), 7.5)
        self.assertEqual(percentile([7.5], 95), 7.5)

    def test_hundred_percent_is_max(self) -> None:
        self.assertEqual(percentile([1.0, 9.0], 100), 9.0)

    def test_tiny_percent_is_min(self) -> None:
        self.assertEqual(percentile([1.0, 9.0], 0.0001), 1.0)

    def test_empty_list_rejected(self) -> None:
        with self.assertRaises(ValueError):
            percentile([], 50)

    def test_non_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            percentile((1.0,), 50)  # type: ignore[arg-type]

    def test_pct_out_of_range_rejected(self) -> None:
        for bad in (0, -1, 100.5, float("nan"), float("inf")):
            with self.subTest(pct=bad), self.assertRaises(ValueError):
                percentile([1.0], bad)

    def test_pct_wrong_type_rejected(self) -> None:
        for bad in ("50", None, True):
            with self.subTest(pct=bad), self.assertRaises(TypeError):
                percentile([1.0], bad)  # type: ignore[arg-type]


class TestParseSample(unittest.TestCase):
    def test_iso_string_with_z_is_normalised_to_utc(self) -> None:
        s = parse_sample({"timestamp": "2026-01-01T02:00:00+02:00", "value": 3})
        self.assertEqual(s.timestamp, at(0))
        self.assertEqual(s.timestamp.utcoffset(), timedelta(0))
        self.assertEqual(s.value, 3.0)

    def test_z_suffix_accepted(self) -> None:
        s = parse_sample({"timestamp": "2026-01-01T00:00:30Z", "value": 1.5})
        self.assertEqual(s.timestamp, at(0, 30))

    def test_aware_datetime_accepted(self) -> None:
        s = parse_sample({"timestamp": at(5), "value": 1})
        self.assertEqual(s.timestamp, at(5))

    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_sample({"timestamp": datetime(2026, 1, 1), "value": 1})

    def test_naive_iso_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_sample({"timestamp": "2026-01-01T00:00:00", "value": 1})

    def test_malformed_iso_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_sample({"timestamp": "yesterday", "value": 1})

    def test_timestamp_wrong_type_rejected(self) -> None:
        for bad in (1767225600, None, [at(0)]):
            with self.subTest(ts=bad), self.assertRaises(TypeError):
                parse_sample({"timestamp": bad, "value": 1})

    def test_missing_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_sample({"value": 1})
        with self.assertRaises(ValueError):
            parse_sample({"timestamp": at(0)})

    def test_non_mapping_rejected(self) -> None:
        for bad in ([at(0), 1], "x", None, 3):
            with self.subTest(record=bad), self.assertRaises(TypeError):
                parse_sample(bad)

    def test_bool_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_sample({"timestamp": at(0), "value": True})

    def test_string_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_sample({"timestamp": at(0), "value": "1.0"})

    def test_list_value_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            parse_sample({"timestamp": at(0), "value": [1]})

    def test_non_finite_value_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                parse_sample({"timestamp": at(0), "value": bad})

    def test_huge_int_value_raises_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            parse_sample({"timestamp": at(0), "value": 10**400})

    def test_metric_sample_is_frozen(self) -> None:
        s = sample(0, 1.0)
        with self.assertRaises(FrozenInstanceError):
            s.value = 2.0  # type: ignore[misc]


class TestRollupHappyPath(unittest.TestCase):
    def test_tumbling_windows_with_summaries(self) -> None:
        samples = [sample(0, 1.0), sample(0, 3.0), sample(1, 10.0), sample(1, 20.0)]
        out = rollup_windows(samples, MIN)
        self.assertEqual([r.window_start for r in out], [at(0), at(1)])
        first, second = out
        self.assertEqual(first.count, 2)
        self.assertEqual(first.total, 4.0)
        self.assertEqual(first.mean, 2.0)
        self.assertEqual(first.minimum, 1.0)
        self.assertEqual(first.maximum, 3.0)
        self.assertEqual(first.p50, 1.0)
        self.assertEqual(first.p95, 3.0)
        self.assertEqual(second.p50, 10.0)
        self.assertEqual(second.p95, 20.0)

    def test_window_end_is_start_plus_window(self) -> None:
        out = rollup_windows([sample(0, 1.0)], timedelta(seconds=90))
        self.assertEqual(out[0].window_end, at(0) + timedelta(seconds=90))

    def test_result_is_window_rollup_instances(self) -> None:
        out = rollup_windows([sample(0, 1.0)], MIN)
        self.assertIsInstance(out[0], WindowRollup)

    def test_tumbling_boundary_is_half_open(self) -> None:
        samples = [sample(0, 1.0, second=59), sample(1, 2.0, second=0)]
        out = rollup_windows(samples, MIN)
        self.assertEqual([r.count for r in out], [1, 1])
        self.assertEqual(out[0].maximum, 1.0)
        self.assertEqual(out[1].minimum, 2.0)

    def test_gap_filling_emits_empty_windows(self) -> None:
        out = rollup_windows([sample(0, 1.0), sample(3, 4.0)], MIN)
        self.assertEqual([r.window_start for r in out], [at(0), at(1), at(2), at(3)])
        self.assertEqual([r.count for r in out], [1, 0, 0, 1])
        empty = out[1]
        self.assertIsNone(empty.total)
        self.assertIsNone(empty.mean)
        self.assertIsNone(empty.minimum)
        self.assertIsNone(empty.maximum)
        self.assertIsNone(empty.p50)
        self.assertIsNone(empty.p95)

    def test_fill_gaps_false_omits_empty_windows(self) -> None:
        out = rollup_windows(
            [sample(0, 1.0), sample(3, 4.0)], MIN, fill_gaps=False
        )
        self.assertEqual([r.window_start for r in out], [at(0), at(3)])

    def test_fixed_step_overlapping_windows(self) -> None:
        # 2-minute windows every minute: sample at minute 1 is in windows 0 and 1.
        out = rollup_windows(
            [sample(1, 5.0)], timedelta(minutes=2), step=MIN, fill_gaps=False
        )
        self.assertEqual([r.window_start for r in out], [at(0), at(1)])
        self.assertEqual([r.count for r in out], [1, 1])

    def test_step_equal_to_window_is_tumbling(self) -> None:
        a = rollup_windows([sample(0, 1.0), sample(2, 2.0)], MIN)
        b = rollup_windows([sample(0, 1.0), sample(2, 2.0)], MIN, step=MIN)
        self.assertEqual(a, b)

    def test_step_longer_than_window_leaves_uncovered_gaps(self) -> None:
        # 1-minute windows every 3 minutes: minute 1 falls in a gap.
        out = rollup_windows(
            [sample(0, 1.0), sample(1, 2.0), sample(3, 3.0)],
            MIN,
            step=timedelta(minutes=3),
        )
        self.assertEqual([r.window_start for r in out], [at(0), at(3)])
        self.assertEqual([r.count for r in out], [1, 1])

    def test_anchor_shifts_grid(self) -> None:
        out = rollup_windows(
            [sample(0, 1.0), sample(1, 2.0)],
            MIN,
            anchor=at(0, 30),
        )
        # Grid starts at :30 past each minute, so 00:00:00 sits in the window
        # beginning 23:59:30 and 00:01:00 in the window beginning 00:00:30.
        self.assertEqual(
            [r.window_start for r in out],
            [at(0, 30) - MIN, at(0, 30)],
        )
        self.assertEqual([r.count for r in out], [1, 1])

    def test_anchor_non_utc_offset_is_normalised(self) -> None:
        anchor = datetime(2026, 1, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=1)))
        out = rollup_windows([sample(0, 1.0)], timedelta(hours=1), anchor=anchor)
        self.assertEqual(out[0].window_start, at(0))

    def test_default_grid_is_epoch_aligned(self) -> None:
        t = datetime(2026, 1, 1, 0, 0, 45, tzinfo=UTC)
        out = rollup_windows(
            [MetricSample(timestamp=t, value=1.0)], timedelta(seconds=30)
        )
        self.assertEqual(out[0].window_start, datetime(2026, 1, 1, 0, 0, 30, tzinfo=UTC))

    def test_mapping_records_accepted(self) -> None:
        out = rollup_windows(
            [{"timestamp": "2026-01-01T00:00:10Z", "value": 2}], MIN
        )
        self.assertEqual(out[0].total, 2.0)

    def test_mixed_records_accepted(self) -> None:
        out = rollup_windows(
            [sample(0, 1.0), {"timestamp": at(0, 5), "value": 3.0}], MIN
        )
        self.assertEqual(out[0].count, 2)
        self.assertEqual(out[0].mean, 2.0)

    def test_generator_input_accepted(self) -> None:
        gen = (sample(0, float(i)) for i in range(3))
        out = rollup_windows(gen, MIN)
        self.assertEqual(out[0].count, 3)

    def test_output_ordering_independent_of_input_order(self) -> None:
        ordered = [sample(0, 1.0), sample(1, 2.0), sample(2, 3.0)]
        shuffled = [ordered[2], ordered[0], ordered[1]]
        self.assertEqual(rollup_windows(ordered, MIN), rollup_windows(shuffled, MIN))

    def test_deterministic_repeat(self) -> None:
        samples = [sample(i % 5, float(i)) for i in range(50)]
        self.assertEqual(rollup_windows(samples, MIN), rollup_windows(samples, MIN))

    def test_int_values_summed_as_float(self) -> None:
        out = rollup_windows([sample(0, 1), sample(0, 2)], MIN)
        self.assertEqual(out[0].total, 3.0)
        self.assertIsInstance(out[0].total, float)

    def test_total_uses_fsum_precision(self) -> None:
        out = rollup_windows([sample(0, 0.1), sample(0, 0.2), sample(0, 0.3)], MIN)
        self.assertEqual(out[0].total, 0.6)


class TestRollupEmptyAndBoundaries(unittest.TestCase):
    def test_empty_input_returns_empty_list(self) -> None:
        self.assertEqual(rollup_windows([], MIN), [])

    def test_empty_generator_returns_empty_list(self) -> None:
        self.assertEqual(rollup_windows(iter(()), MIN), [])

    def test_empty_input_with_fill_gaps_false(self) -> None:
        self.assertEqual(rollup_windows([], MIN, fill_gaps=False), [])

    def test_single_sample(self) -> None:
        out = rollup_windows([sample(0, 9.0)], MIN)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].p50, 9.0)
        self.assertEqual(out[0].p95, 9.0)

    def test_sample_exactly_on_window_end_starts_next_window(self) -> None:
        out = rollup_windows(
            [sample(0, 1.0), sample(1, 2.0)], MIN, fill_gaps=False
        )
        self.assertEqual([r.count for r in out], [1, 1])

    def test_one_microsecond_before_end_stays_in_window(self) -> None:
        t = at(0) + MIN - timedelta(microseconds=1)
        out = rollup_windows([MetricSample(t, 1.0)], MIN)
        self.assertEqual(out[0].window_start, at(0))

    def test_duplicate_timestamps_all_counted(self) -> None:
        out = rollup_windows([sample(0, 1.0)] * 3, MIN)
        self.assertEqual(out[0].count, 3)

    def test_negative_and_zero_values_allowed(self) -> None:
        out = rollup_windows([sample(0, -2.0), sample(0, 0.0)], MIN)
        self.assertEqual(out[0].minimum, -2.0)
        self.assertEqual(out[0].maximum, 0.0)

    def test_sample_in_gap_of_non_covering_grid_dropped(self) -> None:
        out = rollup_windows(
            [sample(0, 1.0), sample(1, 99.0)],
            MIN,
            step=timedelta(minutes=3),
            fill_gaps=False,
        )
        self.assertEqual([r.count for r in out], [1])
        self.assertEqual(out[0].maximum, 1.0)

    def test_only_uncovered_samples_returns_empty(self) -> None:
        out = rollup_windows(
            [sample(1, 1.0)], MIN, step=timedelta(minutes=3)
        )
        self.assertEqual(out, [])

    def test_gap_fill_does_not_extend_past_last_covered_window(self) -> None:
        out = rollup_windows([sample(0, 1.0), sample(2, 2.0)], MIN)
        self.assertEqual(out[-1].window_start, at(2))


class TestRollupInvalidInputs(unittest.TestCase):
    def test_samples_not_iterable(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows(5, MIN)  # type: ignore[arg-type]

    def test_samples_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows("abc", MIN)  # type: ignore[arg-type]

    def test_samples_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows({"timestamp": at(0), "value": 1}, MIN)  # type: ignore[arg-type]

    def test_malformed_record_in_list_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, 1.0), {"value": 1}], MIN)

    def test_bad_value_in_list_rejected_even_outside_windows(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows(
                [sample(0, 1.0), {"timestamp": at(9), "value": float("nan")}],
                MIN,
                fill_gaps=False,
                step=timedelta(minutes=1),
            )

    def test_record_that_cannot_change_result_still_validated(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([sample(0, 1.0), {"timestamp": at(0), "value": None}], MIN)

    def test_list_value_in_record_rejected_without_hash_error(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([{"timestamp": at(0), "value": [1, 2]}], MIN)

    def test_huge_int_value_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([{"timestamp": at(0), "value": 10**400}], MIN)

    def test_naive_anchor_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, 1.0)], MIN, anchor=datetime(2026, 1, 1))

    def test_anchor_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([sample(0, 1.0)], MIN, anchor="2026-01-01")  # type: ignore[arg-type]

    def test_window_must_be_timedelta(self) -> None:
        for bad in (60, 1.0, "1m", None):
            with self.subTest(window=bad), self.assertRaises(TypeError):
                rollup_windows([sample(0, 1.0)], bad)  # type: ignore[arg-type]

    def test_window_must_be_positive(self) -> None:
        for bad in (timedelta(0), timedelta(seconds=-1)):
            with self.subTest(window=bad), self.assertRaises(ValueError):
                rollup_windows([sample(0, 1.0)], bad)

    def test_step_must_be_timedelta_or_none(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([sample(0, 1.0)], MIN, step=60)  # type: ignore[arg-type]

    def test_step_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, 1.0)], MIN, step=timedelta(0))

    def test_fill_gaps_must_be_bool(self) -> None:
        for bad in (0, 1, None, "yes"):
            with self.subTest(fill_gaps=bad), self.assertRaises(TypeError):
                rollup_windows([sample(0, 1.0)], MIN, fill_gaps=bad)  # type: ignore[arg-type]

    def test_max_windows_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([sample(0, 1.0)], MIN, max_windows=1.5)  # type: ignore[arg-type]

    def test_max_windows_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, 1.0)], MIN, max_windows=0)

    def test_max_windows_guard_on_gap_fill(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows(
                [sample(0, 1.0), sample(10, 2.0)], MIN, max_windows=5
            )

    def test_max_windows_guard_allows_exact_limit(self) -> None:
        out = rollup_windows([sample(0, 1.0), sample(4, 2.0)], MIN, max_windows=5)
        self.assertEqual(len(out), 5)

    def test_max_windows_guard_on_overlap_fan_out(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows(
                [sample(0, 1.0)],
                timedelta(days=1),
                step=timedelta(seconds=1),
                max_windows=100,
            )

    def test_sample_timestamp_near_datetime_limit_rejected_cleanly(self) -> None:
        near_max = datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC)
        with self.assertRaises(ValueError):
            rollup_windows(
                [MetricSample(timestamp=near_max, value=1.0)], timedelta(days=2)
            )


if __name__ == "__main__":
    unittest.main()
