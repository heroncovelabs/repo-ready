import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_015 import (
    MAX_WINDOWS,
    MetricSample,
    WindowRollup,
    percentile,
    rollup_windows,
)

UTC = timezone.utc
T0 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def sample(seconds: float, value: float) -> MetricSample:
    return MetricSample(timestamp=at(seconds), value=value)


class TestHappyPath(unittest.TestCase):
    def test_fixed_windows_summaries(self) -> None:
        samples = [sample(0, 1), sample(10, 3), sample(59, 5), sample(60, 10)]
        out = rollup_windows(samples, 60)
        self.assertEqual([r.start for r in out], [at(0), at(60)])
        first = out[0]
        self.assertEqual(first.count, 3)
        self.assertEqual(first.total, 9.0)
        self.assertEqual(first.minimum, 1.0)
        self.assertEqual(first.maximum, 5.0)
        self.assertEqual(first.mean, 3.0)
        self.assertEqual(first.p50, 3.0)
        self.assertEqual(first.p95, 5.0)
        self.assertFalse(first.filled)
        self.assertEqual(out[1].end, at(120))

    def test_returns_window_rollup_instances(self) -> None:
        out = rollup_windows([sample(0, 1)], 60)
        self.assertIsInstance(out[0], WindowRollup)

    def test_fixed_windows_align_to_epoch(self) -> None:
        # 90 s after T0 with 60 s width lands in the window starting at 60 s
        # counted from the epoch; T0 is a multiple of 60 s so the start is T0+60.
        out = rollup_windows([sample(90, 1)], 60)
        self.assertEqual(out[0].start, at(60))

    def test_tumbling_anchor_default_is_earliest_sample(self) -> None:
        out = rollup_windows([sample(7, 1), sample(30, 2)], 60, kind="tumbling")
        self.assertEqual(out[0].start, at(7))
        self.assertEqual(out[0].end, at(67))
        self.assertEqual(out[0].count, 2)

    def test_tumbling_explicit_anchor(self) -> None:
        out = rollup_windows(
            [sample(5, 1), sample(65, 2)], 60, kind="tumbling", anchor=at(5)
        )
        self.assertEqual([r.start for r in out], [at(5), at(65)])

    def test_tumbling_anchor_after_samples_gives_negative_windows(self) -> None:
        out = rollup_windows(
            [sample(0, 1)], 60, kind="tumbling", anchor=at(30)
        )
        self.assertEqual(out[0].start, at(-30))
        self.assertEqual(out[0].count, 1)

    def test_timezone_is_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        s = MetricSample(datetime(2026, 1, 1, 2, 0, 30, tzinfo=plus_two), 4)
        out = rollup_windows([s], 60)
        self.assertEqual(out[0].start, at(0))
        self.assertEqual(out[0].start.utcoffset(), timedelta(0))

    def test_mapping_records_with_iso_string(self) -> None:
        out = rollup_windows(
            [{"timestamp": "2026-01-01T00:00:10+00:00", "value": 2}], 60
        )
        self.assertEqual(out[0].count, 1)
        self.assertEqual(out[0].total, 2.0)

    def test_mapping_records_with_datetime(self) -> None:
        out = rollup_windows([{"timestamp": at(10), "value": 2.5}], 60)
        self.assertEqual(out[0].maximum, 2.5)

    def test_accepts_generator_input(self) -> None:
        out = rollup_windows((sample(i, i) for i in range(3)), 60)
        self.assertEqual(out[0].count, 3)

    def test_summary_is_independent_of_input_order(self) -> None:
        a = rollup_windows([sample(1, 9), sample(2, 1), sample(3, 5)], 60)
        b = rollup_windows([sample(3, 5), sample(2, 1), sample(1, 9)], 60)
        self.assertEqual(a, b)


class TestGapFilling(unittest.TestCase):
    def test_missing_buckets_are_filled(self) -> None:
        out = rollup_windows([sample(0, 1), sample(180, 2)], 60)
        self.assertEqual([r.start for r in out], [at(0), at(60), at(120), at(180)])
        self.assertEqual([r.count for r in out], [1, 0, 0, 1])
        self.assertEqual([r.filled for r in out], [False, True, True, False])

    def test_filled_windows_have_no_summary(self) -> None:
        out = rollup_windows([sample(0, 1), sample(120, 2)], 60)
        gap = out[1]
        self.assertIsNone(gap.total)
        self.assertIsNone(gap.minimum)
        self.assertIsNone(gap.maximum)
        self.assertIsNone(gap.mean)
        self.assertIsNone(gap.p50)
        self.assertIsNone(gap.p95)

    def test_gap_filling_disabled_skips_missing_buckets(self) -> None:
        out = rollup_windows([sample(0, 1), sample(180, 2)], 60, fill_gaps=False)
        self.assertEqual([r.start for r in out], [at(0), at(180)])

    def test_single_window_no_gap(self) -> None:
        out = rollup_windows([sample(5, 1)], 60)
        self.assertEqual(len(out), 1)
        self.assertFalse(out[0].filled)


class TestPercentile(unittest.TestCase):
    def test_nearest_rank_values(self) -> None:
        values = list(range(1, 21))  # 1..20
        self.assertEqual(percentile(values, 50), 10)
        self.assertEqual(percentile(values, 95), 19)
        self.assertEqual(percentile(values, 100), 20)

    def test_zero_percent_is_minimum(self) -> None:
        self.assertEqual(percentile([4, 2, 8], 0), 2)

    def test_single_value(self) -> None:
        self.assertEqual(percentile([7], 95), 7)

    def test_unsorted_input(self) -> None:
        self.assertEqual(percentile([3, 1, 2], 50), 2)

    def test_empty_values_rejected(self) -> None:
        with self.assertRaises(ValueError):
            percentile([], 50)

    def test_pct_out_of_range_rejected(self) -> None:
        with self.assertRaises(ValueError):
            percentile([1], 101)
        with self.assertRaises(ValueError):
            percentile([1], -0.1)

    def test_pct_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            percentile([1], float("nan"))

    def test_pct_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            percentile([1], True)

    def test_pct_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            percentile([1], "50")

    def test_values_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            percentile("123", 50)

    def test_values_with_nonnumeric_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            percentile([1, [2]], 50)

    def test_values_with_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            percentile([1, float("nan")], 50)


class TestEmptyAndBoundaries(unittest.TestCase):
    def test_empty_samples_return_empty_list(self) -> None:
        self.assertEqual(rollup_windows([], 60), [])

    def test_empty_samples_with_anchor_return_empty_list(self) -> None:
        self.assertEqual(rollup_windows([], 60, kind="tumbling", anchor=at(0)), [])

    def test_sample_on_window_boundary_goes_to_next_window(self) -> None:
        out = rollup_windows([sample(0, 1), sample(60, 2)], 60)
        self.assertEqual([r.count for r in out], [1, 1])

    def test_window_end_is_exclusive(self) -> None:
        out = rollup_windows([sample(59.999999, 1)], 60)
        self.assertEqual(out[0].end, at(60))

    def test_width_one_second(self) -> None:
        out = rollup_windows([sample(0, 1), sample(2, 1)], 1)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[1].count, 0)

    def test_zero_value_and_negative_value_allowed(self) -> None:
        out = rollup_windows([sample(0, 0), sample(1, -3.5)], 60)
        self.assertEqual(out[0].minimum, -3.5)
        self.assertEqual(out[0].total, -3.5)

    def test_large_int_value_within_float_range(self) -> None:
        out = rollup_windows([sample(0, 10**300)], 60)
        self.assertEqual(out[0].count, 1)

    def test_output_sorted_by_start(self) -> None:
        out = rollup_windows([sample(300, 1), sample(0, 1), sample(120, 1)], 60)
        starts = [r.start for r in out]
        self.assertEqual(starts, sorted(starts))

    def test_max_windows_guard(self) -> None:
        far = [sample(0, 1), sample(MAX_WINDOWS * 60 + 60, 1)]
        with self.assertRaises(ValueError):
            rollup_windows(far, 60)

    def test_max_windows_guard_not_triggered_without_fill(self) -> None:
        far = [sample(0, 1), sample(MAX_WINDOWS * 60 + 60, 1)]
        out = rollup_windows(far, 60, fill_gaps=False)
        self.assertEqual(len(out), 2)

    def test_overflowing_sum_rejected(self) -> None:
        big = 1e308
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, big), sample(1, big)], 60)

    def test_result_is_frozen(self) -> None:
        out = rollup_windows([sample(0, 1)], 60)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            out[0].count = 5  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def test_width_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([sample(0, 1)], 60.0)  # type: ignore[arg-type]

    def test_width_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([sample(0, 1)], True)  # type: ignore[arg-type]

    def test_width_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, 1)], 0)
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, 1)], -60)

    def test_unknown_kind_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, 1)], 60, kind="sliding")  # type: ignore[arg-type]

    def test_kind_non_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, 1)], 60, kind=["fixed"])  # type: ignore[arg-type]

    def test_anchor_with_fixed_kind_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, 1)], 60, anchor=at(0))

    def test_anchor_naive_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows(
                [sample(0, 1)], 60, kind="tumbling",
                anchor=datetime(2026, 1, 1),
            )

    def test_anchor_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows(
                [sample(0, 1)], 60, kind="tumbling", anchor="2026-01-01",  # type: ignore[arg-type]
            )

    def test_fill_gaps_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([sample(0, 1)], 60, fill_gaps=1)  # type: ignore[arg-type]

    def test_samples_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows(None, 60)  # type: ignore[arg-type]

    def test_samples_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows("abc", 60)  # type: ignore[arg-type]

    def test_samples_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows({"timestamp": at(0), "value": 1}, 60)  # type: ignore[arg-type]

    def test_record_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([(at(0), 1)], 60)  # type: ignore[list-item]

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([MetricSample(datetime(2026, 1, 1), 1)], 60)

    def test_timestamp_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([MetricSample(12345, 1)], 60)  # type: ignore[arg-type]

    def test_bad_iso_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([{"timestamp": "yesterday", "value": 1}], 60)

    def test_value_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([sample(0, True)], 60)  # type: ignore[arg-type]

    def test_value_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([sample(0, "1")], 60)  # type: ignore[arg-type]

    def test_value_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([sample(0, None)], 60)  # type: ignore[arg-type]

    def test_value_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, float("nan"))], 60)

    def test_value_inf_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, float("inf"))], 60)

    def test_value_int_too_large_for_float_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([sample(0, 10**400)], 60)

    def test_mapping_missing_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([{"timestamp": at(0)}], 60)

    def test_mapping_unknown_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rollup_windows([{"timestamp": at(0), "value": 1, "unit": "ms"}], 60)

    def test_mapping_non_string_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([{1: 2, "timestamp": at(0), "value": 1}], 60)

    def test_mapping_unhashable_key_type_not_crashing(self) -> None:
        # A list-valued timestamp must be a clean TypeError, not a hash error.
        with self.assertRaises(TypeError):
            rollup_windows([{"timestamp": [at(0)], "value": 1}], 60)

    def test_mapping_value_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            rollup_windows([{"timestamp": at(0), "value": [1]}], 60)

    def test_error_names_offending_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"sample\[1\]"):
            rollup_windows([sample(0, 1), {"timestamp": at(0)}], 60)


if __name__ == "__main__":
    unittest.main()
