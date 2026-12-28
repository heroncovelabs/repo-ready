import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_175 import (
    DEFAULT_MAX_WINDOWS,
    MetricSample,
    WindowRollup,
    window_rollup,
)

UTC = timezone.utc
T0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def rec(seconds: float, value: float) -> dict:
    return {"timestamp": at(seconds), "value": value}


class TestHappyPath(unittest.TestCase):
    def test_single_window_summary(self) -> None:
        out = window_rollup([rec(0, 1), rec(10, 3), rec(20, 2)], width_seconds=60)
        self.assertEqual(len(out), 1)
        w = out[0]
        self.assertEqual(w.window_start, at(0))
        self.assertEqual(w.window_end, at(60))
        self.assertEqual(w.count, 3)
        self.assertEqual(w.total, 6.0)
        self.assertEqual(w.minimum, 1.0)
        self.assertEqual(w.maximum, 3.0)

    def test_rows_are_window_rollup_instances(self) -> None:
        out = window_rollup([rec(0, 1)], width_seconds=60)
        self.assertIsInstance(out[0], WindowRollup)

    def test_fixed_windows_are_epoch_aligned(self) -> None:
        # Sample at 90s falls in the [60s, 120s) bucket of the epoch grid.
        out = window_rollup([rec(90, 5)], width_seconds=60, kind="fixed", fill_gaps=False)
        self.assertEqual(out[0].window_start, at(60))
        self.assertEqual(out[0].window_end, at(120))

    def test_tumbling_windows_use_anchor(self) -> None:
        out = window_rollup(
            [rec(0, 1), rec(30, 2), rec(45, 3)],
            width_seconds=30,
            kind="tumbling",
            anchor=at(15),
            fill_gaps=False,
        )
        self.assertEqual([w.window_start for w in out], [at(-15), at(15), at(45)])
        self.assertEqual([w.count for w in out], [1, 1, 1])

    def test_tumbling_without_anchor_matches_fixed(self) -> None:
        samples = [rec(5, 1), rec(130, 2)]
        fixed = window_rollup(samples, width_seconds=60, kind="fixed")
        tumbling = window_rollup(samples, width_seconds=60, kind="tumbling")
        self.assertEqual(fixed, tumbling)

    def test_gap_filling_emits_empty_buckets(self) -> None:
        out = window_rollup([rec(0, 1), rec(180, 2)], width_seconds=60)
        self.assertEqual([w.count for w in out], [1, 0, 0, 1])
        empty = out[1]
        self.assertEqual(empty.total, 0.0)
        self.assertIsNone(empty.minimum)
        self.assertIsNone(empty.maximum)
        self.assertIsNone(empty.p50)
        self.assertIsNone(empty.p95)

    def test_no_gap_filling_skips_empty_buckets(self) -> None:
        out = window_rollup([rec(0, 1), rec(180, 2)], width_seconds=60, fill_gaps=False)
        self.assertEqual([w.window_start for w in out], [at(0), at(180)])

    def test_percentiles_nearest_rank(self) -> None:
        values = [float(v) for v in range(1, 21)]  # 1..20
        out = window_rollup([rec(i, v) for i, v in enumerate(values)], width_seconds=60)
        self.assertEqual(out[0].p50, 10.0)  # rank ceil(0.5*20)=10
        self.assertEqual(out[0].p95, 19.0)  # rank ceil(0.95*20)=19

    def test_percentile_single_value(self) -> None:
        out = window_rollup([rec(0, 7)], width_seconds=60)
        self.assertEqual((out[0].p50, out[0].p95), (7.0, 7.0))

    def test_percentile_is_observed_value(self) -> None:
        out = window_rollup([rec(0, 1), rec(1, 100)], width_seconds=60)
        self.assertEqual(out[0].p50, 1.0)
        self.assertEqual(out[0].p95, 100.0)

    def test_range_bounds_filter_samples(self) -> None:
        samples = [rec(0, 1), rec(60, 2), rec(120, 3)]
        out = window_rollup(samples, width_seconds=60, start=at(60), end=at(120))
        self.assertEqual([w.count for w in out], [1])
        self.assertEqual(out[0].total, 2.0)

    def test_end_is_exclusive(self) -> None:
        out = window_rollup([rec(0, 1), rec(60, 2)], width_seconds=60, end=at(60))
        self.assertEqual(sum(w.count for w in out), 1)

    def test_start_is_inclusive(self) -> None:
        out = window_rollup([rec(59, 1), rec(60, 2)], width_seconds=60, start=at(60))
        self.assertEqual(sum(w.count for w in out), 1)
        self.assertEqual(out[0].total, 2.0)

    def test_both_bounds_fill_gaps_without_samples(self) -> None:
        out = window_rollup([], width_seconds=60, start=at(0), end=at(180))
        self.assertEqual([w.count for w in out], [0, 0, 0])

    def test_string_timestamps_with_z_and_offset(self) -> None:
        out = window_rollup(
            [
                {"timestamp": "2024-01-01T00:00:10Z", "value": 1},
                {"timestamp": "2024-01-01T02:00:10+02:00", "value": 2},
            ],
            width_seconds=60,
            fill_gaps=False,
        )
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].count, 2)

    def test_metric_sample_instances_accepted(self) -> None:
        out = window_rollup([MetricSample(at(0), 4)], width_seconds=60)
        self.assertEqual(out[0].total, 4.0)

    def test_integer_values_become_floats(self) -> None:
        out = window_rollup([rec(0, 2)], width_seconds=60)
        self.assertIsInstance(out[0].total, float)
        self.assertIsInstance(out[0].p50, float)

    def test_generator_input_accepted(self) -> None:
        out = window_rollup((rec(i, 1) for i in range(3)), width_seconds=60)
        self.assertEqual(out[0].count, 3)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_input_returns_empty_list(self) -> None:
        self.assertEqual(window_rollup([], width_seconds=60), [])

    def test_empty_input_with_only_start_returns_empty(self) -> None:
        self.assertEqual(window_rollup([], width_seconds=60, start=at(0)), [])

    def test_empty_input_with_only_end_returns_empty(self) -> None:
        self.assertEqual(window_rollup([], width_seconds=60, end=at(0)), [])

    def test_empty_input_no_gap_fill_with_both_bounds(self) -> None:
        out = window_rollup([], width_seconds=60, start=at(0), end=at(120), fill_gaps=False)
        self.assertEqual(out, [])

    def test_samples_outside_range_yield_nothing_without_fill(self) -> None:
        out = window_rollup([rec(500, 1)], width_seconds=60, start=at(0), end=at(60), fill_gaps=False)
        self.assertEqual(out, [])

    def test_sample_exactly_on_window_boundary_starts_new_window(self) -> None:
        out = window_rollup([rec(59.999999, 1), rec(60, 2)], width_seconds=60, fill_gaps=False)
        self.assertEqual([w.window_start for w in out], [at(0), at(60)])

    def test_microsecond_precision_preserved(self) -> None:
        ts = T0 + timedelta(microseconds=1)
        out = window_rollup([MetricSample(ts, 1.0)], width_seconds=1)
        self.assertEqual(out[0].window_start, T0)
        self.assertEqual(out[0].count, 1)

    def test_pre_epoch_timestamps_bucket_correctly(self) -> None:
        ts = datetime(1969, 12, 31, 23, 59, 30, tzinfo=UTC)
        out = window_rollup([{"timestamp": ts, "value": 1}], width_seconds=60, fill_gaps=False)
        self.assertEqual(out[0].window_start, datetime(1969, 12, 31, 23, 59, tzinfo=UTC))

    def test_zero_offset_non_utc_timezone_normalised(self) -> None:
        tz = timezone(timedelta(hours=5))
        ts = datetime(2024, 1, 1, 5, 0, 10, tzinfo=tz)  # 00:00:10 UTC
        out = window_rollup([{"timestamp": ts, "value": 1}], width_seconds=60, fill_gaps=False)
        self.assertEqual(out[0].window_start, T0)

    def test_negative_and_zero_values_summarised(self) -> None:
        out = window_rollup([rec(0, -2), rec(1, 0), rec(2, -0.5)], width_seconds=60)
        self.assertEqual(out[0].minimum, -2.0)
        self.assertEqual(out[0].maximum, 0.0)
        self.assertEqual(out[0].total, -2.5)

    def test_extreme_but_finite_values(self) -> None:
        big = 1e308
        out = window_rollup([rec(0, big), rec(1, -big)], width_seconds=60)
        self.assertEqual(out[0].total, 0.0)

    def test_exactly_max_windows_allowed(self) -> None:
        out = window_rollup([rec(0, 1), rec(60, 1)], width_seconds=60, max_windows=2)
        self.assertEqual(len(out), 2)

    def test_default_max_windows_constant(self) -> None:
        self.assertEqual(DEFAULT_MAX_WINDOWS, 100_000)


class TestDeterminism(unittest.TestCase):
    def test_output_sorted_by_window_start(self) -> None:
        samples = [rec(300, 1), rec(0, 2), rec(120, 3)]
        out = window_rollup(samples, width_seconds=60, fill_gaps=False)
        starts = [w.window_start for w in out]
        self.assertEqual(starts, sorted(starts))

    def test_input_order_does_not_change_result(self) -> None:
        samples = [rec(i * 7 % 200, float(i)) for i in range(40)]
        a = window_rollup(samples, width_seconds=30)
        b = window_rollup(list(reversed(samples)), width_seconds=30)
        self.assertEqual(a, b)

    def test_repeated_calls_identical(self) -> None:
        samples = [rec(0, 1.5), rec(70, 2.5)]
        self.assertEqual(
            window_rollup(samples, width_seconds=60),
            window_rollup(samples, width_seconds=60),
        )

    def test_rollup_is_frozen(self) -> None:
        w = window_rollup([rec(0, 1)], width_seconds=60)[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            w.count = 5  # type: ignore[misc]

    def test_metric_sample_is_frozen(self) -> None:
        s = MetricSample(at(0), 1.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            s.value = 2.0  # type: ignore[misc]


class TestMalformedSampleRecords(unittest.TestCase):
    def test_non_mapping_record_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([(at(0), 1)], width_seconds=60)

    def test_string_record_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup(["2024-01-01T00:00:00Z"], width_seconds=60)

    def test_none_record_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([None], width_seconds=60)

    def test_missing_value_key_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([{"timestamp": at(0)}], width_seconds=60)

    def test_missing_timestamp_key_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([{"value": 1}], width_seconds=60)

    def test_unknown_key_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([{"timestamp": at(0), "value": 1, "tag": "x"}], width_seconds=60)

    def test_invalid_record_rejected_even_outside_range(self) -> None:
        samples = [rec(0, 1), {"timestamp": at(9999), "value": "bad"}]
        with self.assertRaises(TypeError):
            window_rollup(samples, width_seconds=60, start=at(0), end=at(60))

    def test_invalid_record_rejected_even_when_no_output(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([{"timestamp": at(0), "value": float("nan")}], width_seconds=60, start=at(100), end=at(200))

    def test_record_keys_non_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([{"timestamp": at(0), "value": 1, 5: "x"}], width_seconds=60)

    def test_unhashable_record_key_set_not_crashing(self) -> None:
        # a list-valued record must fail cleanly, not with an internal error
        with self.assertRaises(TypeError):
            window_rollup([["timestamp", "value"]], width_seconds=60)


class TestMalformedValues(unittest.TestCase):
    def test_bool_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([rec(0, True)], width_seconds=60)

    def test_string_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([rec(0, "1")], width_seconds=60)

    def test_list_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([{"timestamp": at(0), "value": [1]}], width_seconds=60)

    def test_none_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([{"timestamp": at(0), "value": None}], width_seconds=60)

    def test_nan_value_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([rec(0, float("nan"))], width_seconds=60)

    def test_positive_infinity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([rec(0, float("inf"))], width_seconds=60)

    def test_negative_infinity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([rec(0, float("-inf"))], width_seconds=60)

    def test_huge_int_value_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([rec(0, 10 ** 400)], width_seconds=60)

    def test_sum_overflow_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([rec(0, 1.7e308), rec(1, 1.7e308)], width_seconds=60)

    def test_decimal_value_rejected(self) -> None:
        from decimal import Decimal

        with self.assertRaises(TypeError):
            window_rollup([rec(0, Decimal("1.5"))], width_seconds=60)

    def test_metric_sample_bad_value_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MetricSample(at(0), float("nan"))

    def test_metric_sample_bool_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            MetricSample(at(0), False)


class TestMalformedTimestamps(unittest.TestCase):
    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([{"timestamp": datetime(2024, 1, 1), "value": 1}], width_seconds=60)

    def test_naive_iso_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([{"timestamp": "2024-01-01T00:00:00", "value": 1}], width_seconds=60)

    def test_unparseable_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([{"timestamp": "yesterday", "value": 1}], width_seconds=60)

    def test_integer_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([{"timestamp": 0, "value": 1}], width_seconds=60)

    def test_bool_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([{"timestamp": True, "value": 1}], width_seconds=60)

    def test_none_timestamp_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([{"timestamp": None, "value": 1}], width_seconds=60)

    def test_timestamp_overflowing_datetime_range_rejected(self) -> None:
        # 9999-12-31 23:59:59 at UTC-5 is 0000-01-01 in UTC: out of range
        far = datetime(9999, 12, 31, 23, 0, tzinfo=timezone(timedelta(hours=-5)))
        with self.assertRaises(ValueError):
            window_rollup([{"timestamp": far, "value": 1}], width_seconds=60)

    def test_metric_sample_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MetricSample(datetime(2024, 1, 1), 1.0)


class TestInvalidArguments(unittest.TestCase):
    def test_samples_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup(None, width_seconds=60)  # type: ignore[arg-type]

    def test_samples_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup("abc", width_seconds=60)  # type: ignore[arg-type]

    def test_samples_bytes_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup(b"abc", width_seconds=60)  # type: ignore[arg-type]

    def test_samples_mapping_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup({"timestamp": at(0), "value": 1}, width_seconds=60)  # type: ignore[arg-type]

    def test_samples_non_iterable_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup(42, width_seconds=60)  # type: ignore[arg-type]

    def test_width_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([], width_seconds=0)

    def test_width_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([], width_seconds=-60)

    def test_width_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([], width_seconds=60.0)  # type: ignore[arg-type]

    def test_width_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([], width_seconds=True)  # type: ignore[arg-type]

    def test_width_missing_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([])  # type: ignore[call-arg]

    def test_width_beyond_datetime_range_is_value_error(self) -> None:
        # the window end would fall outside datetime's range
        with self.assertRaises(ValueError):
            window_rollup([rec(0, 1)], width_seconds=10 ** 12)

    def test_unknown_kind_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([], width_seconds=60, kind="sliding")  # type: ignore[arg-type]

    def test_kind_non_string_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([], width_seconds=60, kind=1)  # type: ignore[arg-type]

    def test_anchor_with_fixed_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([rec(0, 1)], width_seconds=60, kind="fixed", anchor=at(0))

    def test_anchor_naive_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([rec(0, 1)], width_seconds=60, kind="tumbling", anchor=datetime(2024, 1, 1))

    def test_anchor_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([rec(0, 1)], width_seconds=60, kind="tumbling", anchor=0)  # type: ignore[arg-type]

    def test_start_after_end_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([], width_seconds=60, start=at(60), end=at(0))

    def test_start_equal_end_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([], width_seconds=60, start=at(0), end=at(0))

    def test_start_naive_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([], width_seconds=60, start=datetime(2024, 1, 1))

    def test_end_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([], width_seconds=60, end=12)  # type: ignore[arg-type]

    def test_fill_gaps_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([], width_seconds=60, fill_gaps=1)  # type: ignore[arg-type]

    def test_fill_gaps_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([], width_seconds=60, fill_gaps=None)  # type: ignore[arg-type]

    def test_max_windows_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([], width_seconds=60, max_windows=0)

    def test_max_windows_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([], width_seconds=60, max_windows=True)  # type: ignore[arg-type]

    def test_max_windows_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([], width_seconds=60, max_windows=1.5)  # type: ignore[arg-type]

    def test_keyword_only_arguments(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([], 60)  # type: ignore[misc]


class TestWindowLimits(unittest.TestCase):
    def test_gap_fill_over_limit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([rec(0, 1), rec(600, 1)], width_seconds=60, max_windows=5)

    def test_gap_fill_over_limit_with_explicit_range_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([], width_seconds=60, start=at(0), end=at(3600), max_windows=10)

    def test_sparse_output_over_limit_rejected(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([rec(0, 1), rec(60, 1), rec(120, 1)], width_seconds=60, fill_gaps=False, max_windows=2)

    def test_sparse_output_at_limit_accepted(self) -> None:
        out = window_rollup([rec(0, 1), rec(600, 1)], width_seconds=60, fill_gaps=False, max_windows=2)
        self.assertEqual(len(out), 2)

    def test_window_past_datetime_max_rejected(self) -> None:
        last = datetime(9999, 12, 31, 23, 59, 30, tzinfo=UTC)
        with self.assertRaises(ValueError):
            window_rollup([{"timestamp": last, "value": 1}], width_seconds=3600, fill_gaps=False)


if __name__ == "__main__":
    unittest.main()
