import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_045 import (
    MetricSample,
    WindowSummary,
    percentile,
    window_rollup,
)

UTC = timezone.utc
T0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
HOUR = timedelta(hours=1)


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def s(minutes: float, value: float) -> MetricSample:
    return MetricSample(at(minutes), value)


class TestMetricSample(unittest.TestCase):
    def test_accepts_aware_datetime_and_int_value(self) -> None:
        sample = MetricSample(T0, 3)
        self.assertEqual(sample.value, 3.0)
        self.assertIsInstance(sample.value, float)

    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            MetricSample(datetime(2024, 1, 1), 1.0)

    def test_rejects_non_datetime_timestamp(self) -> None:
        for ts in ("2024-01-01", 0, None):
            with self.subTest(ts=ts):
                with self.assertRaises(TypeError):
                    MetricSample(ts, 1.0)  # type: ignore[arg-type]

    def test_rejects_bool_value(self) -> None:
        with self.assertRaises(TypeError):
            MetricSample(T0, True)

    def test_rejects_non_numeric_value(self) -> None:
        for value in ("1", None, [1.0]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    MetricSample(T0, value)  # type: ignore[arg-type]

    def test_rejects_non_finite_value(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    MetricSample(T0, value)

    def test_rejects_integer_too_large_for_float(self) -> None:
        with self.assertRaises(ValueError):
            MetricSample(T0, 10**400)


class TestPercentile(unittest.TestCase):
    def test_nearest_rank_values(self) -> None:
        values = [15, 20, 35, 40, 50]
        self.assertEqual(percentile(values, 50), 35.0)
        self.assertEqual(percentile(values, 95), 50.0)
        self.assertEqual(percentile(values, 0), 15.0)
        self.assertEqual(percentile(values, 100), 50.0)

    def test_single_value(self) -> None:
        self.assertEqual(percentile([7.5], 95), 7.5)

    def test_order_independent(self) -> None:
        self.assertEqual(percentile([3, 1, 2], 50), percentile([1, 2, 3], 50))

    def test_empty_values_rejected(self) -> None:
        with self.assertRaises(ValueError):
            percentile([], 50)

    def test_q_out_of_range_rejected(self) -> None:
        for q in (-0.1, 100.1, float("nan")):
            with self.subTest(q=q):
                with self.assertRaises(ValueError):
                    percentile([1.0], q)

    def test_q_wrong_type_rejected(self) -> None:
        for q in (True, "50", None):
            with self.subTest(q=q):
                with self.assertRaises(TypeError):
                    percentile([1.0], q)  # type: ignore[arg-type]

    def test_values_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            percentile("123", 50)
        with self.assertRaises(TypeError):
            percentile([1.0, [2.0]], 50)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            percentile([1.0, True], 50)

    def test_values_non_finite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            percentile([1.0, float("inf")], 50)


class TestWindowRollupHappyPath(unittest.TestCase):
    def test_fixed_hourly_summary(self) -> None:
        samples = [s(0, 1.0), s(30, 3.0), s(70, 10.0)]
        out = window_rollup(samples, HOUR)
        self.assertEqual(len(out), 2)
        first, second = out
        self.assertIsInstance(first, WindowSummary)
        self.assertEqual(first.window_start, T0)
        self.assertEqual(first.window_end, T0 + HOUR)
        self.assertEqual(first.count, 2)
        self.assertEqual(first.sum, 4.0)
        self.assertEqual(first.min, 1.0)
        self.assertEqual(first.max, 3.0)
        self.assertEqual(first.mean, 2.0)
        self.assertEqual(first.p50, 1.0)
        self.assertEqual(first.p95, 3.0)
        self.assertFalse(first.is_gap)
        self.assertEqual(second.window_start, T0 + HOUR)
        self.assertEqual(second.count, 1)
        self.assertEqual(second.p95, 10.0)

    def test_fixed_windows_are_epoch_aligned(self) -> None:
        ts = datetime(2024, 1, 1, 0, 45, tzinfo=UTC)
        out = window_rollup([MetricSample(ts, 1.0)], HOUR)
        self.assertEqual(out[0].window_start, T0)

    def test_fixed_windows_use_utc_for_offset_timestamps(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        ts = datetime(2024, 1, 1, 2, 30, tzinfo=plus_two)  # 00:30 UTC
        out = window_rollup([MetricSample(ts, 1.0)], HOUR)
        self.assertEqual(out[0].window_start, T0)
        self.assertEqual(out[0].window_start.utcoffset(), timedelta(0))

    def test_tumbling_anchored_at_earliest_sample(self) -> None:
        out = window_rollup(
            [s(10, 1.0), s(100, 2.0)], timedelta(minutes=30), mode="tumbling"
        )
        self.assertEqual(out[0].window_start, at(10))
        self.assertEqual(out[0].window_end, at(40))
        self.assertEqual(out[-1].window_start, at(100))

    def test_tumbling_with_explicit_origin(self) -> None:
        out = window_rollup(
            [s(10, 1.0)], timedelta(minutes=30), mode="tumbling", origin=at(0)
        )
        self.assertEqual(out[0].window_start, at(0))
        self.assertEqual(out[0].count, 1)

    def test_tumbling_samples_before_origin_are_bucketed(self) -> None:
        out = window_rollup(
            [s(-5, 4.0), s(5, 2.0)], timedelta(minutes=10), mode="tumbling", origin=at(0)
        )
        self.assertEqual([w.window_start for w in out], [at(-10), at(0)])
        self.assertEqual(out[0].sum, 4.0)
        self.assertEqual(out[1].sum, 2.0)

    def test_p50_p95_over_window(self) -> None:
        samples = [s(i * 0.1, float(i)) for i in range(1, 21)]  # 20 values in one hour
        out = window_rollup(samples, HOUR)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].count, 20)
        self.assertEqual(out[0].p50, 10.0)
        self.assertEqual(out[0].p95, 19.0)

    def test_sum_is_exact_with_fsum(self) -> None:
        out = window_rollup([s(0, 0.1), s(1, 0.2), s(2, 0.3)], HOUR)
        self.assertEqual(out[0].sum, 0.6)


class TestGapFilling(unittest.TestCase):
    def test_gaps_are_filled_by_default(self) -> None:
        out = window_rollup([s(0, 1.0), s(150, 2.0)], HOUR)
        self.assertEqual([w.window_start for w in out], [T0, T0 + HOUR, T0 + 2 * HOUR])
        gap = out[1]
        self.assertTrue(gap.is_gap)
        self.assertEqual(gap.count, 0)
        self.assertEqual(gap.sum, 0.0)
        self.assertIsNone(gap.min)
        self.assertIsNone(gap.max)
        self.assertIsNone(gap.mean)
        self.assertIsNone(gap.p50)
        self.assertIsNone(gap.p95)

    def test_fill_gaps_false_omits_empty_windows(self) -> None:
        out = window_rollup([s(0, 1.0), s(150, 2.0)], HOUR, fill_gaps=False)
        self.assertEqual([w.window_start for w in out], [T0, T0 + 2 * HOUR])
        self.assertFalse(any(w.is_gap for w in out))

    def test_explicit_range_fills_leading_and_trailing_gaps(self) -> None:
        out = window_rollup(
            [s(70, 5.0)], HOUR, start=T0, end=T0 + 3 * HOUR
        )
        self.assertEqual(len(out), 3)
        self.assertTrue(out[0].is_gap)
        self.assertFalse(out[1].is_gap)
        self.assertTrue(out[2].is_gap)

    def test_end_on_boundary_excludes_next_window(self) -> None:
        out = window_rollup([s(0, 1.0)], HOUR, start=T0, end=T0 + HOUR)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].window_end, T0 + HOUR)

    def test_end_inside_window_includes_partial_window(self) -> None:
        out = window_rollup([s(0, 1.0)], HOUR, start=T0, end=T0 + timedelta(minutes=1))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].count, 1)


class TestRangeFiltering(unittest.TestCase):
    def test_samples_outside_range_are_ignored(self) -> None:
        samples = [s(-30, 100.0), s(10, 1.0), s(60, 100.0)]
        out = window_rollup(samples, HOUR, start=T0, end=T0 + HOUR)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].sum, 1.0)

    def test_start_is_inclusive_end_is_exclusive(self) -> None:
        samples = [s(0, 1.0), s(60, 2.0)]
        out = window_rollup(samples, HOUR, start=T0, end=T0 + HOUR)
        self.assertEqual(out[0].count, 1)
        self.assertEqual(out[0].sum, 1.0)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_input_returns_empty_tuple(self) -> None:
        self.assertEqual(window_rollup([], HOUR), ())

    def test_generator_input_is_accepted(self) -> None:
        out = window_rollup((x for x in [s(0, 1.0)]), HOUR)
        self.assertEqual(len(out), 1)

    def test_empty_input_with_range_yields_gaps(self) -> None:
        out = window_rollup([], HOUR, start=T0, end=T0 + 2 * HOUR)
        self.assertEqual(len(out), 2)
        self.assertTrue(all(w.is_gap for w in out))

    def test_empty_input_with_range_and_no_gap_fill_is_empty(self) -> None:
        out = window_rollup([], HOUR, start=T0, end=T0 + 2 * HOUR, fill_gaps=False)
        self.assertEqual(out, ())

    def test_empty_range_with_only_start_and_no_samples_is_empty(self) -> None:
        self.assertEqual(window_rollup([], HOUR, start=T0), ())

    def test_single_sample_single_window(self) -> None:
        out = window_rollup([s(0, 2.5)], HOUR)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].min, out[0].max)
        self.assertEqual(out[0].p95, 2.5)

    def test_one_microsecond_width(self) -> None:
        ts = T0 + timedelta(microseconds=5)
        out = window_rollup(
            [MetricSample(T0, 1.0), MetricSample(ts, 2.0)],
            timedelta(microseconds=1),
        )
        self.assertEqual(len(out), 6)
        self.assertEqual(out[-1].count, 1)

    def test_window_boundary_sample_goes_to_next_window(self) -> None:
        out = window_rollup([s(60, 1.0)], HOUR)
        self.assertEqual(out[0].window_start, T0 + HOUR)

    def test_negative_values_and_zero(self) -> None:
        out = window_rollup([s(0, -3.0), s(1, 0.0)], HOUR)
        self.assertEqual(out[0].min, -3.0)
        self.assertEqual(out[0].max, 0.0)

    def test_pre_epoch_timestamps(self) -> None:
        ts = datetime(1960, 6, 1, 12, 0, tzinfo=UTC)
        out = window_rollup([MetricSample(ts, 1.0)], HOUR)
        self.assertEqual(out[0].window_start, datetime(1960, 6, 1, 12, tzinfo=UTC))

    def test_deterministic_ordering_independent_of_input_order(self) -> None:
        samples = [s(0, 1.0), s(70, 2.0), s(10, 3.0), s(130, 4.0)]
        forward = window_rollup(samples, HOUR)
        backward = window_rollup(list(reversed(samples)), HOUR)
        self.assertEqual(forward, backward)
        starts = [w.window_start for w in forward]
        self.assertEqual(starts, sorted(starts))


class TestWindowRollupErrors(unittest.TestCase):
    def test_samples_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup(None, HOUR)  # type: ignore[arg-type]

    def test_samples_must_not_be_string(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup("abc", HOUR)  # type: ignore[arg-type]

    def test_samples_must_not_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup({T0: 1.0}, HOUR)  # type: ignore[arg-type]

    def test_every_record_must_be_metric_sample(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([s(0, 1.0), (T0, 2.0)], HOUR)  # type: ignore[list-item]

    def test_invalid_record_is_rejected_even_if_outside_range(self) -> None:
        bad = MetricSample(T0, 1.0)
        object.__setattr__(bad, "value", float("nan"))
        with self.assertRaises(ValueError):
            window_rollup([bad, s(500, 1.0)], HOUR, start=at(480), end=at(600))

    def test_naive_record_timestamp_rejected(self) -> None:
        bad = MetricSample(T0, 1.0)
        object.__setattr__(bad, "timestamp", datetime(2024, 1, 1))
        with self.assertRaises(ValueError):
            window_rollup([bad], HOUR)

    def test_width_must_be_timedelta(self) -> None:
        for width in (3600, 3600.0, None, "1h"):
            with self.subTest(width=width):
                with self.assertRaises(TypeError):
                    window_rollup([s(0, 1.0)], width)  # type: ignore[arg-type]

    def test_width_must_be_positive(self) -> None:
        for width in (timedelta(0), timedelta(seconds=-1)):
            with self.subTest(width=width):
                with self.assertRaises(ValueError):
                    window_rollup([s(0, 1.0)], width)

    def test_mode_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([s(0, 1.0)], HOUR, mode=None)  # type: ignore[arg-type]

    def test_mode_must_be_known(self) -> None:
        for mode in ("sliding", "", "FIXED"):
            with self.subTest(mode=mode):
                with self.assertRaises(ValueError):
                    window_rollup([s(0, 1.0)], HOUR, mode=mode)

    def test_fill_gaps_must_be_bool(self) -> None:
        for value in (0, 1, None, "yes"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    window_rollup([s(0, 1.0)], HOUR, fill_gaps=value)  # type: ignore[arg-type]

    def test_origin_rejected_for_fixed_mode(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([s(0, 1.0)], HOUR, origin=T0)

    def test_origin_must_be_aware_datetime(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([s(0, 1.0)], HOUR, mode="tumbling", origin=datetime(2024, 1, 1))
        with self.assertRaises(TypeError):
            window_rollup([s(0, 1.0)], HOUR, mode="tumbling", origin="2024-01-01")  # type: ignore[arg-type]

    def test_start_and_end_must_be_aware_datetimes(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([s(0, 1.0)], HOUR, start=datetime(2024, 1, 1))
        with self.assertRaises(TypeError):
            window_rollup([s(0, 1.0)], HOUR, end=0)  # type: ignore[arg-type]

    def test_end_must_be_after_start(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([s(0, 1.0)], HOUR, start=T0, end=T0)
        with self.assertRaises(ValueError):
            window_rollup([s(0, 1.0)], HOUR, start=T0, end=T0 - HOUR)

    def test_too_many_windows_rejected(self) -> None:
        far = MetricSample(T0 + timedelta(days=365 * 50), 1.0)
        with self.assertRaises(ValueError):
            window_rollup([s(0, 1.0), far], timedelta(microseconds=1))

    def test_window_beyond_datetime_range_rejected(self) -> None:
        last = MetricSample(datetime(9999, 12, 31, 23, tzinfo=UTC), 1.0)
        with self.assertRaises(ValueError):
            window_rollup([last], timedelta(days=1))


if __name__ == "__main__":
    unittest.main()
