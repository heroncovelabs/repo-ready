import dataclasses
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28c_window_rollup_185 import (
    FIXED,
    MAX_WINDOWS_PER_METRIC,
    TUMBLING,
    MetricSample,
    WindowRollup,
    percentile,
    window_rollup,
)

UTC = timezone.utc
T0 = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)


def at(seconds: float, metric: str = "latency", value: float = 1.0) -> MetricSample:
    return MetricSample(T0 + timedelta(seconds=seconds), metric, value)


class TestMetricSample(unittest.TestCase):
    def test_normalises_timestamp_to_utc(self) -> None:
        tz = timezone(timedelta(hours=2))
        sample = MetricSample(datetime(2024, 1, 1, 2, 0, tzinfo=tz), "m", 1)
        self.assertEqual(sample.timestamp, T0)
        self.assertEqual(sample.timestamp.utcoffset(), timedelta(0))

    def test_int_value_is_stored_as_float(self) -> None:
        sample = MetricSample(T0, "m", 3)
        self.assertIsInstance(sample.value, float)
        self.assertEqual(sample.value, 3.0)

    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            MetricSample(datetime(2024, 1, 1), "m", 1.0)

    def test_rejects_non_datetime_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            MetricSample(1704067200, "m", 1.0)  # type: ignore[arg-type]

    def test_rejects_non_str_metric(self) -> None:
        with self.assertRaises(TypeError):
            MetricSample(T0, ["m"], 1.0)  # type: ignore[arg-type]

    def test_rejects_empty_metric(self) -> None:
        for metric in ("", "   "):
            with self.subTest(metric=metric):
                with self.assertRaises(ValueError):
                    MetricSample(T0, metric, 1.0)

    def test_rejects_bool_value(self) -> None:
        with self.assertRaises(TypeError):
            MetricSample(T0, "m", True)  # type: ignore[arg-type]

    def test_rejects_non_numeric_value(self) -> None:
        for value in ("1.0", None, [1.0], 1 + 2j):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    MetricSample(T0, "m", value)  # type: ignore[arg-type]

    def test_rejects_non_finite_value(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    MetricSample(T0, "m", value)

    def test_rejects_integer_too_large_for_float(self) -> None:
        with self.assertRaises(ValueError):
            MetricSample(T0, "m", 10**400)

    def test_is_frozen(self) -> None:
        sample = MetricSample(T0, "m", 1.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            sample.value = 2.0  # type: ignore[misc]


class TestPercentile(unittest.TestCase):
    def test_nearest_rank_values(self) -> None:
        values = [15.0, 20.0, 35.0, 40.0, 50.0]
        self.assertEqual(percentile(values, 50), 35.0)
        self.assertEqual(percentile(values, 95), 50.0)
        self.assertEqual(percentile(values, 0), 15.0)
        self.assertEqual(percentile(values, 100), 50.0)

    def test_order_independent(self) -> None:
        self.assertEqual(percentile([3, 1, 2], 50), 2.0)

    def test_single_value(self) -> None:
        self.assertEqual(percentile([7], 95), 7.0)

    def test_empty_values_rejected(self) -> None:
        with self.assertRaises(ValueError):
            percentile([], 50)

    def test_values_must_be_sequence(self) -> None:
        for values in ("123", b"12", {1.0, 2.0}, None, 5):
            with self.subTest(values=values):
                with self.assertRaises(TypeError):
                    percentile(values, 50)  # type: ignore[arg-type]

    def test_values_must_be_real_numbers(self) -> None:
        with self.assertRaises(TypeError):
            percentile([1.0, [2.0]], 50)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            percentile([True, 2.0], 50)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            percentile([1.0, float("nan")], 50)

    def test_q_out_of_range_rejected(self) -> None:
        for q in (-0.1, 100.1, float("nan")):
            with self.subTest(q=q):
                with self.assertRaises(ValueError):
                    percentile([1.0], q)

    def test_q_wrong_type_rejected(self) -> None:
        for q in ("50", None, True):
            with self.subTest(q=q):
                with self.assertRaises(TypeError):
                    percentile([1.0], q)  # type: ignore[arg-type]


class TestWindowRollupHappyPath(unittest.TestCase):
    def test_tumbling_summary_per_window(self) -> None:
        samples = [at(0, value=1), at(10, value=3), at(59, value=5), at(60, value=10)]
        rows = window_rollup(samples, window_seconds=60)
        self.assertEqual(len(rows), 2)
        first, second = rows
        self.assertEqual(first.window_start, T0)
        self.assertEqual(first.window_end, T0 + timedelta(seconds=60))
        self.assertEqual(first.count, 3)
        self.assertEqual(first.total, 9.0)
        self.assertEqual(first.minimum, 1.0)
        self.assertEqual(first.maximum, 5.0)
        self.assertEqual(first.mean, 3.0)
        self.assertEqual(first.p50, 3.0)
        self.assertEqual(first.p95, 5.0)
        self.assertFalse(first.gap)
        self.assertEqual(second.window_start, T0 + timedelta(seconds=60))
        self.assertEqual(second.count, 1)
        self.assertEqual(second.p50, 10.0)

    def test_result_type(self) -> None:
        rows = window_rollup([at(0)], window_seconds=60)
        self.assertIsInstance(rows[0], WindowRollup)

    def test_metrics_are_separated_and_sorted(self) -> None:
        samples = [at(0, "b", 1), at(0, "a", 2), at(60, "a", 3)]
        rows = window_rollup(samples, window_seconds=60)
        self.assertEqual([(r.metric, r.window_start) for r in rows], [
            ("a", T0),
            ("a", T0 + timedelta(seconds=60)),
            ("b", T0),
        ])

    def test_output_independent_of_input_order(self) -> None:
        samples = [at(5, value=2), at(0, value=1), at(130, "x", 4), at(70, value=3)]
        forward = window_rollup(samples, window_seconds=60)
        backward = window_rollup(list(reversed(samples)), window_seconds=60)
        self.assertEqual(forward, backward)

    def test_fixed_windows_are_epoch_aligned(self) -> None:
        sample = MetricSample(datetime(1970, 1, 1, 0, 1, 30, tzinfo=UTC), "m", 1.0)
        rows = window_rollup([sample], window_seconds=60, kind=FIXED)
        self.assertEqual(rows[0].window_start, datetime(1970, 1, 1, 0, 1, tzinfo=UTC))

    def test_tumbling_windows_aligned_to_origin(self) -> None:
        origin = T0 + timedelta(seconds=15)
        samples = [at(20), at(74), at(75)]
        rows = window_rollup(samples, window_seconds=60, kind=TUMBLING, origin=origin)
        self.assertEqual([r.window_start for r in rows], [origin, origin + timedelta(seconds=60)])
        self.assertEqual([r.count for r in rows], [2, 1])

    def test_tumbling_defaults_to_epoch_origin(self) -> None:
        rows = window_rollup([at(0)], window_seconds=60)
        self.assertEqual(rows[0].window_start.timestamp() % 60, 0)

    def test_single_sample_one_window(self) -> None:
        rows = window_rollup([at(30, value=4.5)], window_seconds=60)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].p50, 4.5)
        self.assertEqual(rows[0].p95, 4.5)

    def test_mixed_timezone_samples_bucketed_in_utc(self) -> None:
        tz = timezone(timedelta(hours=-5))
        sample = MetricSample(datetime(2023, 12, 31, 19, 0, 30, tzinfo=tz), "m", 1.0)
        same = MetricSample(T0, "m", 1.0)
        rows = window_rollup([sample, same], window_seconds=60)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].count, 2)

    def test_fsum_is_deterministic(self) -> None:
        values = [0.1] * 10
        rows = window_rollup([at(0, value=v) for v in values], window_seconds=60)
        self.assertEqual(rows[0].total, 1.0)


class TestWindowRollupGapFilling(unittest.TestCase):
    def test_missing_windows_are_filled(self) -> None:
        samples = [at(0), at(180)]
        rows = window_rollup(samples, window_seconds=60)
        self.assertEqual(len(rows), 4)
        self.assertEqual([r.gap for r in rows], [False, True, True, False])

    def test_gap_row_has_neutral_values(self) -> None:
        rows = window_rollup([at(0), at(120)], window_seconds=60)
        gap = rows[1]
        self.assertTrue(gap.gap)
        self.assertEqual(gap.count, 0)
        self.assertEqual(gap.total, 0.0)
        self.assertIsNone(gap.minimum)
        self.assertIsNone(gap.maximum)
        self.assertIsNone(gap.mean)
        self.assertIsNone(gap.p50)
        self.assertIsNone(gap.p95)
        self.assertEqual(gap.window_start, T0 + timedelta(seconds=60))

    def test_gap_filling_is_per_metric(self) -> None:
        samples = [at(0, "a"), at(120, "a"), at(60, "b")]
        rows = window_rollup(samples, window_seconds=60)
        a_rows = [r for r in rows if r.metric == "a"]
        b_rows = [r for r in rows if r.metric == "b"]
        self.assertEqual([r.gap for r in a_rows], [False, True, False])
        self.assertEqual(len(b_rows), 1)
        self.assertFalse(b_rows[0].gap)

    def test_fill_gaps_false_emits_only_populated(self) -> None:
        rows = window_rollup([at(0), at(180)], window_seconds=60, fill_gaps=False)
        self.assertEqual([r.gap for r in rows], [False, False])
        self.assertEqual(rows[1].window_start, T0 + timedelta(seconds=180))

    def test_explicit_range_fills_leading_and_trailing_gaps(self) -> None:
        samples = [at(60)]
        rows = window_rollup(
            samples,
            window_seconds=60,
            start=T0,
            end=T0 + timedelta(seconds=240),
        )
        self.assertEqual([r.window_start for r in rows], [
            T0,
            T0 + timedelta(seconds=60),
            T0 + timedelta(seconds=120),
            T0 + timedelta(seconds=180),
        ])
        self.assertEqual([r.gap for r in rows], [True, False, True, True])

    def test_gap_window_for_range_only_metric_absent_when_no_samples(self) -> None:
        rows = window_rollup([], window_seconds=60, start=T0, end=T0 + timedelta(seconds=120))
        self.assertEqual(rows, [])


class TestWindowRollupRangeAndBoundaries(unittest.TestCase):
    def test_empty_input_returns_empty_list(self) -> None:
        self.assertEqual(window_rollup([], window_seconds=60), [])

    def test_empty_generator_returns_empty_list(self) -> None:
        self.assertEqual(window_rollup((s for s in []), window_seconds=60), [])

    def test_start_is_inclusive(self) -> None:
        rows = window_rollup([at(0), at(60)], window_seconds=60, start=T0 + timedelta(seconds=60))
        self.assertEqual(sum(r.count for r in rows), 1)
        self.assertEqual(rows[0].window_start, T0 + timedelta(seconds=60))

    def test_end_is_exclusive(self) -> None:
        rows = window_rollup(
            [at(59), at(60)], window_seconds=60, end=T0 + timedelta(seconds=60), fill_gaps=False
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].count, 1)
        self.assertEqual(rows[0].window_start, T0)

    def test_samples_outside_range_are_ignored(self) -> None:
        rows = window_rollup(
            [at(-60), at(0), at(600)],
            window_seconds=60,
            start=T0,
            end=T0 + timedelta(seconds=120),
        )
        self.assertEqual(sum(r.count for r in rows), 1)
        self.assertEqual(len(rows), 2)

    def test_boundary_sample_on_window_edge_goes_to_next_window(self) -> None:
        rows = window_rollup([at(59.999999), at(60)], window_seconds=60, fill_gaps=False)
        self.assertEqual([r.count for r in rows], [1, 1])

    def test_window_seconds_one(self) -> None:
        rows = window_rollup([at(0), at(1)], window_seconds=1)
        self.assertEqual(len(rows), 2)

    def test_samples_at_huge_epoch_distance(self) -> None:
        far = MetricSample(datetime(9999, 12, 31, 23, 58, 30, tzinfo=UTC), "m", 1.0)
        rows = window_rollup([far], window_seconds=60, fill_gaps=False)
        self.assertEqual(rows[0].window_start, datetime(9999, 12, 31, 23, 58, tzinfo=UTC))
        self.assertEqual(rows[0].window_end, datetime(9999, 12, 31, 23, 59, tzinfo=UTC))

    def test_window_past_max_datetime_rejected(self) -> None:
        far = MetricSample(datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC), "m", 1.0)
        with self.assertRaises(ValueError):
            window_rollup([far], window_seconds=3600, origin=T0 + timedelta(seconds=1800))

    def test_gap_window_cap_enforced(self) -> None:
        samples = [at(0), at(60 * (MAX_WINDOWS_PER_METRIC + 5))]
        with self.assertRaises(ValueError):
            window_rollup(samples, window_seconds=60)
        rows = window_rollup(samples, window_seconds=60, fill_gaps=False)
        self.assertEqual(len(rows), 2)

    def test_sum_overflow_rejected(self) -> None:
        samples = [at(0, value=1e308), at(0, value=1e308)]
        with self.assertRaises(ValueError):
            window_rollup(samples, window_seconds=60)


class TestWindowRollupInvalidInput(unittest.TestCase):
    def test_samples_must_be_iterable(self) -> None:
        for samples in (None, 5, "abc", b"abc"):
            with self.subTest(samples=samples):
                with self.assertRaises(TypeError):
                    window_rollup(samples, window_seconds=60)  # type: ignore[arg-type]

    def test_samples_must_contain_metric_samples(self) -> None:
        bad_records = [
            [at(0)],
            ("m", T0, 1.0),
            {"timestamp": T0, "metric": "m", "value": 1.0},
            None,
        ]
        for record in bad_records:
            with self.subTest(record=record):
                with self.assertRaises(TypeError):
                    window_rollup([at(0), record], window_seconds=60)  # type: ignore[list-item]

    def test_window_seconds_type_checked(self) -> None:
        for size in (60.0, "60", None, True, [60]):
            with self.subTest(size=size):
                with self.assertRaises(TypeError):
                    window_rollup([], window_seconds=size)  # type: ignore[arg-type]

    def test_window_seconds_range_checked(self) -> None:
        for size in (0, -60, 10**10):
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    window_rollup([], window_seconds=size)

    def test_kind_checked(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([], window_seconds=60, kind="sliding")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            window_rollup([], window_seconds=60, kind=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            window_rollup([], window_seconds=60, kind=["fixed"])  # type: ignore[arg-type]

    def test_fixed_rejects_origin(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([], window_seconds=60, kind=FIXED, origin=T0)

    def test_origin_must_be_aware_datetime(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([], window_seconds=60, origin=datetime(2024, 1, 1))
        with self.assertRaises(TypeError):
            window_rollup([], window_seconds=60, origin="2024-01-01")  # type: ignore[arg-type]

    def test_start_and_end_must_be_aware_datetimes(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([], window_seconds=60, start=datetime(2024, 1, 1))
        with self.assertRaises(TypeError):
            window_rollup([], window_seconds=60, end=0)  # type: ignore[arg-type]

    def test_start_must_precede_end(self) -> None:
        with self.assertRaises(ValueError):
            window_rollup([], window_seconds=60, start=T0, end=T0)
        with self.assertRaises(ValueError):
            window_rollup([], window_seconds=60, start=T0, end=T0 - timedelta(seconds=1))

    def test_fill_gaps_must_be_bool(self) -> None:
        for flag in (0, 1, None, "yes", []):
            with self.subTest(flag=flag):
                with self.assertRaises(TypeError):
                    window_rollup([], window_seconds=60, fill_gaps=flag)  # type: ignore[arg-type]

    def test_window_seconds_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            window_rollup([], 60)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
