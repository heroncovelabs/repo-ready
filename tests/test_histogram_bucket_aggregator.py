import unittest

from repo_ready.histogram_bucket_aggregator import (
    HistogramReport,
    aggregate_histogram,
    validate_bounds,
)


class TestAggregate(unittest.TestCase):
    def test_cumulative_counts(self) -> None:
        r = aggregate_histogram([0.5, 1, 1, 3, 10, 99], [1, 5, 10])
        self.assertEqual(
            r.buckets, (("1", 3), ("5", 4), ("10", 5), ("+Inf", 6))
        )
        self.assertEqual(r.count, 6)
        self.assertEqual(r.sum, 114.5)
        self.assertEqual((r.min, r.max), (0.5, 99.0))

    def test_empty_observations(self) -> None:
        r = aggregate_histogram([], [1.5])
        self.assertEqual(r.buckets, (("1.5", 0), ("+Inf", 0)))
        self.assertEqual((r.count, r.sum, r.min, r.max), (0, 0.0, None, None))

    def test_no_bounds(self) -> None:
        r = aggregate_histogram([1, 2], [])
        self.assertEqual(r.buckets, (("+Inf", 2),))

    def test_negative_values_and_boundaries(self) -> None:
        r = aggregate_histogram([-5, 0, 0.0], [-5, 0])
        self.assertEqual(r.buckets, (("-5", 1), ("0", 3), ("+Inf", 3)))
        self.assertEqual(r.min, -5.0)

    def test_exact_sum_order_independent(self) -> None:
        vals = [0.1] * 10 + [1e16, -1e16]
        a = aggregate_histogram(vals, [1])
        b = aggregate_histogram(list(reversed(vals)), [1])
        self.assertEqual(a.sum, b.sum)
        self.assertEqual(aggregate_histogram([0.1, 0.2], [1]).sum, 0.30000000000000004)

    def test_generator_input_and_determinism(self) -> None:
        r1 = aggregate_histogram((x for x in range(5)), (2, 4))
        r2 = aggregate_histogram(range(5), [2, 4])
        self.assertEqual(r1, r2)
        self.assertEqual(r1.buckets, (("2", 3), ("4", 5), ("+Inf", 5)))

    def test_to_dict(self) -> None:
        d = aggregate_histogram([2], [1]).to_dict()
        self.assertEqual(
            d,
            {
                "buckets": [{"le": "1", "count": 0}, {"le": "+Inf", "count": 1}],
                "count": 1,
                "sum": 2.0,
                "min": 2.0,
                "max": 2.0,
            },
        )
        self.assertIsInstance(aggregate_histogram([], []), HistogramReport)


class TestErrors(unittest.TestCase):
    def test_bad_bounds(self) -> None:
        for bad in ([1, 1], [2, 1], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                validate_bounds(bad)
        for bad in (["a"], [True], [None]):
            with self.assertRaises(TypeError):
                validate_bounds(bad)
        with self.assertRaises(TypeError):
            validate_bounds("12")
        with self.assertRaises(TypeError):
            validate_bounds(5)  # type: ignore[arg-type]

    def test_bad_observations(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                aggregate_histogram([1, bad], [1])
        for bad in ("1", None, True, [1]):
            with self.assertRaises(TypeError):
                aggregate_histogram([bad], [1])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            aggregate_histogram("12", [1])
        with self.assertRaises(TypeError):
            aggregate_histogram(5, [1])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
