import unittest

from repo_ready.histogram_bucket_aggregator_a23p2_d23m2_091 import (
    HistogramError,
    aggregate,
    validate_bounds,
)


class TestAggregate(unittest.TestCase):
    def test_basic_cumulative(self) -> None:
        r = aggregate([1, 5, 5, 10, 11], [1, 5, 10])
        self.assertEqual(r.counts, (1, 3, 4, 5))
        self.assertEqual(r.count, 5)
        self.assertEqual(r.total, 32)
        self.assertEqual((r.minimum, r.maximum), (1, 11))

    def test_empty_values(self) -> None:
        r = aggregate([], [1, 2])
        self.assertEqual(r.counts, (0, 0, 0))
        self.assertEqual(r.count, 0)
        self.assertEqual(r.total, 0)
        self.assertIsNone(r.minimum)
        self.assertIsNone(r.maximum)

    def test_no_bounds(self) -> None:
        r = aggregate([3, -2], [])
        self.assertEqual(r.counts, (2,))
        self.assertEqual((r.minimum, r.maximum), (-2, 3))

    def test_exact_float_sum(self) -> None:
        r = aggregate([0.1] * 10, [1])
        self.assertEqual(r.total, 1.0)

    def test_generator_input_and_negative(self) -> None:
        r = aggregate((x for x in (-5, 0, 5)), [-1, 0])
        self.assertEqual(r.counts, (1, 2, 3))

    def test_to_dict(self) -> None:
        d = aggregate([2], [1, 2]).to_dict()
        self.assertEqual(
            d["buckets"],
            [
                {"le": 1, "count": 0},
                {"le": 2, "count": 1},
                {"le": "+Inf", "count": 1},
            ],
        )
        self.assertEqual((d["count"], d["sum"], d["min"], d["max"]), (1, 2, 2, 2))

    def test_deterministic(self) -> None:
        self.assertEqual(aggregate([3, 1, 2], [2]), aggregate([3, 1, 2], [2]))


class TestErrors(unittest.TestCase):
    def test_bad_bounds(self) -> None:
        for bad in ([1, 1], [2, 1], [float("nan")], [float("inf")], ["a"], [True], "12", 5):
            with self.assertRaises(HistogramError, msg=repr(bad)):
                validate_bounds(bad)  # type: ignore[arg-type]

    def test_bad_values(self) -> None:
        for bad in ([float("nan")], [float("-inf")], ["1"], [None], [False]):
            with self.assertRaises(HistogramError, msg=repr(bad)):
                aggregate(bad, [1])  # type: ignore[list-item]
        with self.assertRaises(HistogramError):
            aggregate("12", [1])  # type: ignore[arg-type]
        with self.assertRaises(HistogramError):
            aggregate(5, [1])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
