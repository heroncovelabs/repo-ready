import math
import unittest

from repo_ready.ewma_smoothing_series_s23p1 import (
    ewma_last,
    ewma_series,
    validate_alpha,
)


class TestEwma(unittest.TestCase):
    def test_basic(self) -> None:
        self.assertEqual(ewma_series([1, 2, 3], 0.5), [1.0, 1.5, 2.25])

    def test_alpha_one_identity(self) -> None:
        self.assertEqual(ewma_series([4, 9, 2], 1), [4.0, 9.0, 2.0])

    def test_empty_and_single(self) -> None:
        self.assertEqual(ewma_series([], 0.3), [])
        self.assertEqual(ewma_series([5], 0.3), [5.0])

    def test_generator_and_deterministic(self) -> None:
        a = ewma_series((x for x in [1, 2, 3]), 0.2)
        b = ewma_series([1, 2, 3], 0.2)
        self.assertEqual(a, b)

    def test_last(self) -> None:
        self.assertEqual(ewma_last([1, 2, 3], 0.5), 2.25)
        with self.assertRaises(ValueError):
            ewma_last([], 0.5)

    def test_bad_alpha(self) -> None:
        for bad in (0, 0.0, -0.1, 1.0001, math.nan, math.inf):
            with self.assertRaises(ValueError):
                validate_alpha(bad)
        for bad in (True, "0.5", None):
            with self.assertRaises(TypeError):
                validate_alpha(bad)  # type: ignore[arg-type]

    def test_bad_values(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                ewma_series([1, bad], 0.5)
        for bad in (True, "1", None):
            with self.assertRaises(TypeError):
                ewma_series([1, bad], 0.5)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            ewma_series("123", 0.5)


if __name__ == "__main__":
    unittest.main()
