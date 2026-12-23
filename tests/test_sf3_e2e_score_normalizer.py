import unittest

from repo_ready.sf3_e2e_score_normalizer import normalize_scores


class TestNormalizeScores(unittest.TestCase):
    def test_normal(self) -> None:
        self.assertEqual(normalize_scores([0, 5, 10]), [0.0, 0.5, 1.0])

    def test_unsorted_negative(self) -> None:
        self.assertEqual(normalize_scores([3, -1, 1]), [1.0, 0.0, 0.5])

    def test_range_bounds(self) -> None:
        out = normalize_scores([0.1, 0.7, 0.3, 9.9])
        self.assertEqual(min(out), 0.0)
        self.assertEqual(max(out), 1.0)

    def test_empty(self) -> None:
        self.assertEqual(normalize_scores([]), [])

    def test_constant(self) -> None:
        self.assertEqual(normalize_scores([4, 4, 4]), [1.0, 1.0, 1.0])
        self.assertEqual(normalize_scores([7]), [1.0])

    def test_non_finite(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                normalize_scores([1.0, bad, 2.0])

    def test_extreme_magnitudes(self) -> None:
        self.assertEqual(normalize_scores([-1e308, 0.0, 1e308]), [0.0, 0.5, 1.0])

    def test_generator_input(self) -> None:
        self.assertEqual(normalize_scores(x for x in (1, 2, 3)), [0.0, 0.5, 1.0])


if __name__ == "__main__":
    unittest.main()
