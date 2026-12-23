import unittest

from repo_ready.sf3_e2e_score_summary import summarize_scores


class TestSummarizeScores(unittest.TestCase):
    def test_normal(self) -> None:
        self.assertEqual(
            summarize_scores([1, 2, 3, 4]),
            {"count": 4, "min": 1.0, "max": 4.0, "mean": 2.5},
        )

    def test_accepts_generator(self) -> None:
        result = summarize_scores(x for x in (0.5, 1.5))
        self.assertEqual(result["mean"], 1.0)

    def test_empty(self) -> None:
        self.assertEqual(
            summarize_scores([]),
            {"count": 0, "min": None, "max": None, "mean": None},
        )

    def test_single(self) -> None:
        self.assertEqual(
            summarize_scores([7.5]),
            {"count": 1, "min": 7.5, "max": 7.5, "mean": 7.5},
        )

    def test_negative(self) -> None:
        result = summarize_scores([-3, 3, -9])
        self.assertEqual((result["min"], result["max"]), (-9.0, 3.0))

    def test_non_finite(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                summarize_scores([1.0, bad])

    def test_non_numeric(self) -> None:
        for bad in ("1", None, True):
            with self.assertRaises(TypeError):
                summarize_scores([bad])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
