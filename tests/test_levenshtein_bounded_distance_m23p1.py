import itertools
import unittest

from repo_ready.levenshtein_bounded_distance_m23p1 import (
    levenshtein_distance,
    normalized_similarity,
)


def _reference_distance(source: str, target: str) -> int:
    """Full-matrix Levenshtein used as an independent oracle."""
    rows, cols = len(source) + 1, len(target) + 1
    matrix = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        matrix[i][0] = i
    for j in range(cols):
        matrix[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if source[i - 1] == target[j - 1] else 1
            matrix[i][j] = min(
                matrix[i - 1][j] + 1,
                matrix[i][j - 1] + 1,
                matrix[i - 1][j - 1] + cost,
            )
    return matrix[-1][-1]


class TestLevenshteinDistance(unittest.TestCase):
    def test_known_pairs(self) -> None:
        cases = [
            ("kitten", "sitting", 3),
            ("flaw", "lawn", 2),
            ("intention", "execution", 5),
            ("gumbo", "gambol", 2),
            ("abc", "abc", 0),
            ("abc", "abd", 1),
            ("abc", "xyz", 3),
            ("ab", "ba", 2),
        ]
        for source, target, expected in cases:
            with self.subTest(source=source, target=target):
                self.assertEqual(levenshtein_distance(source, target), expected)

    def test_empty_strings(self) -> None:
        self.assertEqual(levenshtein_distance("", ""), 0)
        self.assertEqual(levenshtein_distance("", "abc"), 3)
        self.assertEqual(levenshtein_distance("abcd", ""), 4)

    def test_symmetric(self) -> None:
        self.assertEqual(
            levenshtein_distance("sunday", "saturday"),
            levenshtein_distance("saturday", "sunday"),
        )

    def test_case_sensitive_and_unicode(self) -> None:
        self.assertEqual(levenshtein_distance("Hello", "hello"), 1)
        self.assertEqual(levenshtein_distance("café", "cafe"), 1)
        self.assertEqual(levenshtein_distance("日本語", "日本"), 1)

    def test_matches_reference_exhaustively(self) -> None:
        words = ["".join(p) for n in range(4) for p in itertools.product("ab", repeat=n)]
        words += ["abcab", "bacba", "ccc"]
        for source, target in itertools.product(words, repeat=2):
            with self.subTest(source=source, target=target):
                self.assertEqual(
                    levenshtein_distance(source, target),
                    _reference_distance(source, target),
                )


class TestBoundedDistance(unittest.TestCase):
    def test_within_bound_returns_exact_distance(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=3), 3)
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=10), 3)

    def test_exceeding_bound_returns_none(self) -> None:
        self.assertIsNone(levenshtein_distance("kitten", "sitting", max_distance=2))
        self.assertIsNone(levenshtein_distance("abc", "xyz", max_distance=0))

    def test_zero_bound(self) -> None:
        self.assertEqual(levenshtein_distance("same", "same", max_distance=0), 0)
        self.assertEqual(levenshtein_distance("", "", max_distance=0), 0)
        self.assertIsNone(levenshtein_distance("same", "sane", max_distance=0))

    def test_length_difference_cutoff(self) -> None:
        self.assertIsNone(levenshtein_distance("a", "abcdef", max_distance=4))
        self.assertIsNone(levenshtein_distance("", "abc", max_distance=2))
        self.assertEqual(levenshtein_distance("", "abc", max_distance=3), 3)

    def test_early_row_cutoff(self) -> None:
        self.assertIsNone(levenshtein_distance("a" * 50, "b" * 50, max_distance=5))

    def test_bound_agrees_with_unbounded(self) -> None:
        words = ["", "a", "ab", "abc", "abcd", "bcda", "xyz", "kitten", "sitting"]
        for source, target in itertools.product(words, repeat=2):
            exact = _reference_distance(source, target)
            for bound in range(0, 8):
                with self.subTest(source=source, target=target, bound=bound):
                    expected = exact if exact <= bound else None
                    self.assertEqual(
                        levenshtein_distance(source, target, max_distance=bound),
                        expected,
                    )


class TestNormalizedSimilarity(unittest.TestCase):
    def test_identical_strings(self) -> None:
        self.assertEqual(normalized_similarity("abc", "abc"), 1.0)
        self.assertEqual(normalized_similarity("", ""), 1.0)

    def test_completely_different(self) -> None:
        self.assertEqual(normalized_similarity("abc", "xyz"), 0.0)
        self.assertEqual(normalized_similarity("", "abc"), 0.0)

    def test_partial_similarity(self) -> None:
        self.assertAlmostEqual(normalized_similarity("kitten", "sitting"), 1 - 3 / 7)
        self.assertAlmostEqual(normalized_similarity("abcd", "abce"), 0.75)

    def test_symmetric_and_in_range(self) -> None:
        words = ["", "a", "ab", "ba", "abc", "kitten", "sitting"]
        for source, target in itertools.product(words, repeat=2):
            with self.subTest(source=source, target=target):
                score = normalized_similarity(source, target)
                self.assertGreaterEqual(score, 0.0)
                self.assertLessEqual(score, 1.0)
                self.assertEqual(score, normalized_similarity(target, source))


class TestInvalidInput(unittest.TestCase):
    def test_non_string_inputs(self) -> None:
        for bad in (None, 1, b"abc", ["a"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    levenshtein_distance(bad, "abc")  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    levenshtein_distance("abc", bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    normalized_similarity(bad, "abc")  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    normalized_similarity("abc", bad)  # type: ignore[arg-type]

    def test_non_integer_max_distance(self) -> None:
        for bad in (1.5, "2", True, False):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    levenshtein_distance("a", "b", max_distance=bad)  # type: ignore[arg-type]

    def test_negative_max_distance(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_distance must be >= 0"):
            levenshtein_distance("a", "b", max_distance=-1)

    def test_invalid_bound_rejected_even_for_equal_strings(self) -> None:
        with self.assertRaises(ValueError):
            levenshtein_distance("same", "same", max_distance=-1)


if __name__ == "__main__":
    unittest.main()
