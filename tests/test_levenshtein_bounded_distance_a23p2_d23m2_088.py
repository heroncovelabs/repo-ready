import itertools
import unittest

from repo_ready.levenshtein_bounded_distance_a23p2_d23m2_088 import (
    levenshtein_distance,
    levenshtein_similarity,
)


def _reference_distance(a: str, b: str) -> int:
    """Plain full-table Levenshtein used as an oracle."""
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        table[i][0] = i
    for j in range(len(b) + 1):
        table[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1, table[i - 1][j - 1] + cost)
    return table[len(a)][len(b)]


def _all_strings(alphabet: str, max_length: int) -> list[str]:
    return [
        "".join(chars)
        for length in range(max_length + 1)
        for chars in itertools.product(alphabet, repeat=length)
    ]


class TestLevenshteinDistance(unittest.TestCase):
    def test_known_pairs(self) -> None:
        cases = [
            ("kitten", "sitting", 3),
            ("flaw", "lawn", 2),
            ("saturday", "sunday", 3),
            ("intention", "execution", 5),
            ("abc", "abc", 0),
            ("abc", "cba", 2),
            ("book", "back", 2),
        ]
        for a, b, expected in cases:
            with self.subTest(a=a, b=b):
                self.assertEqual(levenshtein_distance(a, b), expected)

    def test_empty_strings(self) -> None:
        self.assertEqual(levenshtein_distance("", ""), 0)
        self.assertEqual(levenshtein_distance("", "abc"), 3)
        self.assertEqual(levenshtein_distance("abcd", ""), 4)

    def test_symmetric(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting"), levenshtein_distance("sitting", "kitten"))

    def test_case_sensitive_and_unicode(self) -> None:
        self.assertEqual(levenshtein_distance("Hello", "hello"), 1)
        self.assertEqual(levenshtein_distance("café", "cafe"), 1)
        self.assertEqual(levenshtein_distance("日本語", "日本"), 1)
        self.assertEqual(levenshtein_distance("🙂🙂", "🙂"), 1)

    def test_matches_reference_exhaustively(self) -> None:
        strings = _all_strings("ab", 4)
        for a, b in itertools.product(strings, repeat=2):
            with self.subTest(a=a, b=b):
                self.assertEqual(levenshtein_distance(a, b), _reference_distance(a, b))

    def test_deterministic(self) -> None:
        results = {levenshtein_distance("repository", "repositories", 3) for _ in range(5)}
        self.assertEqual(results, {3})


class TestBoundedDistance(unittest.TestCase):
    def test_within_bound_returns_exact_distance(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting", 3), 3)
        self.assertEqual(levenshtein_distance("kitten", "sitting", 10), 3)

    def test_exceeding_bound_returns_none(self) -> None:
        self.assertIsNone(levenshtein_distance("kitten", "sitting", 2))
        self.assertIsNone(levenshtein_distance("abc", "xyz", 0))

    def test_zero_bound(self) -> None:
        self.assertEqual(levenshtein_distance("same", "same", 0), 0)
        self.assertEqual(levenshtein_distance("", "", 0), 0)
        self.assertIsNone(levenshtein_distance("same", "sane", 0))

    def test_length_difference_cutoff(self) -> None:
        self.assertIsNone(levenshtein_distance("a", "a" * 100, 5))
        self.assertIsNone(levenshtein_distance("", "abc", 2))
        self.assertEqual(levenshtein_distance("", "abc", 3), 3)

    def test_long_inputs_with_small_bound(self) -> None:
        a = "x" * 5000
        b = "x" * 2500 + "y" + "x" * 2499
        self.assertEqual(levenshtein_distance(a, b, 1), 1)
        self.assertIsNone(levenshtein_distance("a" * 5000, "b" * 5000, 3))

    def test_bounded_matches_reference_exhaustively(self) -> None:
        strings = _all_strings("abc", 3)
        for a, b in itertools.product(strings, repeat=2):
            exact = _reference_distance(a, b)
            for bound in range(5):
                expected = exact if exact <= bound else None
                with self.subTest(a=a, b=b, bound=bound):
                    self.assertEqual(levenshtein_distance(a, b, bound), expected)

    def test_none_bound_is_unbounded(self) -> None:
        self.assertEqual(levenshtein_distance("abc", "xyz", None), 3)


class TestLevenshteinSimilarity(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        self.assertEqual(levenshtein_similarity("abc", "abc"), 1.0)
        self.assertEqual(levenshtein_similarity("", ""), 1.0)

    def test_completely_different(self) -> None:
        self.assertEqual(levenshtein_similarity("abc", "xyz"), 0.0)
        self.assertEqual(levenshtein_similarity("", "abc"), 0.0)

    def test_partial(self) -> None:
        self.assertAlmostEqual(levenshtein_similarity("kitten", "sitting"), 1 - 3 / 7)
        self.assertAlmostEqual(levenshtein_similarity("abcd", "abce"), 0.75)

    def test_symmetric_and_in_range(self) -> None:
        strings = _all_strings("ab", 3)
        for a, b in itertools.product(strings, repeat=2):
            with self.subTest(a=a, b=b):
                score = levenshtein_similarity(a, b)
                self.assertGreaterEqual(score, 0.0)
                self.assertLessEqual(score, 1.0)
                self.assertEqual(score, levenshtein_similarity(b, a))


class TestInvalidInput(unittest.TestCase):
    def test_non_string_operands(self) -> None:
        for bad in (None, 1, b"abc", ["a"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    levenshtein_distance(bad, "abc")  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    levenshtein_distance("abc", bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    levenshtein_similarity(bad, "abc")  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    levenshtein_similarity("abc", bad)  # type: ignore[arg-type]

    def test_non_integer_bound(self) -> None:
        for bad in (1.5, "2", True, False):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    levenshtein_distance("a", "b", bad)  # type: ignore[arg-type]

    def test_negative_bound(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            levenshtein_distance("a", "b", -1)


if __name__ == "__main__":
    unittest.main()
