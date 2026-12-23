import functools
import random
import unittest

from repo_ready.levenshtein_bounded_distance_c23p1 import (
    LevenshteinError,
    levenshtein_distance,
    levenshtein_similarity,
)


def _reference_distance(a: str, b: str) -> int:
    """Plain recursive definition, used as an independent oracle."""

    @functools.lru_cache(maxsize=None)
    def go(i: int, j: int) -> int:
        if i == 0:
            return j
        if j == 0:
            return i
        return min(
            go(i - 1, j) + 1,
            go(i, j - 1) + 1,
            go(i - 1, j - 1) + (a[i - 1] != b[j - 1]),
        )

    return go(len(a), len(b))


def _random_pairs(count: int) -> list[tuple[str, str]]:
    rng = random.Random(1234)
    pairs = []
    for _ in range(count):
        a = "".join(rng.choice("abc") for _ in range(rng.randint(0, 8)))
        b = "".join(rng.choice("abc") for _ in range(rng.randint(0, 8)))
        pairs.append((a, b))
    return pairs


class TestLevenshteinDistance(unittest.TestCase):
    def test_known_distances(self) -> None:
        cases = [
            ("kitten", "sitting", 3),
            ("flaw", "lawn", 2),
            ("saturday", "sunday", 3),
            ("gumbo", "gambol", 2),
            ("abc", "abc", 0),
            ("abc", "xyz", 3),
            ("ab", "ba", 2),
        ]
        for a, b, expected in cases:
            with self.subTest(a=a, b=b):
                self.assertEqual(levenshtein_distance(a, b), expected)

    def test_empty_strings(self) -> None:
        self.assertEqual(levenshtein_distance("", ""), 0)
        self.assertEqual(levenshtein_distance("", "abc"), 3)
        self.assertEqual(levenshtein_distance("abcd", ""), 4)

    def test_is_symmetric(self) -> None:
        for a, b in _random_pairs(50):
            with self.subTest(a=a, b=b):
                self.assertEqual(levenshtein_distance(a, b), levenshtein_distance(b, a))

    def test_matches_reference_implementation(self) -> None:
        for a, b in _random_pairs(300):
            with self.subTest(a=a, b=b):
                self.assertEqual(levenshtein_distance(a, b), _reference_distance(a, b))

    def test_shared_prefix_and_suffix(self) -> None:
        self.assertEqual(levenshtein_distance("prefix-X-suffix", "prefix-YZ-suffix"), 2)
        self.assertEqual(levenshtein_distance("aaaa", "aa"), 2)
        self.assertEqual(levenshtein_distance("abcabc", "abc"), 3)

    def test_unicode_counts_code_points(self) -> None:
        self.assertEqual(levenshtein_distance("café", "cafe"), 1)
        self.assertEqual(levenshtein_distance("日本語", "日本"), 1)
        self.assertEqual(levenshtein_distance("🙂🙂", "🙂"), 1)


class TestMaxDistance(unittest.TestCase):
    def test_returns_distance_when_within_limit(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=3), 3)
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=10), 3)

    def test_returns_none_when_over_limit(self) -> None:
        self.assertIsNone(levenshtein_distance("kitten", "sitting", max_distance=2))
        self.assertIsNone(levenshtein_distance("abc", "xyz", max_distance=0))

    def test_zero_limit_accepts_only_equal_strings(self) -> None:
        self.assertEqual(levenshtein_distance("same", "same", max_distance=0), 0)
        self.assertEqual(levenshtein_distance("", "", max_distance=0), 0)
        self.assertIsNone(levenshtein_distance("same", "sane", max_distance=0))

    def test_length_difference_cutoff(self) -> None:
        self.assertIsNone(levenshtein_distance("a", "a" * 100, max_distance=5))
        self.assertIsNone(levenshtein_distance("", "abc", max_distance=2))
        self.assertEqual(levenshtein_distance("", "abc", max_distance=3), 3)

    def test_early_cutoff_on_long_dissimilar_strings(self) -> None:
        self.assertIsNone(levenshtein_distance("a" * 2000, "b" * 2000, max_distance=3))

    def test_bounded_agrees_with_unbounded_for_every_limit(self) -> None:
        for a, b in _random_pairs(150):
            exact = _reference_distance(a, b)
            for limit in range(0, 10):
                expected = exact if exact <= limit else None
                with self.subTest(a=a, b=b, limit=limit):
                    self.assertEqual(levenshtein_distance(a, b, max_distance=limit), expected)

    def test_max_distance_by_keyword_or_position(self) -> None:
        self.assertEqual(levenshtein_distance("ab", "ac", 1), 1)
        self.assertEqual(levenshtein_distance("ab", "ac", max_distance=None), 1)


class TestLevenshteinSimilarity(unittest.TestCase):
    def test_identical_strings_score_one(self) -> None:
        self.assertEqual(levenshtein_similarity("abc", "abc"), 1.0)
        self.assertEqual(levenshtein_similarity("", ""), 1.0)

    def test_completely_different_scores_zero(self) -> None:
        self.assertEqual(levenshtein_similarity("abc", "xyz"), 0.0)
        self.assertEqual(levenshtein_similarity("", "abc"), 0.0)

    def test_partial_similarity(self) -> None:
        self.assertAlmostEqual(levenshtein_similarity("kitten", "sitting"), 1 - 3 / 7)
        self.assertAlmostEqual(levenshtein_similarity("abcd", "abce"), 0.75)

    def test_is_symmetric_and_bounded(self) -> None:
        for a, b in _random_pairs(100):
            with self.subTest(a=a, b=b):
                score = levenshtein_similarity(a, b)
                self.assertEqual(score, levenshtein_similarity(b, a))
                self.assertGreaterEqual(score, 0.0)
                self.assertLessEqual(score, 1.0)

    def test_returns_float(self) -> None:
        self.assertIsInstance(levenshtein_similarity("a", "a"), float)
        self.assertIsInstance(levenshtein_similarity("", ""), float)


class TestInvalidInput(unittest.TestCase):
    def test_non_string_arguments_rejected(self) -> None:
        for bad in (None, 1, b"abc", ["a"], ("a",)):
            with self.subTest(bad=bad):
                with self.assertRaises(LevenshteinError):
                    levenshtein_distance(bad, "abc")  # type: ignore[arg-type]
                with self.assertRaises(LevenshteinError):
                    levenshtein_distance("abc", bad)  # type: ignore[arg-type]
                with self.assertRaises(LevenshteinError):
                    levenshtein_similarity(bad, "abc")  # type: ignore[arg-type]
                with self.assertRaises(LevenshteinError):
                    levenshtein_similarity("abc", bad)  # type: ignore[arg-type]

    def test_negative_max_distance_rejected(self) -> None:
        with self.assertRaisesRegex(LevenshteinError, ">= 0"):
            levenshtein_distance("a", "b", max_distance=-1)

    def test_non_integer_max_distance_rejected(self) -> None:
        for bad in (1.5, "2", True, False):
            with self.subTest(bad=bad), self.assertRaises(LevenshteinError):
                levenshtein_distance("a", "b", max_distance=bad)  # type: ignore[arg-type]

    def test_validation_happens_before_shortcuts(self) -> None:
        with self.assertRaises(LevenshteinError):
            levenshtein_distance("same", "same", max_distance=-3)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LevenshteinError, ValueError))


if __name__ == "__main__":
    unittest.main()
