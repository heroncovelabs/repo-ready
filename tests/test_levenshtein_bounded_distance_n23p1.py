import functools
import random
import unittest

from repo_ready.levenshtein_bounded_distance_n23p1 import (
    levenshtein_distance,
    levenshtein_similarity,
)


def reference_distance(source: str, target: str) -> int:
    @functools.lru_cache(maxsize=None)
    def solve(i: int, j: int) -> int:
        if i == 0:
            return j
        if j == 0:
            return i
        cost = 0 if source[i - 1] == target[j - 1] else 1
        return min(solve(i - 1, j) + 1, solve(i, j - 1) + 1, solve(i - 1, j - 1) + cost)

    return solve(len(source), len(target))


class TestLevenshteinDistance(unittest.TestCase):
    def test_known_pairs(self) -> None:
        cases = [
            ("kitten", "sitting", 3),
            ("flaw", "lawn", 2),
            ("intention", "execution", 5),
            ("abc", "abc", 0),
            ("abc", "abd", 1),
            ("abc", "ab", 1),
            ("ab", "abc", 1),
            ("abc", "xyz", 3),
            ("ca", "abc", 3),
        ]
        for source, target, expected in cases:
            with self.subTest(source=source, target=target):
                self.assertEqual(levenshtein_distance(source, target), expected)

    def test_empty_strings(self) -> None:
        self.assertEqual(levenshtein_distance("", ""), 0)
        self.assertEqual(levenshtein_distance("", "abc"), 3)
        self.assertEqual(levenshtein_distance("abcd", ""), 4)

    def test_is_symmetric(self) -> None:
        self.assertEqual(
            levenshtein_distance("saturday", "sunday"),
            levenshtein_distance("sunday", "saturday"),
        )

    def test_is_case_sensitive_and_unicode_aware(self) -> None:
        self.assertEqual(levenshtein_distance("Hello", "hello"), 1)
        self.assertEqual(levenshtein_distance("café", "cafe"), 1)
        self.assertEqual(levenshtein_distance("日本語", "日本"), 1)

    def test_matches_reference_on_seeded_random_pairs(self) -> None:
        rng = random.Random(23)
        for _ in range(300):
            source = "".join(rng.choices("abc", k=rng.randint(0, 8)))
            target = "".join(rng.choices("abc", k=rng.randint(0, 8)))
            expected = reference_distance(source, target)
            with self.subTest(source=source, target=target):
                self.assertEqual(levenshtein_distance(source, target), expected)
                for bound in range(0, 10):
                    result = levenshtein_distance(source, target, max_distance=bound)
                    self.assertEqual(result, expected if expected <= bound else None)


class TestMaxDistance(unittest.TestCase):
    def test_within_bound_returns_exact_distance(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=3), 3)
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=10), 3)

    def test_exceeding_bound_returns_none(self) -> None:
        self.assertIsNone(levenshtein_distance("kitten", "sitting", max_distance=2))

    def test_zero_bound(self) -> None:
        self.assertEqual(levenshtein_distance("same", "same", max_distance=0), 0)
        self.assertEqual(levenshtein_distance("", "", max_distance=0), 0)
        self.assertIsNone(levenshtein_distance("same", "sane", max_distance=0))

    def test_length_difference_cutoff(self) -> None:
        self.assertIsNone(levenshtein_distance("a", "a" * 100, max_distance=5))
        self.assertIsNone(levenshtein_distance("", "abc", max_distance=2))
        self.assertEqual(levenshtein_distance("", "abc", max_distance=3), 3)

    def test_early_cutoff_on_long_dissimilar_strings(self) -> None:
        self.assertIsNone(levenshtein_distance("a" * 2000, "b" * 2000, max_distance=1))

    def test_none_bound_means_unbounded(self) -> None:
        self.assertEqual(levenshtein_distance("abc", "xyz", max_distance=None), 3)


class TestLevenshteinSimilarity(unittest.TestCase):
    def test_identical_strings_score_one(self) -> None:
        self.assertEqual(levenshtein_similarity("abc", "abc"), 1.0)
        self.assertEqual(levenshtein_similarity("", ""), 1.0)

    def test_completely_different_strings_score_zero(self) -> None:
        self.assertEqual(levenshtein_similarity("abc", "xyz"), 0.0)
        self.assertEqual(levenshtein_similarity("", "abc"), 0.0)

    def test_partial_similarity(self) -> None:
        self.assertAlmostEqual(levenshtein_similarity("kitten", "sitting"), 1 - 3 / 7)
        self.assertAlmostEqual(levenshtein_similarity("abcd", "abce"), 0.75)

    def test_is_symmetric_and_bounded(self) -> None:
        rng = random.Random(1)
        for _ in range(100):
            source = "".join(rng.choices("xy", k=rng.randint(0, 6)))
            target = "".join(rng.choices("xy", k=rng.randint(0, 6)))
            score = levenshtein_similarity(source, target)
            self.assertEqual(score, levenshtein_similarity(target, source))
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)


class TestInvalidInput(unittest.TestCase):
    def test_non_string_inputs_raise_type_error(self) -> None:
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

    def test_non_integer_bound_raises_type_error(self) -> None:
        for bad in (1.5, "2", True, False):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    levenshtein_distance("a", "b", max_distance=bad)  # type: ignore[arg-type]

    def test_negative_bound_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            levenshtein_distance("a", "b", max_distance=-1)

    def test_bound_validated_even_for_equal_strings(self) -> None:
        with self.assertRaises(ValueError):
            levenshtein_distance("same", "same", max_distance=-1)


if __name__ == "__main__":
    unittest.main()
