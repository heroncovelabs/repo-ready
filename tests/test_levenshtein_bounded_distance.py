import random
import unittest

from repo_ready.levenshtein_bounded_distance import (
    levenshtein_distance,
    levenshtein_similarity,
)


def reference_distance(source: str, target: str) -> int:
    # Textbook full-matrix Wagner-Fischer, used as an oracle.
    rows = len(source) + 1
    cols = len(target) + 1
    table = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        table[i][0] = i
    for j in range(cols):
        table[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if source[i - 1] == target[j - 1] else 1
            table[i][j] = min(
                table[i - 1][j] + 1,
                table[i][j - 1] + 1,
                table[i - 1][j - 1] + cost,
            )
    return table[-1][-1]


def random_pairs(count: int) -> list[tuple[str, str]]:
    rng = random.Random(1234)
    pairs = []
    for _ in range(count):
        a = "".join(rng.choice("abc") for _ in range(rng.randint(0, 9)))
        b = "".join(rng.choice("abc") for _ in range(rng.randint(0, 9)))
        pairs.append((a, b))
    return pairs


class TestLevenshteinDistance(unittest.TestCase):
    def test_classic_examples(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting"), 3)
        self.assertEqual(levenshtein_distance("flaw", "lawn"), 2)
        self.assertEqual(levenshtein_distance("saturday", "sunday"), 3)
        self.assertEqual(levenshtein_distance("intention", "execution"), 5)

    def test_identical_strings(self) -> None:
        self.assertEqual(levenshtein_distance("", ""), 0)
        self.assertEqual(levenshtein_distance("repo", "repo"), 0)

    def test_empty_side_costs_full_length(self) -> None:
        self.assertEqual(levenshtein_distance("", "abc"), 3)
        self.assertEqual(levenshtein_distance("abcd", ""), 4)

    def test_single_edits(self) -> None:
        self.assertEqual(levenshtein_distance("cat", "cut"), 1)
        self.assertEqual(levenshtein_distance("cat", "cart"), 1)
        self.assertEqual(levenshtein_distance("cart", "cat"), 1)

    def test_transposition_costs_two(self) -> None:
        self.assertEqual(levenshtein_distance("ab", "ba"), 2)

    def test_completely_different(self) -> None:
        self.assertEqual(levenshtein_distance("abc", "xyz"), 3)

    def test_case_sensitive(self) -> None:
        self.assertEqual(levenshtein_distance("Repo", "repo"), 1)

    def test_unicode_code_points(self) -> None:
        self.assertEqual(levenshtein_distance("café", "cafe"), 1)
        self.assertEqual(levenshtein_distance("日本語", "日本"), 1)

    def test_symmetric(self) -> None:
        for a, b in random_pairs(100):
            self.assertEqual(levenshtein_distance(a, b), levenshtein_distance(b, a))

    def test_matches_reference_implementation(self) -> None:
        for a, b in random_pairs(300):
            self.assertEqual(levenshtein_distance(a, b), reference_distance(a, b), (a, b))

    def test_shared_prefix_and_suffix(self) -> None:
        self.assertEqual(levenshtein_distance("prefix-abc-suffix", "prefix-xbz-suffix"), 2)
        self.assertEqual(levenshtein_distance("aaaa", "aa"), 2)


class TestBoundedDistance(unittest.TestCase):
    def test_within_bound_returns_exact_distance(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=3), 3)
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=10), 3)

    def test_over_bound_returns_none(self) -> None:
        self.assertIsNone(levenshtein_distance("kitten", "sitting", max_distance=2))

    def test_zero_bound(self) -> None:
        self.assertEqual(levenshtein_distance("same", "same", max_distance=0), 0)
        self.assertIsNone(levenshtein_distance("same", "sane", max_distance=0))
        self.assertEqual(levenshtein_distance("", "", max_distance=0), 0)

    def test_length_difference_cutoff(self) -> None:
        self.assertIsNone(levenshtein_distance("a", "a" * 50, max_distance=10))
        self.assertIsNone(levenshtein_distance("", "abc", max_distance=2))
        self.assertEqual(levenshtein_distance("", "abc", max_distance=3), 3)

    def test_early_row_cutoff(self) -> None:
        self.assertIsNone(levenshtein_distance("a" * 200, "b" * 200, max_distance=5))

    def test_bounded_agrees_with_unbounded(self) -> None:
        for a, b in random_pairs(200):
            exact = reference_distance(a, b)
            for bound in range(0, 10):
                expected = exact if exact <= bound else None
                self.assertEqual(
                    levenshtein_distance(a, b, max_distance=bound), expected, (a, b, bound)
                )

    def test_negative_bound_rejected(self) -> None:
        with self.assertRaises(ValueError):
            levenshtein_distance("a", "b", max_distance=-1)

    def test_non_int_bound_rejected(self) -> None:
        for bad in (1.5, "2", True):
            with self.assertRaises(TypeError):
                levenshtein_distance("a", "b", max_distance=bad)  # type: ignore[arg-type]

    def test_bound_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            levenshtein_distance("a", "b", 1)  # type: ignore[misc]


class TestLevenshteinSimilarity(unittest.TestCase):
    def test_identical_is_one(self) -> None:
        self.assertEqual(levenshtein_similarity("repo", "repo"), 1.0)
        self.assertEqual(levenshtein_similarity("", ""), 1.0)

    def test_completely_different_is_zero(self) -> None:
        self.assertEqual(levenshtein_similarity("abc", "xyz"), 0.0)
        self.assertEqual(levenshtein_similarity("", "abc"), 0.0)

    def test_partial_similarity(self) -> None:
        self.assertAlmostEqual(levenshtein_similarity("kitten", "sitting"), 1 - 3 / 7)
        self.assertAlmostEqual(levenshtein_similarity("cat", "cut"), 2 / 3)

    def test_symmetric_and_in_range(self) -> None:
        for a, b in random_pairs(100):
            score = levenshtein_similarity(a, b)
            self.assertEqual(score, levenshtein_similarity(b, a))
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_deterministic(self) -> None:
        first = [levenshtein_similarity(a, b) for a, b in random_pairs(50)]
        second = [levenshtein_similarity(a, b) for a, b in random_pairs(50)]
        self.assertEqual(first, second)


class TestInvalidInput(unittest.TestCase):
    def test_distance_rejects_non_strings(self) -> None:
        for bad in (None, 1, b"abc", ["a"]):
            with self.assertRaises(TypeError):
                levenshtein_distance(bad, "abc")  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                levenshtein_distance("abc", bad)  # type: ignore[arg-type]

    def test_similarity_rejects_non_strings(self) -> None:
        for bad in (None, 1, b"abc", ("a",)):
            with self.assertRaises(TypeError):
                levenshtein_similarity(bad, "abc")  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                levenshtein_similarity("abc", bad)  # type: ignore[arg-type]

    def test_error_message_names_argument(self) -> None:
        with self.assertRaisesRegex(TypeError, "target must be a str"):
            levenshtein_distance("abc", 3)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
