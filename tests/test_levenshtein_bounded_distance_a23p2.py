import unittest

from repo_ready.levenshtein_bounded_distance_a23p2 import (
    levenshtein_distance,
    similarity_score,
)


class TestLevenshteinDistance(unittest.TestCase):
    def test_classic_examples(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting"), 3)
        self.assertEqual(levenshtein_distance("flaw", "lawn"), 2)
        self.assertEqual(levenshtein_distance("ab", "ba"), 2)
        self.assertEqual(levenshtein_distance("sunday", "saturday"), 3)

    def test_empty_strings(self) -> None:
        self.assertEqual(levenshtein_distance("", ""), 0)
        self.assertEqual(levenshtein_distance("", "abc"), 3)
        self.assertEqual(levenshtein_distance("abc", ""), 3)

    def test_identical_and_single_char(self) -> None:
        self.assertEqual(levenshtein_distance("same", "same"), 0)
        self.assertEqual(levenshtein_distance("a", "b"), 1)
        self.assertEqual(levenshtein_distance("a", "a"), 0)

    def test_symmetry(self) -> None:
        pairs = [("kitten", "sitting"), ("", "xyz"), ("abcd", "bd"), ("héllo", "hello")]
        for left, right in pairs:
            with self.subTest(left=left, right=right):
                self.assertEqual(
                    levenshtein_distance(left, right),
                    levenshtein_distance(right, left),
                )

    def test_unicode_counts_code_points(self) -> None:
        self.assertEqual(levenshtein_distance("héllo", "hello"), 1)
        self.assertEqual(levenshtein_distance("日本", "日本語"), 1)

    def test_max_distance_exact_when_within_limit(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=3), 3)
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=10), 3)
        self.assertEqual(levenshtein_distance("same", "same", max_distance=0), 0)
        self.assertEqual(levenshtein_distance("a", "b", max_distance=1), 1)

    def test_max_distance_cutoff_returns_limit_plus_one(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=2), 3)
        self.assertEqual(levenshtein_distance("abcd", "wxyz", max_distance=2), 3)
        self.assertEqual(levenshtein_distance("a", "b", max_distance=0), 1)

    def test_max_distance_length_gap_cutoff(self) -> None:
        self.assertEqual(levenshtein_distance("abcdef", "", max_distance=2), 3)
        self.assertEqual(levenshtein_distance("", "abcdef", max_distance=5), 6)
        self.assertEqual(levenshtein_distance("", "abc", max_distance=3), 3)
        self.assertEqual(levenshtein_distance("ab", "abcd", max_distance=1), 2)

    def test_max_distance_zero(self) -> None:
        self.assertEqual(levenshtein_distance("", "", max_distance=0), 0)
        self.assertEqual(levenshtein_distance("x", "", max_distance=0), 1)
        self.assertEqual(levenshtein_distance("ab", "ac", max_distance=0), 1)

    def test_max_distance_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            levenshtein_distance("a", "b", 1)  # type: ignore[misc]

    def test_non_string_arguments_raise(self) -> None:
        for left, right in ((None, "a"), ("a", 1), (b"ab", "ab")):
            with self.subTest(left=left, right=right), self.assertRaises(TypeError):
                levenshtein_distance(left, right)  # type: ignore[arg-type]

    def test_invalid_max_distance_raises(self) -> None:
        with self.assertRaises(ValueError):
            levenshtein_distance("a", "b", max_distance=-1)
        for bad in ("2", 1.5, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                levenshtein_distance("a", "b", max_distance=bad)  # type: ignore[arg-type]


class TestSimilarityScore(unittest.TestCase):
    def test_identical_is_one(self) -> None:
        self.assertEqual(similarity_score("abc", "abc"), 1.0)
        self.assertEqual(similarity_score("", ""), 1.0)

    def test_disjoint_is_zero(self) -> None:
        self.assertEqual(similarity_score("abc", "xyz"), 0.0)
        self.assertEqual(similarity_score("a", ""), 0.0)
        self.assertEqual(similarity_score("", "a"), 0.0)

    def test_normalised_by_longest_length(self) -> None:
        self.assertAlmostEqual(similarity_score("kitten", "sitting"), 1 - 3 / 7)
        self.assertAlmostEqual(similarity_score("flaw", "lawn"), 0.5)
        self.assertAlmostEqual(similarity_score("abcd", "abce"), 0.75)

    def test_score_is_symmetric_and_bounded(self) -> None:
        pairs = [("kitten", "sitting"), ("", "xy"), ("abc", "a"), ("same", "same")]
        for left, right in pairs:
            with self.subTest(left=left, right=right):
                score = similarity_score(left, right)
                self.assertEqual(score, similarity_score(right, left))
                self.assertGreaterEqual(score, 0.0)
                self.assertLessEqual(score, 1.0)

    def test_non_string_arguments_raise(self) -> None:
        with self.assertRaises(TypeError):
            similarity_score("a", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            similarity_score(1, "a")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
