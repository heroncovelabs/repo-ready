import itertools
import unittest

from repo_ready.levenshtein_bounded_distance_a23p1 import (
    levenshtein_distance,
    normalized_similarity,
)


def reference_distance(a: str, b: str) -> int:
    """Plain recursive definition used as an independent oracle."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    if a[0] == b[0]:
        return reference_distance(a[1:], b[1:])
    return 1 + min(
        reference_distance(a[1:], b),
        reference_distance(a, b[1:]),
        reference_distance(a[1:], b[1:]),
    )


class TestExactDistance(unittest.TestCase):
    def test_classic_examples(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting"), 3)
        self.assertEqual(levenshtein_distance("flaw", "lawn"), 2)
        self.assertEqual(levenshtein_distance("intention", "execution"), 5)
        self.assertEqual(levenshtein_distance("saturday", "sunday"), 3)

    def test_identical_strings_are_zero(self) -> None:
        self.assertEqual(levenshtein_distance("repo", "repo"), 0)
        self.assertEqual(levenshtein_distance("", ""), 0)

    def test_empty_against_non_empty_is_length(self) -> None:
        self.assertEqual(levenshtein_distance("", "abc"), 3)
        self.assertEqual(levenshtein_distance("abc", ""), 3)

    def test_single_operations(self) -> None:
        self.assertEqual(levenshtein_distance("cat", "cats"), 1)  # insertion
        self.assertEqual(levenshtein_distance("cats", "cat"), 1)  # deletion
        self.assertEqual(levenshtein_distance("cat", "cut"), 1)  # substitution

    def test_is_symmetric(self) -> None:
        pairs = [("kitten", "sitting"), ("", "xyz"), ("abcdef", "azced"), ("ab", "ba")]
        for a, b in pairs:
            with self.subTest(a=a, b=b):
                self.assertEqual(levenshtein_distance(a, b), levenshtein_distance(b, a))

    def test_case_and_whitespace_are_significant(self) -> None:
        self.assertEqual(levenshtein_distance("Abc", "abc"), 1)
        self.assertEqual(levenshtein_distance("a b", "ab"), 1)

    def test_unicode_compares_by_code_point(self) -> None:
        self.assertEqual(levenshtein_distance("café", "cafe"), 1)
        self.assertEqual(levenshtein_distance("日本語", "日本"), 1)
        self.assertEqual(levenshtein_distance("🙂🙂", "🙂"), 1)

    def test_matches_reference_on_exhaustive_small_inputs(self) -> None:
        strings = [
            "".join(chars)
            for length in range(4)
            for chars in itertools.product("abc", repeat=length)
        ]
        for a in strings:
            for b in strings:
                with self.subTest(a=a, b=b):
                    self.assertEqual(levenshtein_distance(a, b), reference_distance(a, b))

    def test_is_deterministic(self) -> None:
        first = [levenshtein_distance("sunday", "saturday") for _ in range(3)]
        self.assertEqual(first, [3, 3, 3])


class TestBoundedCutoff(unittest.TestCase):
    def test_distance_within_bound_is_exact(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=3), 3)
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=10), 3)
        self.assertEqual(levenshtein_distance("same", "same", max_distance=0), 0)

    def test_distance_over_bound_returns_bound_plus_one(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=2), 3)
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=0), 1)
        self.assertEqual(levenshtein_distance("abcdef", "uvwxyz", max_distance=1), 2)

    def test_length_difference_short_circuits(self) -> None:
        self.assertEqual(levenshtein_distance("a", "abcdefgh", max_distance=2), 3)
        self.assertEqual(levenshtein_distance("abcdefgh", "a", max_distance=2), 3)
        self.assertEqual(levenshtein_distance("", "abcd", max_distance=3), 4)

    def test_cutoff_is_inclusive(self) -> None:
        self.assertEqual(levenshtein_distance("abc", "abd", max_distance=1), 1)
        self.assertEqual(levenshtein_distance("abc", "xyz", max_distance=2), 3)
        self.assertEqual(levenshtein_distance("abc", "xyz", max_distance=3), 3)

    def test_zero_bound_only_accepts_equal_strings(self) -> None:
        self.assertEqual(levenshtein_distance("", "", max_distance=0), 0)
        self.assertEqual(levenshtein_distance("a", "", max_distance=0), 1)
        self.assertEqual(levenshtein_distance("ab", "ac", max_distance=0), 1)

    def test_bounded_result_agrees_with_exact_result(self) -> None:
        strings = [
            "".join(chars)
            for length in range(5)
            for chars in itertools.product("ab", repeat=length)
        ]
        for a in strings:
            for b in strings:
                exact = levenshtein_distance(a, b)
                for bound in range(4):
                    with self.subTest(a=a, b=b, bound=bound):
                        bounded = levenshtein_distance(a, b, max_distance=bound)
                        if exact <= bound:
                            self.assertEqual(bounded, exact)
                        else:
                            self.assertEqual(bounded, bound + 1)

    def test_large_bound_with_long_inputs(self) -> None:
        a = "x" * 300
        b = "y" * 300
        self.assertEqual(levenshtein_distance(a, b, max_distance=5), 6)
        self.assertEqual(levenshtein_distance(a, b, max_distance=300), 300)
        self.assertEqual(levenshtein_distance(a, b), 300)


class TestInvalidInput(unittest.TestCase):
    def test_non_string_operands_raise_type_error(self) -> None:
        bad_values = [None, 3, b"abc", ["a"], 1.5]
        for bad in bad_values:
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    levenshtein_distance(bad, "abc")
                with self.assertRaises(TypeError):
                    levenshtein_distance("abc", bad)
                with self.assertRaises(TypeError):
                    normalized_similarity(bad, "abc")
                with self.assertRaises(TypeError):
                    normalized_similarity("abc", bad)

    def test_non_int_max_distance_raises_type_error(self) -> None:
        for bad in (True, False, 1.0, "3", b"3"):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    levenshtein_distance("a", "b", max_distance=bad)

    def test_negative_max_distance_raises_value_error(self) -> None:
        for bad in (-1, -100):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    levenshtein_distance("a", "b", max_distance=bad)

    def test_none_max_distance_means_unbounded(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting", max_distance=None), 3)

    def test_max_distance_must_be_keyword(self) -> None:
        with self.assertRaises(TypeError):
            levenshtein_distance("a", "b", 1)  # type: ignore[misc]


class TestNormalizedSimilarity(unittest.TestCase):
    def test_identical_strings_score_one(self) -> None:
        self.assertEqual(normalized_similarity("repo", "repo"), 1.0)
        self.assertEqual(normalized_similarity("", ""), 1.0)

    def test_disjoint_strings_score_zero(self) -> None:
        self.assertEqual(normalized_similarity("abc", "xyz"), 0.0)
        self.assertEqual(normalized_similarity("", "abc"), 0.0)
        self.assertEqual(normalized_similarity("abc", ""), 0.0)

    def test_partial_similarity_uses_longest_length(self) -> None:
        self.assertAlmostEqual(normalized_similarity("kitten", "sitting"), 1 - 3 / 7)
        self.assertAlmostEqual(normalized_similarity("flaw", "lawn"), 1 - 2 / 4)
        self.assertAlmostEqual(normalized_similarity("abc", "abcd"), 1 - 1 / 4)

    def test_returns_float_in_unit_interval(self) -> None:
        strings = ["", "a", "ab", "ba", "abc", "cba", "aaaa"]
        for a in strings:
            for b in strings:
                with self.subTest(a=a, b=b):
                    score = normalized_similarity(a, b)
                    self.assertIsInstance(score, float)
                    self.assertGreaterEqual(score, 0.0)
                    self.assertLessEqual(score, 1.0)

    def test_is_symmetric(self) -> None:
        self.assertEqual(
            normalized_similarity("saturday", "sunday"),
            normalized_similarity("sunday", "saturday"),
        )


if __name__ == "__main__":
    unittest.main()
