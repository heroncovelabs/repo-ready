import unittest

from repo_ready.ngram_jaccard_similarity_n23p1 import (
    char_ngrams,
    jaccard,
    normalize_text,
    text_jaccard,
    token_ngrams,
)


class TestNormalizeText(unittest.TestCase):
    def test_casefolds_and_collapses_whitespace(self) -> None:
        self.assertEqual(normalize_text("  Hello\t\tWORLD \n"), "hello world")

    def test_nfkc_ligature_and_casefold_eszett(self) -> None:
        self.assertEqual(normalize_text("\ufb01le"), "file")
        self.assertEqual(normalize_text("Stra\u00dfe"), "strasse")

    def test_empty_and_blank(self) -> None:
        self.assertEqual(normalize_text(""), "")
        self.assertEqual(normalize_text(" \t\n "), "")

    def test_rejects_non_string(self) -> None:
        for bad in (None, 3, b"bytes", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_text(bad)  # type: ignore[arg-type]


class TestCharNgrams(unittest.TestCase):
    def test_bigrams(self) -> None:
        self.assertEqual(char_ngrams("abcd", 2), frozenset({"ab", "bc", "cd"}))

    def test_repeated_grams_collapse_to_set(self) -> None:
        self.assertEqual(char_ngrams("aaaa", 2), frozenset({"aa"}))

    def test_normalization_applies_before_grams(self) -> None:
        self.assertEqual(char_ngrams("A  B", 2), frozenset({"a ", " b"}))

    def test_text_exactly_n_long(self) -> None:
        self.assertEqual(char_ngrams("abc", 3), frozenset({"abc"}))

    def test_text_shorter_than_n_is_empty(self) -> None:
        self.assertEqual(char_ngrams("ab", 3), frozenset())
        self.assertEqual(char_ngrams("", 1), frozenset())

    def test_unigrams_are_characters(self) -> None:
        self.assertEqual(char_ngrams("aba", 1), frozenset({"a", "b"}))

    def test_invalid_n_raises(self) -> None:
        for bad in (0, -1, True, 2.0, "3", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                char_ngrams("abc", bad)  # type: ignore[arg-type]

    def test_invalid_text_raises(self) -> None:
        with self.assertRaises(ValueError):
            char_ngrams(None, 2)  # type: ignore[arg-type]


class TestTokenNgrams(unittest.TestCase):
    def test_bigrams_of_tokens(self) -> None:
        self.assertEqual(
            token_ngrams("The quick brown fox", 2),
            frozenset({("the", "quick"), ("quick", "brown"), ("brown", "fox")}),
        )

    def test_unigrams_are_unique_tokens(self) -> None:
        self.assertEqual(token_ngrams("a b a", 1), frozenset({("a",), ("b",)}))

    def test_fewer_tokens_than_n_is_empty(self) -> None:
        self.assertEqual(token_ngrams("one", 2), frozenset())
        self.assertEqual(token_ngrams("   ", 1), frozenset())

    def test_punctuation_is_part_of_token(self) -> None:
        self.assertEqual(token_ngrams("hi, there", 1), frozenset({("hi,",), ("there",)}))

    def test_invalid_n_raises(self) -> None:
        for bad in (0, -2, False, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                token_ngrams("a b", bad)  # type: ignore[arg-type]


class TestJaccard(unittest.TestCase):
    def test_partial_overlap(self) -> None:
        self.assertEqual(jaccard({1, 2, 3}, {2, 3, 4}), 0.5)

    def test_identical_sets(self) -> None:
        self.assertEqual(jaccard({"a"}, frozenset({"a"})), 1.0)

    def test_disjoint_sets(self) -> None:
        self.assertEqual(jaccard({"a"}, {"b"}), 0.0)

    def test_empty_against_non_empty(self) -> None:
        self.assertEqual(jaccard(set(), {"x"}), 0.0)
        self.assertEqual(jaccard({"x"}, frozenset()), 0.0)

    def test_both_empty_is_one(self) -> None:
        self.assertEqual(jaccard(set(), frozenset()), 1.0)

    def test_symmetric(self) -> None:
        a, b = {1, 2, 3, 4}, {3, 4, 5}
        self.assertEqual(jaccard(a, b), jaccard(b, a))
        self.assertAlmostEqual(jaccard(a, b), 2 / 5)

    def test_rejects_non_sets(self) -> None:
        with self.assertRaises(ValueError):
            jaccard(["a"], {"a"})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            jaccard({"a"}, "a")  # type: ignore[arg-type]


class TestTextJaccard(unittest.TestCase):
    def test_identical_texts_score_one(self) -> None:
        self.assertEqual(text_jaccard("Hello World", "hello   world"), 1.0)

    def test_char_default_trigrams(self) -> None:
        # "abcde" -> {abc, bcd, cde}; "abcdf" -> {abc, bcd, cdf}
        self.assertAlmostEqual(text_jaccard("abcde", "abcdf"), 2 / 4)

    def test_char_bigrams_exact(self) -> None:
        # {ab, bc, cd} vs {ab, bc, ce}: intersection 2, union 4
        self.assertEqual(text_jaccard("abcd", "abce", mode="char", n=2), 0.5)

    def test_token_unigrams_exact(self) -> None:
        self.assertEqual(text_jaccard("a b c", "a b d", mode="token", n=1), 0.5)

    def test_token_bigrams_exact(self) -> None:
        # {(a,b),(b,c)} vs {(a,b),(b,d)}: intersection 1, union 3
        self.assertAlmostEqual(text_jaccard("a b c", "a b d", mode="token", n=2), 1 / 3)

    def test_disjoint_texts_score_zero(self) -> None:
        self.assertEqual(text_jaccard("xyz", "abc", n=2), 0.0)

    def test_both_texts_shorter_than_n_score_one(self) -> None:
        self.assertEqual(text_jaccard("a", "b", n=3), 1.0)

    def test_one_text_shorter_than_n_scores_zero(self) -> None:
        self.assertEqual(text_jaccard("ab", "abcdef", n=3), 0.0)

    def test_symmetric_and_deterministic(self) -> None:
        left, right = "the cat sat on the mat", "the cat lay on a mat"
        first = text_jaccard(left, right, mode="token", n=2)
        self.assertEqual(first, text_jaccard(right, left, mode="token", n=2))
        self.assertEqual(first, text_jaccard(left, right, mode="token", n=2))

    def test_unknown_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            text_jaccard("a", "a", mode="word")

    def test_invalid_n_and_text_raise(self) -> None:
        with self.assertRaises(ValueError):
            text_jaccard("abc", "abc", n=0)
        with self.assertRaises(ValueError):
            text_jaccard("abc", None, n=2)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
