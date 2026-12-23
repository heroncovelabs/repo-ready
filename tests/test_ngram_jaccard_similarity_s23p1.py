import unittest

from repo_ready.ngram_jaccard_similarity_s23p1 import (
    char_ngrams,
    jaccard,
    jaccard_similarity,
    normalize_text,
    token_ngrams,
    tokenize,
)


class TestNormalizeText(unittest.TestCase):
    def test_casefold_and_whitespace(self) -> None:
        self.assertEqual(normalize_text("  Hello \t\n World  "), "hello world")

    def test_nfkc_folding(self) -> None:
        self.assertEqual(normalize_text("\uff28\uff25\uff2c\uff2c\uff2f"), "hello")

    def test_empty_and_blank(self) -> None:
        self.assertEqual(normalize_text(""), "")
        self.assertEqual(normalize_text(" \t\n "), "")

    def test_rejects_non_string(self) -> None:
        for bad in (None, 3, b"bytes", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_text(bad)  # type: ignore[arg-type]


class TestTokenize(unittest.TestCase):
    def test_word_tokens(self) -> None:
        self.assertEqual(tokenize("The quick, brown fox!"), ["the", "quick", "brown", "fox"])

    def test_no_tokens(self) -> None:
        self.assertEqual(tokenize("!!! ... "), [])
        self.assertEqual(tokenize(""), [])


class TestCharNgrams(unittest.TestCase):
    def test_trigrams_of_word(self) -> None:
        self.assertEqual(char_ngrams("abcd", 2), frozenset({"ab", "bc", "cd"}))

    def test_repeated_grams_collapse(self) -> None:
        self.assertEqual(char_ngrams("aaaa", 2), frozenset({"aa"}))

    def test_whitespace_is_normalized_before_grams(self) -> None:
        self.assertEqual(char_ngrams("a   b", 2), char_ngrams("a b", 2))
        self.assertEqual(char_ngrams("A B", 2), frozenset({"a ", " b"}))

    def test_length_equal_to_n(self) -> None:
        self.assertEqual(char_ngrams("abc", 3), frozenset({"abc"}))

    def test_text_shorter_than_n_is_empty(self) -> None:
        self.assertEqual(char_ngrams("ab", 3), frozenset())
        self.assertEqual(char_ngrams("", 1), frozenset())

    def test_n_of_one_gives_characters(self) -> None:
        self.assertEqual(char_ngrams("aba", 1), frozenset({"a", "b"}))

    def test_invalid_n(self) -> None:
        for bad in (0, -1, True, 2.0, "3"):
            with self.subTest(n=bad), self.assertRaises(ValueError):
                char_ngrams("abc", bad)  # type: ignore[arg-type]

    def test_invalid_text(self) -> None:
        with self.assertRaises(ValueError):
            char_ngrams(42, 2)  # type: ignore[arg-type]


class TestTokenNgrams(unittest.TestCase):
    def test_bigrams(self) -> None:
        self.assertEqual(
            token_ngrams("the quick brown fox", 2),
            frozenset({("the", "quick"), ("quick", "brown"), ("brown", "fox")}),
        )

    def test_unigrams(self) -> None:
        self.assertEqual(token_ngrams("A a b", 1), frozenset({("a",), ("b",)}))

    def test_fewer_tokens_than_n_is_empty(self) -> None:
        self.assertEqual(token_ngrams("only", 2), frozenset())
        self.assertEqual(token_ngrams("", 1), frozenset())

    def test_punctuation_is_not_a_token(self) -> None:
        self.assertEqual(token_ngrams("a, b; c", 2), token_ngrams("a b c", 2))

    def test_invalid_n(self) -> None:
        for bad in (0, -2, False, 1.5):
            with self.subTest(n=bad), self.assertRaises(ValueError):
                token_ngrams("a b", bad)  # type: ignore[arg-type]

    def test_invalid_text(self) -> None:
        with self.assertRaises(ValueError):
            token_ngrams(None, 1)  # type: ignore[arg-type]


class TestJaccard(unittest.TestCase):
    def test_partial_overlap(self) -> None:
        self.assertEqual(jaccard({1, 2, 3}, {2, 3, 4}), 2 / 4)

    def test_identical_sets(self) -> None:
        self.assertEqual(jaccard({"a"}, {"a"}), 1.0)

    def test_disjoint_sets(self) -> None:
        self.assertEqual(jaccard({"a"}, {"b"}), 0.0)

    def test_both_empty_is_one(self) -> None:
        self.assertEqual(jaccard(set(), frozenset()), 1.0)

    def test_one_empty_is_zero(self) -> None:
        self.assertEqual(jaccard(set(), {"x"}), 0.0)
        self.assertEqual(jaccard({"x"}, frozenset()), 0.0)

    def test_rejects_non_sets(self) -> None:
        with self.assertRaises(ValueError):
            jaccard(["a"], {"a"})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            jaccard({"a"}, "a")  # type: ignore[arg-type]

    def test_symmetric(self) -> None:
        a, b = {"x", "y", "z"}, {"y"}
        self.assertEqual(jaccard(a, b), jaccard(b, a))


class TestJaccardSimilarity(unittest.TestCase):
    def test_char_similarity_by_hand(self) -> None:
        # "night" -> ni, ig, gh, ht ; "nacht" -> na, ac, ch, ht
        # intersection {ht} = 1, union = 7
        self.assertEqual(jaccard_similarity("night", "nacht", n=2), 1 / 7)

    def test_default_is_char_trigrams(self) -> None:
        self.assertEqual(jaccard_similarity("abcd", "abcd"), 1.0)
        # abc, bcd vs abc, bce : inter 1, union 3
        self.assertEqual(jaccard_similarity("abcd", "abce"), 1 / 3)

    def test_token_similarity_by_hand(self) -> None:
        # bigrams A: (the,quick),(quick,brown),(brown,fox)
        # bigrams B: (the,quick),(quick,red),(red,fox)
        self.assertEqual(
            jaccard_similarity("The quick brown fox", "the quick red fox", kind="token", n=2),
            1 / 5,
        )

    def test_normalization_makes_texts_equal(self) -> None:
        self.assertEqual(
            jaccard_similarity("  HELLO   World ", "hello world", kind="token", n=1),
            1.0,
        )

    def test_disjoint_texts_score_zero(self) -> None:
        self.assertEqual(jaccard_similarity("aaa", "bbb"), 0.0)

    def test_both_too_short_scores_one(self) -> None:
        self.assertEqual(jaccard_similarity("a", "b", n=3), 1.0)

    def test_one_too_short_scores_zero(self) -> None:
        self.assertEqual(jaccard_similarity("ab", "abcd", n=3), 0.0)

    def test_deterministic_and_symmetric(self) -> None:
        first = jaccard_similarity("repo ready tool", "ready repo tools", kind="token", n=1)
        second = jaccard_similarity("ready repo tools", "repo ready tool", kind="token", n=1)
        self.assertEqual(first, second)
        self.assertEqual(first, 2 / 4)

    def test_unknown_kind_raises(self) -> None:
        with self.assertRaises(ValueError):
            jaccard_similarity("a", "b", kind="word")

    def test_invalid_n_raises(self) -> None:
        with self.assertRaises(ValueError):
            jaccard_similarity("abc", "abc", n=0)

    def test_invalid_text_raises(self) -> None:
        with self.assertRaises(ValueError):
            jaccard_similarity("abc", None)  # type: ignore[arg-type]

    def test_kind_and_n_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            jaccard_similarity("a", "b", "char")  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
