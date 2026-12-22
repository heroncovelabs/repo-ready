import unittest

from repo_ready.ngram_jaccard_similarity import (
    char_ngrams,
    jaccard,
    jaccard_similarity,
    normalize_text,
    token_ngrams,
    tokenize,
)


class TestNormalizeText(unittest.TestCase):
    def test_casefolds_and_collapses_whitespace(self) -> None:
        self.assertEqual(normalize_text("  Hello \t\n WORLD  "), "hello world")

    def test_applies_nfkc(self) -> None:
        # Fullwidth "ＡＢＣ" folds to "abc" under NFKC + casefold.
        self.assertEqual(normalize_text("ＡＢＣ"), "abc")

    def test_casefold_handles_sharp_s(self) -> None:
        self.assertEqual(normalize_text("Straße"), "strasse")

    def test_empty_and_whitespace_only(self) -> None:
        self.assertEqual(normalize_text(""), "")
        self.assertEqual(normalize_text(" \t\n "), "")

    def test_idempotent(self) -> None:
        once = normalize_text("  A  b\tC ")
        self.assertEqual(normalize_text(once), once)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            normalize_text(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            normalize_text(b"bytes")  # type: ignore[arg-type]


class TestTokenize(unittest.TestCase):
    def test_splits_on_non_word_characters(self) -> None:
        self.assertEqual(tokenize("Hello, world! foo-bar"), ("hello", "world", "foo", "bar"))

    def test_empty_text_has_no_tokens(self) -> None:
        self.assertEqual(tokenize(""), ())
        self.assertEqual(tokenize("!!! ??"), ())

    def test_unicode_word_characters_kept(self) -> None:
        self.assertEqual(tokenize("café naïve"), ("café", "naïve"))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            tokenize(42)  # type: ignore[arg-type]


class TestCharNgrams(unittest.TestCase):
    def test_trigrams_of_simple_word(self) -> None:
        self.assertEqual(char_ngrams("abcd", 3), frozenset({"abc", "bcd"}))

    def test_unigrams_are_distinct_characters(self) -> None:
        self.assertEqual(char_ngrams("aab", 1), frozenset({"a", "b"}))

    def test_repeated_ngrams_collapse_to_set(self) -> None:
        self.assertEqual(char_ngrams("aaaa", 2), frozenset({"aa"}))

    def test_text_is_normalized_before_extraction(self) -> None:
        self.assertEqual(char_ngrams("AB   C", 2), char_ngrams("ab c", 2))
        self.assertIn("b c", char_ngrams("AB   C", 3))

    def test_text_shorter_than_n_yields_empty(self) -> None:
        self.assertEqual(char_ngrams("ab", 3), frozenset())

    def test_text_exactly_n_yields_single_ngram(self) -> None:
        self.assertEqual(char_ngrams("abc", 3), frozenset({"abc"}))

    def test_empty_text_yields_empty(self) -> None:
        self.assertEqual(char_ngrams("", 1), frozenset())

    def test_is_frozenset(self) -> None:
        self.assertIsInstance(char_ngrams("abc", 2), frozenset)

    def test_rejects_zero_and_negative_n(self) -> None:
        with self.assertRaises(ValueError):
            char_ngrams("abc", 0)
        with self.assertRaises(ValueError):
            char_ngrams("abc", -2)

    def test_rejects_non_int_n(self) -> None:
        with self.assertRaises(TypeError):
            char_ngrams("abc", 2.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            char_ngrams("abc", "2")  # type: ignore[arg-type]

    def test_rejects_bool_n(self) -> None:
        with self.assertRaises(TypeError):
            char_ngrams("abc", True)  # type: ignore[arg-type]

    def test_rejects_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            char_ngrams(123, 2)  # type: ignore[arg-type]


class TestTokenNgrams(unittest.TestCase):
    def test_bigrams_of_tokens(self) -> None:
        self.assertEqual(
            token_ngrams("the quick brown fox", 2),
            frozenset({("the", "quick"), ("quick", "brown"), ("brown", "fox")}),
        )

    def test_unigrams_are_tokens(self) -> None:
        self.assertEqual(token_ngrams("a b a", 1), frozenset({("a",), ("b",)}))

    def test_punctuation_is_ignored(self) -> None:
        self.assertEqual(token_ngrams("Hello, WORLD!", 2), frozenset({("hello", "world")}))

    def test_too_few_tokens_yields_empty(self) -> None:
        self.assertEqual(token_ngrams("single", 2), frozenset())

    def test_empty_text_yields_empty(self) -> None:
        self.assertEqual(token_ngrams("   ", 1), frozenset())

    def test_token_ngrams_do_not_cross_character_boundaries(self) -> None:
        # "ab cd" has tokens ("ab", "cd"); the character bigram "b c" must not
        # appear as a token bigram.
        self.assertEqual(token_ngrams("ab cd", 2), frozenset({("ab", "cd")}))

    def test_rejects_invalid_n(self) -> None:
        with self.assertRaises(ValueError):
            token_ngrams("a b", 0)
        with self.assertRaises(TypeError):
            token_ngrams("a b", 1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            token_ngrams("a b", False)  # type: ignore[arg-type]

    def test_rejects_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            token_ngrams(None, 1)  # type: ignore[arg-type]


class TestJaccard(unittest.TestCase):
    def test_identical_sets_score_one(self) -> None:
        self.assertEqual(jaccard({"a", "b"}, frozenset({"a", "b"})), 1.0)

    def test_disjoint_sets_score_zero(self) -> None:
        self.assertEqual(jaccard({"a"}, {"b"}), 0.0)

    def test_partial_overlap(self) -> None:
        # |{b}| / |{a, b, c}| = 1/3
        self.assertAlmostEqual(jaccard({"a", "b"}, {"b", "c"}), 1 / 3)

    def test_both_empty_is_zero(self) -> None:
        self.assertEqual(jaccard(set(), set()), 0.0)
        self.assertEqual(jaccard(frozenset(), frozenset()), 0.0)

    def test_one_empty_is_zero(self) -> None:
        self.assertEqual(jaccard(set(), {"a"}), 0.0)
        self.assertEqual(jaccard({"a"}, set()), 0.0)

    def test_symmetric(self) -> None:
        a, b = {1, 2, 3, 4}, {3, 4, 5}
        self.assertEqual(jaccard(a, b), jaccard(b, a))

    def test_accepts_mixed_set_and_frozenset(self) -> None:
        self.assertEqual(jaccard({"a", "b"}, frozenset({"a"})), 0.5)

    def test_rejects_non_set_inputs(self) -> None:
        with self.assertRaises(TypeError):
            jaccard(["a"], {"a"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            jaccard({"a"}, ("a",))  # type: ignore[arg-type]

    def test_result_is_float(self) -> None:
        self.assertIsInstance(jaccard({"a"}, {"a"}), float)


class TestJaccardSimilarity(unittest.TestCase):
    def test_identical_texts_score_one_in_both_modes(self) -> None:
        text = "the quick brown fox jumps"
        self.assertEqual(jaccard_similarity(text, text), 1.0)
        self.assertEqual(jaccard_similarity(text, text, mode="token", n=2), 1.0)

    def test_normalization_makes_case_and_spacing_irrelevant(self) -> None:
        self.assertEqual(jaccard_similarity("Hello  World", "hello world"), 1.0)
        self.assertEqual(
            jaccard_similarity("Hello, World!", "hello world", mode="token", n=1), 1.0
        )

    def test_char_mode_matches_manual_computation(self) -> None:
        a = "night"
        b = "nacht"
        expected = jaccard(char_ngrams(a, 2), char_ngrams(b, 2))
        self.assertEqual(jaccard_similarity(a, b, n=2), expected)
        # bigrams: {ni, ig, gh, ht} vs {na, ac, ch, ht} -> 1 shared / 7 total
        self.assertAlmostEqual(expected, 1 / 7)

    def test_token_mode_matches_manual_computation(self) -> None:
        a = "the cat sat on the mat"
        b = "the cat sat on a mat"
        expected = jaccard(token_ngrams(a, 2), token_ngrams(b, 2))
        self.assertEqual(jaccard_similarity(a, b, mode="token", n=2), expected)

    def test_default_mode_is_char_trigrams(self) -> None:
        a, b = "similarity", "similar"
        self.assertEqual(
            jaccard_similarity(a, b),
            jaccard_similarity(a, b, mode="char", n=3),
        )

    def test_completely_different_texts_score_zero(self) -> None:
        self.assertEqual(jaccard_similarity("aaaa", "bbbb"), 0.0)
        self.assertEqual(jaccard_similarity("alpha", "beta", mode="token", n=1), 0.0)

    def test_both_empty_scores_zero(self) -> None:
        self.assertEqual(jaccard_similarity("", ""), 0.0)
        self.assertEqual(jaccard_similarity("!!", "??", mode="token"), 0.0)

    def test_texts_shorter_than_n_score_zero(self) -> None:
        self.assertEqual(jaccard_similarity("ab", "ab", n=3), 0.0)

    def test_symmetric(self) -> None:
        a, b = "reproducible builds matter", "reproducible builds"
        self.assertEqual(jaccard_similarity(a, b), jaccard_similarity(b, a))

    def test_is_deterministic(self) -> None:
        a, b = "deterministic output", "deterministic outputs"
        results = {jaccard_similarity(a, b, n=2) for _ in range(20)}
        self.assertEqual(len(results), 1)

    def test_score_within_unit_interval(self) -> None:
        score = jaccard_similarity("abcdefg", "abcxyz")
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_rejects_unknown_mode(self) -> None:
        with self.assertRaises(ValueError):
            jaccard_similarity("a", "b", mode="word")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            jaccard_similarity("a", "b", mode=None)  # type: ignore[arg-type]

    def test_rejects_invalid_n(self) -> None:
        with self.assertRaises(ValueError):
            jaccard_similarity("a", "b", n=0)
        with self.assertRaises(TypeError):
            jaccard_similarity("a", "b", n=2.0)  # type: ignore[arg-type]

    def test_rejects_non_string_texts(self) -> None:
        with self.assertRaises(TypeError):
            jaccard_similarity(None, "b")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            jaccard_similarity("a", 1)  # type: ignore[arg-type]

    def test_n_is_keyword_only_for_mode_and_n(self) -> None:
        with self.assertRaises(TypeError):
            jaccard_similarity("a", "b", "char")  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
