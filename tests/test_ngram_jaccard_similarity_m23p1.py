import unittest

from repo_ready.ngram_jaccard_similarity_m23p1 import (
    CHAR,
    TOKEN,
    char_ngrams,
    jaccard,
    jaccard_similarity,
    normalize_text,
    token_ngrams,
)


class TestNormalizeText(unittest.TestCase):
    def test_lowercases_via_casefold(self) -> None:
        self.assertEqual(normalize_text("Hello World"), "hello world")

    def test_casefold_expands_sharp_s(self) -> None:
        self.assertEqual(normalize_text("ß"), "ss")

    def test_nfkc_folds_ligature(self) -> None:
        self.assertEqual(normalize_text("\ufb01le"), "file")

    def test_nfkc_folds_fullwidth_letters(self) -> None:
        self.assertEqual(normalize_text("\uff37\uff2f\uff32\uff2c\uff24"), "world")

    def test_collapses_whitespace_runs_and_strips(self) -> None:
        self.assertEqual(normalize_text("  a \t\n b   c  "), "a b c")

    def test_unicode_whitespace_is_collapsed(self) -> None:
        self.assertEqual(normalize_text("a\u00a0\u2003b"), "a b")

    def test_empty_and_blank_inputs(self) -> None:
        self.assertEqual(normalize_text(""), "")
        self.assertEqual(normalize_text(" \t\n "), "")

    def test_idempotent(self) -> None:
        once = normalize_text("  Straße\tFOO ")
        self.assertEqual(normalize_text(once), once)

    def test_rejects_non_string(self) -> None:
        for bad in (None, 1, b"bytes", ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                normalize_text(bad)  # type: ignore[arg-type]


class TestCharNgrams(unittest.TestCase):
    def test_basic_bigrams(self) -> None:
        self.assertEqual(char_ngrams("abcd", 2), frozenset({"ab", "bc", "cd"}))

    def test_unigrams_are_distinct_characters(self) -> None:
        self.assertEqual(char_ngrams("aab", 1), frozenset({"a", "b"}))

    def test_duplicates_collapse_into_set(self) -> None:
        self.assertEqual(char_ngrams("aaaa", 2), frozenset({"aa"}))

    def test_text_exactly_length_n(self) -> None:
        self.assertEqual(char_ngrams("abc", 3), frozenset({"abc"}))

    def test_text_shorter_than_n_is_empty(self) -> None:
        self.assertEqual(char_ngrams("ab", 3), frozenset())

    def test_empty_text_is_empty(self) -> None:
        self.assertEqual(char_ngrams("", 1), frozenset())

    def test_uses_normalized_text(self) -> None:
        self.assertEqual(char_ngrams("  AB\tC ", 2), frozenset({"ab", "b ", " c"}))

    def test_internal_whitespace_counts_as_single_space(self) -> None:
        self.assertEqual(char_ngrams("a\t\tb", 3), frozenset({"a b"}))

    def test_returns_frozenset(self) -> None:
        self.assertIsInstance(char_ngrams("abc", 2), frozenset)

    def test_rejects_zero_negative_bool_and_non_int_n(self) -> None:
        for bad in (0, -1, True, False, 2.0, "2", None):
            with self.subTest(n=bad), self.assertRaises(ValueError):
                char_ngrams("abc", bad)  # type: ignore[arg-type]

    def test_rejects_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            char_ngrams(123, 2)  # type: ignore[arg-type]


class TestTokenNgrams(unittest.TestCase):
    def test_basic_bigrams(self) -> None:
        self.assertEqual(
            token_ngrams("the quick brown fox", 2),
            frozenset({("the", "quick"), ("quick", "brown"), ("brown", "fox")}),
        )

    def test_unigrams_are_tokens(self) -> None:
        self.assertEqual(token_ngrams("a b a", 1), frozenset({("a",), ("b",)}))

    def test_repeated_ngrams_collapse(self) -> None:
        self.assertEqual(token_ngrams("a a a", 2), frozenset({("a", "a")}))

    def test_order_matters(self) -> None:
        self.assertNotEqual(token_ngrams("x y", 2), token_ngrams("y x", 2))

    def test_fewer_tokens_than_n_is_empty(self) -> None:
        self.assertEqual(token_ngrams("one", 2), frozenset())

    def test_empty_text_is_empty(self) -> None:
        self.assertEqual(token_ngrams("   ", 1), frozenset())

    def test_uses_normalized_tokens(self) -> None:
        self.assertEqual(
            token_ngrams("Hello\u00a0WORLD", 2), frozenset({("hello", "world")})
        )

    def test_punctuation_stays_attached_to_token(self) -> None:
        self.assertEqual(token_ngrams("end.", 1), frozenset({("end.",)}))

    def test_returns_frozenset_of_tuples(self) -> None:
        result = token_ngrams("a b c", 2)
        self.assertIsInstance(result, frozenset)
        for gram in result:
            self.assertIsInstance(gram, tuple)

    def test_rejects_invalid_n(self) -> None:
        for bad in (0, -3, True, 1.5, "1"):
            with self.subTest(n=bad), self.assertRaises(ValueError):
                token_ngrams("a b c", bad)  # type: ignore[arg-type]

    def test_rejects_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            token_ngrams(["a"], 1)  # type: ignore[arg-type]


class TestJaccard(unittest.TestCase):
    def test_partial_overlap(self) -> None:
        self.assertEqual(jaccard({1, 2}, {2, 3}), 1 / 3)

    def test_identical_sets(self) -> None:
        self.assertEqual(jaccard({"a", "b"}, {"a", "b"}), 1.0)

    def test_disjoint_sets(self) -> None:
        self.assertEqual(jaccard({"a"}, {"b"}), 0.0)

    def test_subset(self) -> None:
        self.assertEqual(jaccard({1}, {1, 2, 3, 4}), 0.25)

    def test_both_empty_is_one(self) -> None:
        self.assertEqual(jaccard(set(), set()), 1.0)
        self.assertEqual(jaccard(frozenset(), frozenset()), 1.0)

    def test_one_empty_is_zero(self) -> None:
        self.assertEqual(jaccard({1, 2}, set()), 0.0)
        self.assertEqual(jaccard(set(), {1, 2}), 0.0)

    def test_symmetric(self) -> None:
        a = {"x", "y", "z"}
        b = {"y", "w"}
        self.assertEqual(jaccard(a, b), jaccard(b, a))

    def test_accepts_mixed_set_and_frozenset(self) -> None:
        self.assertEqual(jaccard({1, 2}, frozenset({2, 3})), 1 / 3)

    def test_does_not_mutate_inputs(self) -> None:
        a = {1, 2}
        b = {2, 3}
        jaccard(a, b)
        self.assertEqual(a, {1, 2})
        self.assertEqual(b, {2, 3})

    def test_rejects_non_set_arguments(self) -> None:
        with self.assertRaises(TypeError):
            jaccard([1, 2], {1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            jaccard({1}, "a")  # type: ignore[arg-type]


class TestJaccardSimilarity(unittest.TestCase):
    def test_identical_texts_score_one(self) -> None:
        self.assertEqual(jaccard_similarity("abc", "abc"), 1.0)

    def test_char_default_trigram_partial(self) -> None:
        # "abcd" -> {abc, bcd}; "abce" -> {abc, bce}; 1 shared of 3 total.
        self.assertEqual(jaccard_similarity("abcd", "abce"), 1 / 3)

    def test_char_bigram_partial(self) -> None:
        # {ab, bc} vs {ab, bd}: 1 shared of 3 total.
        self.assertEqual(jaccard_similarity("abc", "abd", n=2), 1 / 3)

    def test_case_and_whitespace_do_not_matter(self) -> None:
        self.assertEqual(jaccard_similarity("Hello World", "hello   world"), 1.0)

    def test_unicode_compatibility_forms_match(self) -> None:
        self.assertEqual(jaccard_similarity("\ufb01le", "file", n=2), 1.0)

    def test_char_disjoint_texts_score_zero(self) -> None:
        self.assertEqual(jaccard_similarity("aaaa", "bbbb", n=2), 0.0)

    def test_token_kind(self) -> None:
        # {(a,b),(b,c)} vs {(a,b),(b,d)}
        self.assertEqual(jaccard_similarity("a b c", "a b d", kind=TOKEN, n=2), 1 / 3)

    def test_token_kind_ignores_character_similarity(self) -> None:
        # Character trigrams overlap heavily, but no whole token matches.
        self.assertEqual(jaccard_similarity("cat", "cats", kind=TOKEN, n=1), 0.0)

    def test_char_kind_is_default(self) -> None:
        self.assertEqual(
            jaccard_similarity("abcd", "abce"),
            jaccard_similarity("abcd", "abce", kind=CHAR),
        )

    def test_both_texts_shorter_than_n_score_one(self) -> None:
        self.assertEqual(jaccard_similarity("ab", "cd", n=3), 1.0)

    def test_one_text_shorter_than_n_scores_zero(self) -> None:
        self.assertEqual(jaccard_similarity("ab", "abc", n=3), 0.0)

    def test_both_empty_score_one(self) -> None:
        self.assertEqual(jaccard_similarity("", "", kind=TOKEN, n=1), 1.0)

    def test_symmetric(self) -> None:
        self.assertEqual(
            jaccard_similarity("the quick fox", "a quick brown fox", kind=TOKEN, n=2),
            jaccard_similarity("a quick brown fox", "the quick fox", kind=TOKEN, n=2),
        )

    def test_deterministic_across_repeated_calls(self) -> None:
        first = jaccard_similarity("repeatable output", "repeatable outputs")
        for _ in range(20):
            self.assertEqual(jaccard_similarity("repeatable output", "repeatable outputs"), first)

    def test_scores_stay_in_unit_interval(self) -> None:
        pairs = [
            ("", "x"),
            ("abc def", "abd deg"),
            ("same text", "same text"),
            ("completely", "different"),
        ]
        for a, b in pairs:
            for kind in (CHAR, TOKEN):
                with self.subTest(a=a, b=b, kind=kind):
                    score = jaccard_similarity(a, b, kind=kind, n=2)
                    self.assertGreaterEqual(score, 0.0)
                    self.assertLessEqual(score, 1.0)

    def test_rejects_unknown_kind(self) -> None:
        with self.assertRaises(ValueError):
            jaccard_similarity("a", "b", kind="word")

    def test_rejects_invalid_n(self) -> None:
        for bad in (0, -1, True, 2.0):
            with self.subTest(n=bad), self.assertRaises(ValueError):
                jaccard_similarity("abc", "abc", n=bad)  # type: ignore[arg-type]

    def test_rejects_non_string_texts(self) -> None:
        with self.assertRaises(TypeError):
            jaccard_similarity(None, "abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            jaccard_similarity("abc", 5, kind=TOKEN)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
